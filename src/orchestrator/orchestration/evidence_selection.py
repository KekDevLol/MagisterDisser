"""Select compatible witnesses while charging the union of their recovery tasks."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction

from orchestrator.domain.evidence import Requirement


@dataclass(frozen=True, slots=True)
class Option:
    sources: tuple[str, ...]
    expectations: tuple[tuple[str, str], ...]
    tasks: frozenset[str]


@dataclass(frozen=True, slots=True)
class Selection:
    sources: dict[str, tuple[str, ...]]
    cost: int
    states: int = 0
    optimal: bool = False
    compatible: bool = False
    probe: str | None = None


def _extend(expected: dict[str, str], additions: tuple[tuple[str, str], ...]) -> dict[str, str] | None:
    merged = expected.copy()
    for task, value in additions:
        if merged.setdefault(task, value) != value:
            return None
    return merged


def _discriminating_check(
    independent: list[tuple[str, Option]], recovery: dict[str, str],
    closure: Callable[[tuple[str, ...]], frozenset[str]], cost: Callable[[frozenset[str]], int],
) -> Selection | None:
    requirements: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for claim, option in independent:
        for task, value in option.expectations:
            requirements[task][value].add(claim)

    probes = []
    for task, values in requirements.items():
        claims = set().union(*values.values())
        if len(values) < 2 or len(claims) < 2:
            continue
        sources = {claim: tuple(source for source in option.sources if recovery[source] == task)
                   for claim, option in independent if claim in claims}
        price = cost(closure(tuple(dict.fromkeys(source for group in sources.values() for source in group))))
        probes.append(Selection(sources, price, probe=task))
    return min(probes, key=lambda plan: (Fraction(plan.cost, len(plan.sources)), plan.cost, plan.probe), default=None)


def select_witnesses(
    candidates: dict[str, tuple[tuple[Requirement, ...], ...]], recovery: dict[str, str],
    closure: Callable[[tuple[str, ...]], frozenset[str]], cost: Callable[[frozenset[str]], int],
    *, joint: bool, staged: bool, max_states: int,
) -> Selection:
    groups = []
    for claim, alternatives in candidates.items():
        options = []
        for atoms in alternatives:
            sources = tuple(atom.source for atom in atoms)
            options.append(Option(sources, tuple((recovery[atom.source], atom.equals) for atom in atoms),
                                  closure(sources)))
        if options:
            groups.append((claim, sorted(options, key=lambda option: cost(option.tasks))))

    independent = [(claim, options[0]) for claim, options in groups]
    independent_tasks = frozenset().union(*(option.tasks for _, option in independent))
    independent_cost = cost(independent_tasks)
    expected = _extend({}, tuple(pair for _, option in independent for pair in option.expectations))
    fallback = {claim: option.sources for claim, option in independent}
    if not joint:
        return Selection(fallback, independent_cost, compatible=expected is not None)
    if staged and expected is None:
        probe = _discriminating_check(independent, recovery, closure, cost)
        if probe is not None:
            return probe

    support = Counter(task for _, options in groups for task in frozenset().union(*(o.tasks for o in options)))
    if expected is not None and all(count == 1 for count in support.values()):
        return Selection(fallback, independent_cost, optimal=True, compatible=True)
    amortized = {task: Fraction(cost(frozenset({task})), count) for task, count in support.items()}
    for _, options in groups:
        options.sort(key=lambda option: sum(amortized[task] for task in option.tasks))

    # Keep one complete incumbent and traverse alternatives lazily so the frontier is bounded by depth.
    best = fallback if expected is not None else None
    best_cost = independent_cost if best is not None else None
    groups.sort(key=lambda group: len(group[1]))
    type State = tuple[int, dict[str, tuple[str, ...]], frozenset[str], dict[str, str]]

    def expand(state: State) -> Iterator[State]:
        depth, chosen, tasks, expected_values = state
        claim, options = groups[depth]
        for option in options:
            merged = _extend(expected_values, option.expectations)
            if merged is not None:
                yield depth + 1, chosen | {claim: option.sources}, tasks | option.tasks, merged
            else:
                # Count rejected alternatives against the same planning budget.
                yield -1, chosen, tasks, expected_values

    frontier: list[Iterator[State]] = [iter([(0, {}, frozenset(), {})])]
    seen: set[tuple[int, frozenset[str], frozenset[tuple[str, str]]]] = set()
    states = 0
    while frontier:
        state = next(frontier[-1], None)
        if state is None:
            frontier.pop()
            continue
        if states == max_states:
            break
        states += 1
        depth, chosen, tasks, expected_values = state
        if depth < 0:
            continue
        price = cost(tasks)
        if best_cost is not None and price >= best_cost:
            continue
        if depth == len(groups):
            best, best_cost = chosen, price
            continue
        signature = (depth, tasks, frozenset(expected_values.items()))
        if signature not in seen:
            seen.add(signature)
            frontier.append(expand(state))

    if best is None or best_cost is None:
        return Selection(fallback, independent_cost, states)
    return Selection(best, best_cost, states, optimal=not frontier, compatible=True)
