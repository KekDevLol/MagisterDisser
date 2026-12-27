"""One-step choice between a registered shared check and independent recovery."""

from collections.abc import Callable
from dataclasses import dataclass

from orchestrator.domain.evidence import Evidence, Requirement

PROBABILITY_SCALE = 10_000
type Sources = dict[str, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class RiskProbe:
    pass_value: str
    fail_value: str
    low_bps: int
    high_bps: int


def parse_risk_probes(raw: object, recovery: dict[str, str]) -> dict[str, RiskProbe]:
    if not isinstance(raw, dict):
        raise TypeError("Evidence risk probes must map recoverable sources to binary forecasts")
    probes = {}
    for source, fields in raw.items():
        if source not in recovery or not isinstance(fields, dict):
            raise ValueError("Each risk probe requires a recoverable source and a binary forecast")
        yes, no = fields.get("pass_value"), fields.get("fail_value")
        low, high = fields.get("low_bps"), fields.get("high_bps")
        if not isinstance(yes, str) or not isinstance(no, str) or yes == no or (
            type(low) is not int or type(high) is not int or not 0 <= low <= high <= PROBABILITY_SCALE
        ):
            raise ValueError("Risk probes require two distinct text outcomes and 0 <= low_bps <= high_bps <= 10000")
        probes[source] = RiskProbe(yes, no, low, high)
    return probes


def choose_risk_round(
    records: dict[str, Evidence], candidates: dict[str, tuple[tuple[Requirement, ...], ...]],
    recovery: dict[str, str], probes: dict[str, RiskProbe],
    independent: Callable[[dict[str, Evidence]], Sources], plan_cost: Callable[[Sources], int],
) -> tuple[Sources, dict]:
    baseline = independent(records)
    independent_cost = plan_cost(baseline)
    forecasts = []
    for source, probe in probes.items():
        target = recovery[source]
        selection = {}
        for claim, alternatives in candidates.items():
            consumed = tuple(dict.fromkeys(atom.source for rule in alternatives for atom in rule
                                           if recovery[atom.source] == target))
            if consumed:
                selection[claim] = consumed
        if len(selection) < 2:
            continue

        aliases = {alias for group in selection.values() for alias in group}
        price = plan_cost(selection)
        passed, failed = (
            plan_cost(independent(records | {alias: Evidence("forecast", value) for alias in aliases}))
            for value in (probe.pass_value, probe.fail_value)
        )
        worst_bps = probe.low_bps if passed <= failed else probe.high_bps
        worst = price * PROBABILITY_SCALE + worst_bps * passed + (PROBABILITY_SCALE - worst_bps) * failed
        forecasts.append((worst, source, selection, {
            "source": source, "probe_cost": price, "pass_cost": passed, "fail_cost": failed,
            "independent_cost": independent_cost, "low_bps": probe.low_bps, "high_bps": probe.high_bps,
            "worst_cost_scaled": worst,
        }))

    if not forecasts:
        return baseline, {"action": "independent", "independent_cost": independent_cost}
    worst, source, selection, details = min(forecasts, key=lambda candidate: candidate[:2])
    if worst < independent_cost * PROBABILITY_SCALE:
        return selection, {"action": "probe", "probe": recovery[source], **details}
    return baseline, {"action": "independent", **details}
