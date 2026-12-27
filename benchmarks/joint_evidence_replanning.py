"""Paired evidence replanning runs over versioned reports from the repository."""

import argparse
import asyncio
import json
import platform
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator
from orchestrator.orchestration.evidence import resolve_evidence

HERE = Path(__file__).parent
GOOD = "paired-revision-audit-results.json"
POOR = "kv-routing-results.json"
MODES = ("fixed-contract", "current", "independent", "joint-static", "joint")
CASES = {"shared_04": 4, "shared_12": 12, "no_overlap": 8, "refuted_shared": 8,
         "incompatible": 8, "two_revisions": 8, "mixed_outcomes": 8}


def evaluation(record: dict) -> str:
    return "YES" if record["runs"] >= 30 and record["exact_matches"] == record["runs"] else "NO"


@dataclass(frozen=True, slots=True)
class Scenario:
    policy: dict
    tasks: list[Task]
    before: dict
    revisions: dict[str, str]
    records: dict[str, tuple[str, int]]


def scenario(case: str, seed: int, reports: dict[str, list[dict]]) -> Scenario:
    rng = Random(seed)
    claims, recovery, costs, tasks, old, revision, records = {}, {}, {}, {}, {}, {}, {}

    def task(name: str, agent: str, cost: int, data: tuple, deps=()):
        tasks.setdefault(name, Task(name, agent, deps, json.dumps([name, *data])))
        costs[name] = cost

    def check(source: str, filename: str, index: int, cost: int, loader: str | None = None):
        task(source, "check", cost, (filename, index), (loader,) if loader is not None else ())
        recovery[source] = source
        records[source] = (filename, index)

    count = CASES[case]
    positions = rng.sample(range(len(reports[GOOD])), count)
    conflict = case == "incompatible"
    bulk_file = POOR if case == "refuted_shared" or (conflict and seed % 2) else GOOD
    for i, index in enumerate(positions):
        goal = f"goal_{i:02}"
        direct, local = f"direct_{i:02}", f"local_{i:02}"
        direct_file = POOR if case == "mixed_outcomes" and i % 2 else GOOD
        direct_index = index % len(reports[direct_file])
        check(direct, direct_file, direct_index, 7)
        local_loader = f"load_local_{i:02}"
        task(local_loader, "load", 2, (direct_file,))
        check(local, direct_file, direct_index, 1, local_loader)
        if conflict:
            shared = "common_gate"
            check(shared, bulk_file, 0, 2)
            expected = "YES" if i % 2 == 0 else "NO"
        else:
            shared, expected = f"batch_{i:02}", "YES"
            loader = f"load_batch_{i:02}" if case == "no_overlap" else "load_batch"
            shared_file = bulk_file
            if case == "mixed_outcomes":
                loader = "load_batch_control" if i % 2 else "load_batch_fixture"
                shared_file = direct_file
            task(loader, "load", 4, (shared_file,))
            check(shared, shared_file, index % len(reports[shared_file]), 1, loader)
        claims[goal] = [{direct: "YES"}, {local: "YES"}, {shared: expected}]
        old[direct] = {"revision": "r1", "value": "YES"}
        revision[direct] = "r1" if case == "two_revisions" and i >= 2 else "r2"

    return Scenario({"claims": claims, "recovery": recovery, "check_costs": costs}, list(tasks.values()),
                    old, revision, records)


async def run_case(case: Scenario, mode: str, reports: dict[str, list[dict]]) -> dict:
    calls = Counter()
    attempts = []
    file_reads = 0

    async def load(inputs):
        nonlocal file_reads
        task_id, filename = json.loads(inputs[0])
        calls[task_id] += 1
        file_reads += 1
        return (HERE / filename).read_text(encoding="utf-8")

    async def check(inputs):
        nonlocal file_reads
        task_id, filename, index = json.loads(inputs[-1])
        calls[task_id] += 1
        file_reads += len(inputs) == 1
        raw = inputs[0] if len(inputs) > 1 else (HERE / filename).read_text(encoding="utf-8")
        return evaluation(json.loads(raw)[index])

    engine = Orchestrator({"load": load, "check": check})
    observed = {}

    async def execute(tasks, _deadline):
        values = await engine.run(tasks, schedule="ready")
        observed.update(values)
        return values

    started = perf_counter()
    if mode == "fixed-contract":
        # Replay the previously accepted branch; use the full catalog only if it no longer confirms a claim.
        pinned = case.policy | {"claims": {claim: rules[:1] for claim, rules in case.policy["claims"].items()}}
        result = await resolve_evidence(pinned, case.before, case.tasks, execute, deadline_seconds=10,
                                        source_revisions=case.revisions)
        attempts.extend(result["trace"]["attempts"])
        if any(claim["status"] == "unconfirmed" for claim in result["claims"].values()):
            refreshed = {source: fact for source, fact in case.before.items()
                         if fact["revision"] == case.revisions[source]}
            refreshed.update({source: {"revision": "observed", "value": observed[target]}
                              for source, target in case.policy["recovery"].items() if target in observed})
            result = await resolve_evidence(case.policy, refreshed, case.tasks, execute,
                                            deadline_seconds=10 - (perf_counter() - started))
            attempts.extend(result["trace"]["attempts"])
    else:
        result = await resolve_evidence(case.policy, case.before, case.tasks, execute, deadline_seconds=10,
                                        strategy=mode, source_revisions=case.revisions)
        attempts = result["trace"]["attempts"]
    elapsed = (perf_counter() - started) * 1000

    values = {source: evaluation(reports[filename][index]) for source, (filename, index) in case.records.items()}
    for name, alternatives in case.policy["claims"].items():
        claim = result["claims"][name]
        basis = {source: fact["value"] for source, fact in claim["basis"].items()}
        valid = [rule for rule in alternatives if all(values[source] == value for source, value in rule.items())]
        if bool(basis) != bool(valid) or (basis and basis not in valid):
            raise RuntimeError(f"Invalid confirmation of {name} in {mode}: {claim}")
    planned_calls = Counter(task for attempt in attempts for task in attempt["tasks"])
    if calls != planned_calls:
        raise RuntimeError(f"Trace and executed DAG differ: {calls} != {planned_calls}")
    return {"ms": elapsed, "cost": sum(case.policy["check_costs"][task] * n for task, n in calls.items()),
            "checks": sum(n for task, n in calls.items() if not task.startswith("load_")),
            "reads": sum(n for task, n in calls.items() if task not in case.records or task.startswith("direct_")),
            "file_reads": file_reads, "attempts": attempts, "claims": result["claims"], "exact": True}


def interval(values: list[float]) -> list[float]:
    rng = Random(2026)
    estimates = sorted(mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [estimates[49], estimates[1949]]


async def run(output: Path) -> None:
    reports = {name: json.loads((HERE / name).read_text(encoding="utf-8")) for name in (GOOD, POOR)}
    output.mkdir(parents=True, exist_ok=True)
    samples = {(case, mode): [] for case in CASES for mode in MODES}
    with (output / "events.jsonl").open("x", encoding="utf-8") as trace:
        for seed in (-1, *range(30)):
            scenarios = {name: scenario(name, seed, reports) for name in CASES}
            order = list(samples)
            Random(seed + 2026).shuffle(order)
            for name, mode in order:
                result = await run_case(scenarios[name], mode, reports)
                trace.write(json.dumps({"case": name, "mode": mode, "seed": seed, **result}) + "\n")
                if seed >= 0:
                    samples[name, mode].append(result)

    aggregate = []
    for (name, mode), rows in samples.items():
        times = [row["ms"] for row in rows]
        percentiles = quantiles(times, n=100, method="inclusive")
        comparisons = {}
        for baseline in ("current", "independent", "fixed-contract", "joint-static"):
            paired = list(zip(samples[name, baseline], rows, strict=True))
            comparisons[baseline] = {
                "cost_ci95": interval([before["cost"] - after["cost"] for before, after in paired]),
                "latency_ci95_ms": interval([before["ms"] - after["ms"] for before, after in paired]),
            }
        total_attempts = [step for row in rows for step in row["attempts"]]
        decisions = [step["planner"] for step in total_attempts if "planner" in step]
        aggregate.append({"configuration": f"{name}/{mode}", "host": platform.platform(),
                          "python": platform.python_version(), "goals": CASES[name],
                          "runs": len(rows), "seeds": list(range(30)), "exact_matches": sum(row["exact"] for row in rows),
                          "confirmed_claims": sum(bool(claim["basis"]) for row in rows for claim in row["claims"].values()),
                          "p50": percentiles[49], "p95": percentiles[94], "p99": percentiles[98],
                          "ci95": interval(times), "ci_method": "bootstrap mean, 2000, seed 2026",
                          "mean_cost": mean(row["cost"] for row in rows),
                          "mean_checks": mean(row["checks"] for row in rows),
                          "mean_reads": mean(row["reads"] for row in rows),
                          "mean_rounds": len(total_attempts) / len(rows),
                          "optimal_plans": sum(plan["optimal"] for plan in decisions),
                          "probe_rounds": sum("probe" in plan for plan in decisions),
                          "planning_states_max": max((plan["states"] for plan in decisions), default=0),
                          "paired_savings": comparisons})
    (output / "results.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args().output))
