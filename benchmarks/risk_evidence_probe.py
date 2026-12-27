"""Compare a risk-gated shared check with unconditional and independent execution."""

import argparse
import asyncio
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean, quantiles

from joint_evidence_replanning import GOOD, HERE, POOR, Scenario, interval, run_case

from orchestrator.domain import Task

RUNS = 40
MODES = ("independent", "joint", "always-probe", "risk-aware")
GRAPHS = {"fanout4": (4, 0), "groups8": (8, 2), "shared12": (12, 12)}
# (Observed successes out of 40, lower and upper forecast bounds in basis points).
PROFILES = {
    graph: {"low": (4, 500, 1500), "high": (28, 6000, 8000), "uncertain": cautious}
    for graph, cautious in {"fanout4": (22, 4500, 6500), "groups8": (16, 2500, 5000),
                            "shared12": (10, 1250, 3500)}.items()
}
PROFILES["groups8"]["misspecified"] = (4, 7000, 9000)


def make_case(graph: str, seed: int, passes: bool, low: int, high: int, reports: dict) -> Scenario:
    gate_file = GOOD if passes else POOR
    tasks = [Task("gate", "check", input=json.dumps(["gate", gate_file, 0]))]
    claims, recovery, costs, before, revisions = {}, {"gate": "gate"}, {"gate": 4}, {}, {}
    input_rows = {"gate": (gate_file, 0)}
    count, group_size = GRAPHS[graph]
    positions = Random(seed + 117).sample(range(len(reports[GOOD])), count)
    for i, index in enumerate(positions):
        local, item = f"local_{i}", f"item_{i}"
        task_input = (GOOD, index)
        if group_size:
            group = f"load_group_{i // group_size}"
            if group not in costs:
                costs[group] = 1
                tasks.append(Task(group, "load", input=json.dumps([group, GOOD])))
            depends = (group,)
        else:
            depends = ()
        tasks.extend([Task(local, "check", input=json.dumps([local, *task_input])),
                      Task(item, "check", depends, json.dumps([item, *task_input]))])
        costs.update({local: 3, item: 1})
        recovery.update({local: local, item: item})
        before[local] = {"revision": "r1", "value": "YES"}
        revisions[local] = "r2"
        claims[f"claim_{i}"] = [{local: "YES"}, {"gate": "YES", item: "YES"}]
        input_rows.update({local: task_input, item: task_input})
    policy = {"claims": claims, "recovery": recovery, "check_costs": costs, "risk_probes": {
        "gate": {"pass_value": "YES", "fail_value": "NO", "low_bps": low, "high_bps": high},
    }}
    return Scenario(policy, tasks, before, revisions, input_rows)


async def run(output: Path) -> None:
    reports = {name: json.loads((HERE / name).read_text(encoding="utf-8")) for name in (GOOD, POOR)}
    cases = {(graph, name): value for graph, profiles in PROFILES.items() for name, value in profiles.items()}
    samples = {(graph, name, mode): [] for graph, name in cases for mode in MODES}
    outcome_orders = {}
    for key, (successes, _, _) in cases.items():
        flags = [True] * successes + [False] * (RUNS - successes)
        Random(1811).shuffle(flags)
        outcome_orders[key] = flags
    output.mkdir(parents=True, exist_ok=True)
    with (output / "events.jsonl").open("x", encoding="utf-8") as trace:
        for seed in (-1, *range(RUNS)):
            order = list(samples)
            Random(seed + 2026).shuffle(order)
            for graph, name, mode in order:
                _, low, high = cases[graph, name]
                passes = outcome_orders[graph, name][seed]
                forecast = (10_000, 10_000) if mode == "always-probe" else (low, high)
                case = make_case(graph, seed, passes, *forecast, reports)
                result = await run_case(case, "risk-aware" if mode == "always-probe" else mode, reports)
                trace.write(json.dumps({"graph": graph, "profile": name, "mode": mode, "seed": seed,
                                        "pass": passes, **result}) + "\n")
                if seed >= 0:
                    samples[graph, name, mode].append(result)

    aggregates = []
    for (graph, name, mode), runs in samples.items():
        successes, low, high = cases[graph, name]
        times = [row["ms"] for row in runs]
        percentiles = quantiles(times, n=100, method="inclusive")
        base = samples[graph, name, "independent"]
        paired = [before["cost"] - after["cost"] for before, after in zip(base, runs, strict=True)]
        stages = [row["attempts"][0].get("planner", {}).get("risk", {}) for row in runs]
        if mode == "always-probe" and any(stage.get("action") != "probe" for stage in stages):
            raise RuntimeError(f"Forced probe was not selected for {graph}/{name}")
        aggregates.append({
            "configuration": f"{graph}/{name}/{mode}", "runs": len(runs), "seeds": list(range(RUNS)),
            "p50": percentiles[49], "p95": percentiles[94], "p99": percentiles[98], "ci95": interval(times),
            "ci_method": "bootstrap mean, 2000, seed 2026", "latency_unit": "ms",
            "exact_matches": sum(row["exact"] for row in runs), "successes": successes,
            "low_bps": low, "high_bps": high, "host": platform.platform(), "python": platform.python_version(),
            "mean_cost": mean(row["cost"] for row in runs), "mean_reads": mean(row["file_reads"] for row in runs),
            "probe_rounds": sum(stage.get("action") == "probe" for stage in stages),
            "forecast": stages[0], "cost_savings_ci95": interval(paired),
        })
    (output / "results.json").write_text(json.dumps(aggregates, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(run(parser.parse_args().output))
