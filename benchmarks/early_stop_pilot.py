"""Measure graph decisions with and without stop-on-evidence."""

import asyncio
import json
import platform
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns

from platform_pilot import SEEDS

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

CASES = ("pass", "fail_before_call", "fail_after_call")


async def measure(case: str, early: bool) -> tuple[float, int, int, int]:
    calls = completed = locally_cancelled = 0
    call_started = asyncio.Event()
    failing = case != "pass"

    async def check(inputs: tuple[str, ...]) -> str:
        if case == "fail_after_call":
            await call_started.wait()
        await asyncio.sleep(0.005)
        return "reject" if failing else "accept"

    async def review(inputs: tuple[str, ...]) -> str:
        nonlocal calls, completed, locally_cancelled
        await asyncio.sleep(0.060)
        calls += 1
        call_started.set()
        try:
            await asyncio.sleep(0.050)
        except asyncio.CancelledError:
            locally_cancelled += 1
            raise
        completed += 1
        return "reviewed"

    async def decision(inputs: tuple[str, ...]) -> str:
        return inputs[0]

    engine = Orchestrator({"check": check, "review": review, "decision": decision})
    tasks = [
        Task("check", "check"),
        Task("review", "review"),
        Task("decision", "decision", ("check", "review")),
    ]

    def stop(task_id: str, output: object) -> bool:
        return task_id == "check" and output == "reject"

    started = perf_counter_ns()
    result = await engine.run(tasks, stop_when=stop if early else None)
    elapsed = (perf_counter_ns() - started) / 1_000_000
    if ("decision" in result) == (early and failing):
        raise ValueError("Unexpected graph termination")
    actual = result.get("decision", result["check"])
    if actual != ("reject" if failing else "accept"):
        raise ValueError("Unexpected graph decision")
    expected_counts = {
        "pass": (1, 1, 0),
        "fail_before_call": (0, 0, 0),
        "fail_after_call": (1, 0, 1),
    }
    if (calls, completed, locally_cancelled) != (expected_counts[case] if early else (1, 1, 0)):
        raise ValueError(f"Unexpected dispatch timing for {case}")
    return elapsed, calls, completed, locally_cancelled


async def run() -> list[dict]:
    modes = [(case, early) for case in CASES for early in (False, True)]
    samples = {mode: [] for mode in modes}
    for seed in (-1, *SEEDS):
        order = modes.copy()
        Random(seed).shuffle(order)
        for mode in order:
            measured = await measure(*mode)
            if seed >= 0:
                samples[mode].append(measured)

    results = []
    for (case, early), rows in samples.items():
        times, calls, completed, cancelled = zip(*rows, strict=True)
        latency = quantiles(times, n=100, method="inclusive")
        random = Random(2026)
        bootstrap = [mean(random.choices(times, k=len(rows))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        policy = "early" if early else "full"
        results.append({
            "configuration": f"{case}_{policy}", "runs": len(rows), "seeds": SEEDS,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms per graph", "review_calls_started": sum(calls),
            "review_calls_completed": sum(completed),
            "local_waits_cancelled_after_call": sum(cancelled),
            "exact_matches": len(rows), "host": platform.platform(),
            "python": platform.python_version(),
        })
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
