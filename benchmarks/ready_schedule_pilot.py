"""Compare scheduling on a DAG with two uneven branches."""

import asyncio
import json
from random import Random
from statistics import mean, quantiles
from time import perf_counter

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

SEEDS = list(range(30))


async def benchmark():
    async def work(inputs):
        await asyncio.sleep(int(inputs[-1]) / 1000)
        return "ok"

    starts = 0

    async def expensive(inputs):
        nonlocal starts
        starts += 1
        return await work(inputs)

    engine = Orchestrator({"work": work, "expensive": expensive})
    tasks = [
        Task("fast", "work", input="5"),
        Task("slow", "work", input="60"),
        Task("followup", "work", ("fast",), input="45"),
        Task("join", "work", ("followup", "slow"), input="0"),
    ]
    verify_tasks = [*tasks[:2], Task("verified", "work", ("fast",), input="20"),
                    Task("expensive", "expensive", ("slow",), input="120")]
    samples = {"wave": [], "ready": [], "wave_stop": [], "ready_stop": []}
    dispatched = dict.fromkeys(samples, 0)
    for seed in (-1, *SEEDS):
        modes = list(samples)
        Random(seed).shuffle(modes)
        for mode in modes:
            starts = 0
            schedule, _, stop = mode.partition("_")
            check = (lambda node, value: node == "verified" and value == "ok") if stop else None
            start = perf_counter()
            reports = []
            result = await engine.run(
                verify_tasks if stop else tasks, schedule=schedule, stop_when=check, on_stop=reports.append,
            )
            elapsed = (perf_counter() - start) * 1000
            if stop:
                report, = reports
                correct = (
                    result.get("verified") == "ok" and report.evidence_task == "verified"
                    and (("expensive" in report.skipped) == (starts == 0))
                )
            else:
                correct = result == dict.fromkeys(("fast", "slow", "followup", "join"), "ok")
            if not correct:
                raise RuntimeError("Unexpected result")
            if seed >= 0:
                samples[mode].append(elapsed)
                dispatched[mode] += starts

    results = []
    for mode, times in samples.items():
        rng = Random(2026)
        bootstrap = quantiles([mean(rng.choices(times, k=len(times))) for _ in range(2000)], n=40)
        latency = quantiles(times, n=100, method="inclusive")
        results.append({
            "configuration": mode, "runs": len(times), "seeds": SEEDS,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [bootstrap[0], bootstrap[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms", "exact_matches": len(times), "expensive_starts": dispatched[mode],
        })
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
