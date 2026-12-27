"""Cancellation stress test for a saturated inference queue."""

import asyncio
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns

from rust_artifact_peer_pilot import SEEDS, interval

from orchestrator.orchestration.admission import ModelAdmission


class LazyAdmission(ModelAdmission):
    def _compact(self) -> None:
        pass


async def wave(queue: ModelAdmission, seed: int) -> tuple[int, float]:
    rng = Random(seed)
    deadlines = [rng.randrange(12) for _ in range(1024)]
    survivors = set(rng.sample(range(1024), 16))
    order = []

    async def call(i: int) -> None:
        async with queue.slot(deadlines[i]):
            order.append(i)

    start = perf_counter_ns()
    async with queue.slot():
        jobs = [asyncio.create_task(call(i)) for i in range(len(deadlines))]
        await asyncio.sleep(0)
        cancelled = [job for i, job in enumerate(jobs) if i not in survivors]
        for job in cancelled:
            job.cancel()
        await asyncio.gather(*cancelled, return_exceptions=True)
        retained = len(queue._waiting)
    await asyncio.gather(*(jobs[i] for i in survivors))
    elapsed = (perf_counter_ns() - start) / 1e6
    if order != sorted(survivors, key=lambda i: (deadlines[i], i)):
        raise RuntimeError("Incorrect admission order")
    return retained, elapsed


async def run() -> list[dict]:
    samples = {"lazy": [], "compact": []}
    for seed in (-2, -1, *SEEDS):
        modes = list(samples)
        Random(seed).shuffle(modes)
        for mode in modes:
            sample = await wave(
                LazyAdmission(1) if mode == "lazy" else ModelAdmission(1), seed
            )
            if seed >= 0:
                samples[mode].append(sample)
    results = []
    for mode, rows in samples.items():
        retained, times = zip(*rows, strict=True)
        q = quantiles(times, n=100, method="inclusive")
        results.append(
            {
                "mode": mode,
                "runs": len(rows),
                "seeds": SEEDS,
                "unit": "ms",
                "p50": q[49],
                "p95": q[94],
                "p99": q[98],
                "ci95": interval(times),
                "retained_min": min(retained),
                "retained_max": max(retained),
                "host": platform.platform(),
                "python": platform.python_version(),
            }
        )
    delta = [a[1] - b[1] for a, b in zip(*samples.values(), strict=True)]
    results[1].update(mean_saved_ms=mean(delta), paired_ci95_ms=interval(delta))
    return results


if __name__ == "__main__":
    path = Path(__file__).with_name("admission-cancellation-results.json")
    path.write_text(json.dumps(asyncio.run(run()), indent=2) + "\n", encoding="utf-8")
