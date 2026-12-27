"""Measure input conversion on a deterministic fan-out/fan-in DAG."""

import asyncio
import cProfile
import json
import platform
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter_ns

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

SEEDS = list(range(60))


async def join(inputs):
    return "".join(inputs)


class Candidate(Orchestrator):
    async def _agent_inputs(self, task, results):
        if self._transport is None and not task.artifact_fields:
            text_inputs: list[str] = []
            for parent in task.dependencies:
                value = results[parent]
                if not isinstance(value, str):
                    break
                text_inputs.append(value)
            else:
                if task.input:
                    text_inputs.append(task.input)
                return tuple(text_inputs)

        return await super()._agent_inputs(task, results)


async def run():
    engines = {"baseline": Orchestrator({"join": join}), "candidate": Candidate({"join": join})}
    leaves = tuple(f"leaf_{i}" for i in range(256))
    samples = {key: [] for key in engines}
    for seed in [*range(-10, 0), *SEEDS]:
        inputs = [str(Random(seed + i).randrange(10)) for i in range(len(leaves))]
        tasks = [Task("root", "join", input="x")]
        tasks.extend(Task(name, "join", ("root",), value) for name, value in zip(leaves, inputs, strict=True))
        tasks.append(Task("sink", "join", leaves))
        order = list(engines)
        Random(seed).shuffle(order)
        for key in order:
            started = perf_counter_ns()
            result = await engines[key].run(tasks)
            elapsed = (perf_counter_ns() - started) / 1e6
            assert len(result) == len(tasks) and result["sink"] == "".join("x" + value for value in inputs)
            if seed >= 0:
                samples[key].append(elapsed)

    rows = []
    for key, times in samples.items():
        p = quantiles(times, n=100, method="inclusive")
        rng = Random(2026)
        bounds = quantiles([median(rng.choices(times, k=len(times))) for _ in range(2000)], n=40)
        rows.append({
            "configuration": key, "runs": len(times), "seeds": SEEDS,
            "p50": p[49], "p95": p[94], "p99": p[98],
            "ci95": [bounds[0], bounds[-1]], "unit": "ms per graph",
            "ci_method": "median percentile bootstrap, 2000 resamples, seed 2026",
            "exact_results": len(times), "nodes": 258, "host": platform.platform(),
            "processor": platform.processor(), "python": platform.python_version(),
        })
    return rows


if __name__ == "__main__":
    import sys

    if "--profile" in sys.argv:
        cProfile.run("asyncio.run(run())", sort="tottime")
    else:
        Path(__file__).with_name("dag-input-results.json").write_text(
            json.dumps(asyncio.run(run()), indent=2) + "\n", encoding="utf-8",
        )
