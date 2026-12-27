"""Compare DAG scheduling with a serial runner of the same fan-out workflow."""

import asyncio
import cProfile
import json
import pstats
from random import Random
from time import perf_counter_ns

from platform_pilot import SEEDS
from research_pilot import summarize

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator


async def benchmark() -> list[dict]:
    async def analyze(inputs: tuple[str, ...]) -> str:
        await asyncio.sleep(0.020)
        return str(int(inputs[0]) ** 2)

    async def combine(inputs: tuple[str, ...]) -> str:
        return str(sum(map(int, inputs)))

    engine = Orchestrator({"analyze": analyze, "combine": combine})

    async def dag(values: tuple[str, ...]) -> str:
        tasks = [Task(f"part-{i}", "analyze", input=value) for i, value in enumerate(values)]
        tasks.append(Task("combine", "combine", tuple(task.id for task in tasks)))
        return (await engine.run(tasks))["combine"]

    async def serial(values: tuple[str, ...]) -> str:
        return await combine(tuple([await analyze((value,)) for value in values]))

    runners = {"serial": serial, "dag": dag}
    samples = {name: [] for name in runners}
    for seed in (-1, *SEEDS):
        values = tuple(str(seed + index) for index in range(4))
        expected = str(sum(int(value) ** 2 for value in values))
        order = list(runners)
        Random(seed).shuffle(order)
        for mode in order:
            start = perf_counter_ns()
            result = await runners[mode](values)
            elapsed = (perf_counter_ns() - start) / 1_000_000
            if result != expected:
                raise ValueError(f"Unexpected result for {mode}, seed {seed}")
            if seed >= 0:
                samples[mode].append((elapsed, True, {
                    "model_calls": 0, "prompt_tokens": 0, "output_tokens": 0,
                }))

    results = summarize(samples)
    for result in results:
        del result["model"]
        # Profile separately from the measured runs.
        with cProfile.Profile() as profiler:
            await runners[result["configuration"]](("1", "2", "3", "4"))
        stats = pstats.Stats(profiler)
        result["profile"] = {
            "timer": "cProfile default wall clock",
            "event_loop_poll_self_ms": sum(
                values[2] * 1000 for function, values in stats.stats.items()
                if any(name in function[2] for name in ("select.select", "GetQueuedCompletionStatus", "epoll"))
            ),
        }
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
