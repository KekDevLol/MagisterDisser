"""Measure DAG memoization on pairs of identical model calls."""

import asyncio
import json
from random import Random
from statistics import mean, quantiles
from time import perf_counter

from orchestrator.domain import Task
from orchestrator.model_adapters.chat import ChatCompletions
from orchestrator.orchestration import Orchestrator

SEEDS = tuple(range(30))


async def measure(model: ChatCompletions, value: int, cache: bool) -> tuple[float, int, int, int]:
    requests = 0

    async def agent(inputs: tuple[str, ...]) -> str:
        nonlocal requests
        requests += 1
        return await model(inputs)

    engine = Orchestrator({"model": agent})
    prompt = f"Reply with the number {value} only."
    tasks = [Task(name, "model", input=prompt, cache=cache) for name in ("a", "b")]
    start = perf_counter()
    results = await engine.run(tasks)
    duration = (perf_counter() - start) * 1000
    correct = sum(answer.strip() == str(value) for answer in results.values())
    return duration, requests, engine.cache_metrics.hits, correct


async def run() -> None:
    model = ChatCompletions("http://127.0.0.1:11434/v1", "qwen2.5:0.5b",
                            timeout_seconds=120, max_tokens=8)
    samples = {"cache_disabled": [], "cache_enabled": []}
    for seed in (-1, *SEEDS):
        random = Random(seed)
        value = random.randint(10, 99)
        order = list(samples)
        random.shuffle(order)
        for mode in order:
            row = await measure(model, value, mode == "cache_enabled")
            if seed >= 0:
                samples[mode].append(row)

    aggregates = []
    for mode, rows in samples.items():
        durations = [row[0] for row in rows]
        random = Random(2026)
        bootstrap = [mean(random.choices(durations, k=len(durations))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        latency = quantiles(durations, n=100, method="inclusive")
        aggregates.append({
            "configuration": mode, "runs": len(rows), "seeds": SEEDS,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms per two-node DAG",
            "model_requests": sum(row[1] for row in rows),
            "cache_hits": sum(row[2] for row in rows),
            "exact_matches": sum(row[3] for row in rows),
            "expected_answers": 2 * len(rows),
        })
    print(json.dumps(aggregates, indent=2))


if __name__ == "__main__":
    asyncio.run(run())
