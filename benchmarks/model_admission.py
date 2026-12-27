"""Compare shared admission policies on a synthetic overloaded inference server."""

import asyncio
import json
import platform
import sys
from pathlib import Path
from random import Random
from statistics import median, quantiles
from time import perf_counter
from unittest.mock import patch

import httpx

from orchestrator.domain import Task
from orchestrator.model_adapters.chat import ChatCompletions
from orchestrator.scenarios import run_graph

CONFIG = {
    "models": {"fake": {
        "adapter": "chat_completions", "model": "fake", "base_url": "http://localhost/v1",
        "confidence": 1, "cost_units": 1,
    }},
    "cascades": {"route": {"small": "fake", "large": "fake", "threshold": 0.5, "budget_units": 1}},
}
SEEDS = list(range(30))


async def measure(limit, seed, real):
    active = peak = exact = 0
    config = CONFIG
    if real:
        config = {**CONFIG, "models": {"fake": {
            **CONFIG["models"]["fake"], "model": "qwen2.5:0.5b", "base_url": "http://127.0.0.1:11434/v1",
            "timeout_seconds": 120, "max_tokens": 12,
        }}}
    delays = {str(i): Random(seed + i).uniform(0.005, 0.007) for i in range(16)}

    async def complete(self, inputs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        try:
            if real:
                return (await self.complete(inputs, client=client)).text
            await asyncio.sleep(delays[inputs[0]] * (1 + max(0, active - 2) ** 2))
            return inputs[0]
        finally:
            active -= 1

    slots = asyncio.Semaphore(limit) if limit is not None else None

    async def graph(index):
        nonlocal exact
        expected = {str(i): str(Random(seed * 32 + i).randrange(1000, 10000)) if real else str(i)
                    for i in range(2 * index, 2 * index + 2)}
        tasks = [Task(key, "route", input=f"Return only these four digits: {value}" if real else value)
                 for key, value in expected.items()]
        result, _ = await run_graph(config, tasks, model_slots=slots)
        if {key: value.strip() for key, value in result.items()} == expected:
            exact += 1
        elif not real:
            raise AssertionError("Unexpected synthetic result")
        return (perf_counter() - started) * 1000

    async with httpx.AsyncClient(trust_env=False) as client:
        with patch.object(ChatCompletions, "__call__", complete):
            started = perf_counter()
            times = await asyncio.gather(*(graph(index) for index in range(8)))
    return times, peak, exact


async def run(real):
    samples = {None: [], 2: []}
    for seed in [-2, -1, *SEEDS]:
        order = list(samples)
        Random(seed).shuffle(order)
        for limit in order:
            result = await measure(limit, seed, real)
            if seed >= 0:
                samples[limit].append(result)
    rows = []
    for limit, entries in samples.items():
        times = [max(batch) for batch, _, _ in entries]
        graph_times = [latency for batch, _, _ in entries for latency in batch]
        p = quantiles(times, n=100, method="inclusive")
        rng = Random(2026)
        ci = quantiles([median(rng.choices(times, k=len(times))) for _ in range(2000)], n=40)
        rows.append({
            "configuration": "unlimited" if limit is None else "two_shared_slots",
            "runs": len(entries), "seeds": SEEDS, "p50": p[49], "p95": p[94], "p99": p[98],
            "ci95": [ci[0], ci[-1]], "unit": "ms per batch",
            "ci_method": "median percentile bootstrap, 2000 resamples, seed 2026",
            "graph_p95_ms": quantiles(graph_times, n=100, method="inclusive")[94],
            "graphs_per_second": len(graph_times) * 1000 / sum(times),
            "peak_model_calls": max(peak for _, peak, _ in entries), "exact_graphs": sum(exact for _, _, exact in entries),
            "model": "qwen2.5:0.5b" if real else "synthetic",
            "host": platform.platform(), "python": platform.python_version(),
        })
    return rows


if __name__ == "__main__":
    real = "--ollama" in sys.argv
    filename = "model-admission-ollama-results.json" if real else "model-admission-results.json"
    Path(__file__).with_name(filename).write_text(
        json.dumps(asyncio.run(run(real)), indent=2) + "\n", encoding="utf-8",
    )
