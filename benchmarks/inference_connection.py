"""Compare per-call HTTP clients with one client per three-call Ollama scenario."""

import asyncio
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns

import httpx

from orchestrator.model_adapters.chat import ChatCompletions

URL = "http://127.0.0.1:11434"
MODEL = "qwen2.5:0.5b"
SEEDS = list(range(30))


async def measure(adapter, seed, pooled):
    codes = Random(seed).sample(range(1000, 9999), 3)

    async def extract(client):
        return [
            (await adapter.complete((
                f"The verification code is {code}. Return only the four digits.",
            ), client=client)).text.strip()
            for code in codes
        ]

    started = perf_counter_ns()
    if pooled:
        async with httpx.AsyncClient(trust_env=False) as client:
            answers = await extract(client)
    else:
        answers = await extract(None)
    elapsed = (perf_counter_ns() - started) / 1_000_000
    return elapsed, sum(answer == str(code) for answer, code in zip(answers, codes, strict=True))


async def run():
    adapter = ChatCompletions(URL + "/v1", MODEL, timeout_seconds=120, max_tokens=32, trust_env=False)
    async with httpx.AsyncClient(trust_env=False) as client:
        version = (await client.get(URL + "/api/version")).raise_for_status().json()["version"]
        models = (await client.get(URL + "/api/tags")).raise_for_status().json()["models"]
    model = next(entry for entry in models if entry["name"] == MODEL)
    samples = {False: [], True: []}
    for seed in [-1, *SEEDS]:
        order = [False, True]
        Random(seed).shuffle(order)
        for pooled in order:
            result = await measure(adapter, seed, pooled)
            if seed >= 0:
                samples[pooled].append(result)

    rows = []
    for pooled, entries in samples.items():
        times, exact = zip(*entries, strict=True)
        percentiles = quantiles(times, n=100, method="inclusive")
        rng = Random(2026)
        bounds = quantiles([mean(rng.choices(times, k=len(times))) for _ in range(2000)], n=40)
        rows.append({
            "configuration": "per_run_client" if pooled else "per_call_client",
            "runs": len(entries), "seeds": SEEDS,
            "p50": percentiles[49], "p95": percentiles[94], "p99": percentiles[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms per scenario", "model_calls": len(entries) * 3,
            "exact_matches": sum(exact), "model": MODEL, "model_digest": model["digest"],
            "quantization": model["details"]["quantization_level"], "ollama": version,
            "host": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version(), "httpx": httpx.__version__,
        })
    return rows


if __name__ == "__main__":
    result = asyncio.run(run())
    Path(__file__).with_name("inference-connection-results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8",
    )
