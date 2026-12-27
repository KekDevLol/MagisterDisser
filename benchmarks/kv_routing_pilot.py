"""Compare verified small-first and recently primed model routing on Ollama."""

import argparse
import asyncio
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter

import httpx

from orchestrator.model_adapters.chat import ChatCompletions
from orchestrator.orchestration.kv_routing import KVRoutePolicy
from orchestrator.orchestration.routing import (
    Answer,
    Cascade,
    Model,
    VerificationFailed,
)

BASE_URL = "http://127.0.0.1:11434"
MODELS = {"small": "qwen2.5:0.5b", "large": "qwen2.5:1.5b"}
COSTS = {"small": 1, "large": 3}
SEEDS = tuple(range(30))
CONFIGURATIONS = [(warm, policy) for warm in MODELS for policy in ("small_first", "primed_first")]


def workload(seed: int, marker: str) -> tuple[str, str, str]:
    rng = Random(seed)
    records = [(f"R{index:02}", rng.randint(100, 999)) for index in range(48)]
    target, expected = records[rng.randrange(len(records))]
    prefix = f"Batch {marker}\n" + "\n".join(f"{record}: code={value}" for record, value in records) + "\n"
    query = f"Return only the three-digit code for {target}."
    return prefix, query, str(expected)


async def measure(client, adapters, *, warm, policy, seed, marker, guard=None, projected=False):
    prefix, query, expected = workload(seed, marker)
    if projected:
        target = query.split()[-1].rstrip(".")
        evidence = next(line for line in prefix.splitlines() if line.startswith(f"{target}:"))
        prefix += ("Archive filler. " * 480) + f"\nSelected record: {evidence}\n"
        query = "Copy only the three digits after code= in the selected record."
    started = perf_counter()
    primer = await adapters[warm].complete((prefix, "Return only OK."), client=client)
    primer_seconds = perf_counter() - started
    if guard is not None:
        guard.observe(warm, prefix, seconds=primer_seconds, prompt_tokens=primer.prompt_tokens,
                      cached_tokens=primer.cached_tokens)
    calls = []

    def bind(name):
        async def invoke(inputs):
            started = perf_counter()
            result = await adapters[name].complete(inputs, client=client)
            if not result.prompt_tokens or result.cached_tokens is None:
                raise RuntimeError("Server did not report measured prompt-cache usage")
            calls.append((name, result.prompt_tokens, result.cached_tokens))
            if guard is not None:
                guard.observe(name, inputs[0], seconds=perf_counter() - started, prompt_tokens=result.prompt_tokens,
                              cached_tokens=result.cached_tokens)
            return Answer(result.text.strip(), 1)

        return Model(invoke, COSTS[name])

    first = warm if policy == "primed_first" else "small"
    fallback = "large" if first == "small" else "small"
    cascade = Cascade(bind(first), bind(fallback), 1, sum(COSTS.values()),
                      verify=lambda inputs, answer: answer.text == expected, kv_policy=guard)
    started = perf_counter()
    try:
        if guard is not None and seed < 0:
            await bind("large").invoke((prefix, query))
            exact = (await bind("small").invoke((prefix, query))).text == expected
        else:
            exact = await cascade((prefix, query)) == expected
    except VerificationFailed:
        exact = False
    return (perf_counter() - started) * 1000, primer_seconds * 1000, exact, calls


def aggregate(configuration, rows, metadata):
    times = [row[0] for row in rows]
    rng = Random(2026)
    bounds = quantiles([mean(rng.choices(times, k=len(rows))) for _ in range(2000)], n=40, method="inclusive")
    percentiles = quantiles(times, n=100, method="inclusive")
    calls = [call for _, _, _, trace in rows for call in trace]
    prompt = sum(call[1] for call in calls)
    cached = sum(call[2] for call in calls)
    return {
        "configuration": "/".join(configuration), "runs": len(rows), "seeds": SEEDS,
        "p50": percentiles[49], "p95": percentiles[94], "p99": percentiles[98],
        "ci95": [bounds[0], bounds[-1]], "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
        "latency_unit": "ms", "exact_matches": sum(row[2] for row in rows), "model_calls": len(calls),
        "large_calls": sum(call[0] == "large" for call in calls),
        "large_first": sum(row[3][0][0] == "large" for row in rows),
        "cost_units": sum(COSTS[call[0]] for call in calls), "prompt_tokens": prompt, "cached_tokens": cached,
        "cached_token_rate": cached / prompt, "mean_primer_ms": mean(row[1] for row in rows), **metadata,
    }


async def run(*, guarded=False):
    configurations = [("large", policy) for policy in ("small_first", "guarded")] if guarded else CONFIGURATIONS
    samples = {configuration: [] for configuration in configurations}
    guard = KVRoutePolicy(max_extra_cost=2) if guarded else None
    adapters = {name: ChatCompletions(f"{BASE_URL}/v1", model, max_tokens=8) for name, model in MODELS.items()}
    async with httpx.AsyncClient(trust_env=False) as client:
        version = (await client.get(f"{BASE_URL}/api/version")).raise_for_status().json()["version"]
        models = (await client.get(f"{BASE_URL}/api/tags")).raise_for_status().json()["models"]
        metadata = {"model_digests": {model["name"]: model["digest"] for model in models
                                      if model["name"] in MODELS.values()},
                    "ollama": version, "host": platform.platform(), "python": platform.python_version()}
        warmup = range(-5, 0) if guarded else (-1,)
        for seed in (*warmup, *SEEDS):
            rng = Random(seed)
            order = list(configurations)
            rng.shuffle(order)
            for warm, policy in order:
                row = await measure(client, adapters, warm=warm, policy=policy, seed=seed,
                                    marker=f"{rng.getrandbits(64):016x}", projected=guarded,
                                    guard=guard if policy == "guarded" else None)
                if seed >= 0:
                    samples[warm, policy].append(row)
    return [aggregate(configuration, rows, metadata) for configuration, rows in samples.items()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guarded", action="store_true")
    args = parser.parse_args()
    filename = "kv-routing-guarded-results.json" if args.guarded else "kv-routing-results.json"
    output = Path(__file__).with_name(filename)
    output.write_text(json.dumps(asyncio.run(run(guarded=args.guarded)), indent=2) + "\n", encoding="utf-8")
