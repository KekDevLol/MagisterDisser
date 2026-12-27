"""Compare prefix reuse with a changed-prefix control on a local inference server."""

import argparse
import asyncio
import json
from random import Random
from statistics import mean, quantiles
from time import perf_counter

from orchestrator.model_adapters.chat import ChatCompletions

SEEDS = tuple(range(30))
BODY = "The quick brown fox jumps over the lazy dog. " * 100


async def run(base_url: str, model: str) -> None:
    client = ChatCompletions(base_url, model, timeout_seconds=120, max_tokens=4)
    samples = {"shared_prefix": [], "changed_prefix": []}
    for seed in (-1, *SEEDS):
        random = Random(seed)
        order = list(samples)
        random.shuffle(order)
        for mode in order:
            marker = random.getrandbits(64)
            primer = f"{marker:x} {BODY}"
            followup = primer if mode == "shared_prefix" else f"{marker ^ (1 << 63):x} {BODY}"
            await client.complete((primer + "Reply only A.",))
            start = perf_counter()
            result = await client.complete((followup + "Reply only B.",))
            duration = (perf_counter() - start) * 1000
            if not result.prompt_tokens or result.cached_tokens is None:
                raise RuntimeError("Server did not report measured prompt-cache usage")
            if seed >= 0:
                samples[mode].append((duration, result.prompt_tokens, result.cached_tokens))

    output = []
    for mode, rows in samples.items():
        durations = [row[0] for row in rows]
        random = Random(2026)
        bootstrap = [mean(random.choices(durations, k=len(durations))) for _ in range(2000)]
        limits = quantiles(bootstrap, n=40, method="inclusive")
        latency = quantiles(durations, n=100, method="inclusive")
        prompt = sum(row[1] for row in rows)
        cached = sum(row[2] for row in rows)
        output.append({
            "configuration": mode, "runs": len(rows), "seeds": SEEDS,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [limits[0], limits[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms", "prompt_tokens": prompt, "cached_tokens": cached,
            "cached_token_rate": cached / prompt,
        })
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--model", default="qwen2.5:0.5b")
    args = parser.parse_args()
    asyncio.run(run(args.base_url, args.model))
