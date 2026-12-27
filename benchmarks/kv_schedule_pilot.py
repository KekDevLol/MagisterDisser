"""Measure warm-prefix ordering of independent DAG nodes on one inference slot."""

import asyncio
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter

import httpx

from orchestrator.domain import Task
from orchestrator.model_adapters.chat import ChatCompletions
from orchestrator.orchestration import Orchestrator

SEEDS = tuple(range(30))
MODES = {"declaration_order": "BABA", "grouped_cold_first": "BBAA", "recent_prefix_first": "AABB"}
BODY = "The quick brown fox jumps over the lazy dog. " * 100
BASE_URL = "http://127.0.0.1:11434"
MODEL = "qwen2.5:0.5b"


async def run() -> list[dict]:
    samples = {mode: [] for mode in MODES}
    adapter = ChatCompletions(f"{BASE_URL}/v1", MODEL, max_tokens=4)
    async with httpx.AsyncClient(trust_env=False) as client:
        version = (await client.get(f"{BASE_URL}/api/version")).raise_for_status().json()["version"]
        models = (await client.get(f"{BASE_URL}/api/tags")).raise_for_status().json()["models"]
        digest = next(model["digest"] for model in models if model["name"] == MODEL)
        for seed in (-1, *SEEDS):
            random = Random(seed)
            modes = list(MODES)
            random.shuffle(modes)
            for mode in modes:
                prefixes = {key: f"{random.getrandbits(64):016x} {BODY}" for key in "AB"}
                await adapter.complete((prefixes["A"] + "Reply only OK.",), client=client)
                tasks_by_group = {
                    group: iter([
                        Task(f"{group}{index}", "model", input=prefix + f"Job {index}. Reply only OK.")
                        for index in (1, 2)
                    ])
                    for group, prefix in prefixes.items()
                }
                calls = []

                async def execute(inputs: tuple[str, ...], calls=calls) -> str:
                    reply = await adapter.complete(inputs, client=client)
                    if not reply.prompt_tokens or reply.cached_tokens is None:
                        raise RuntimeError("Server did not report measured prompt-cache usage")
                    calls.append((inputs[0], reply.prompt_tokens, reply.cached_tokens))
                    return reply.text

                tasks = [next(tasks_by_group[group]) for group in MODES[mode]]
                engine = Orchestrator({"model": execute})
                started = perf_counter()
                result = await engine.run(tasks, schedule="ready", max_parallel=1)
                duration = (perf_counter() - started) * 1000
                if [call[0] for call in calls] != [task.input for task in tasks]:
                    raise RuntimeError("Execution order differed from the candidate schedule")
                if seed >= 0:
                    samples[mode].append((duration, calls, all(text.strip() == "OK" for text in result.values())))

    output = []
    for mode, rows in samples.items():
        times = [row[0] for row in rows]
        random = Random(2026)
        bootstrap = [mean(random.choices(times, k=len(times))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        latency = quantiles(times, n=100, method="inclusive")
        prompt = sum(tokens for _, calls, _ in rows for _, tokens, _ in calls)
        cached = sum(tokens for _, calls, _ in rows for _, _, tokens in calls)
        output.append({
            "configuration": mode, "runs": len(rows), "seeds": SEEDS,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]], "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms", "prompt_tokens": prompt, "cached_tokens": cached,
            "cached_token_rate": cached / prompt, "exact_matches": sum(row[2] for row in rows),
            "first_call_cached_tokens": sum(row[1][0][2] for row in rows),
            "model_calls": sum(len(row[1]) for row in rows), "model": MODEL, "model_digest": digest,
            "ollama": version, "host": platform.platform(), "python": platform.python_version(),
        })
    return output


if __name__ == "__main__":
    path = Path(__file__).with_name("kv-schedule-results.json")
    path.write_text(json.dumps(asyncio.run(run()), indent=2) + "\n", encoding="utf-8")
