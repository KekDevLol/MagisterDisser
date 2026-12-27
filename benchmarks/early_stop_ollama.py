"""Measure a deterministic order gate followed by real Ollama inference."""

import argparse
import asyncio
import json
import platform
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns

import httpx
from platform_pilot import SEEDS

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

MODEL = "qwen2.5:0.5b"


async def measure(
    client: httpx.AsyncClient, seed: int, valid: bool, early: bool, prompt_style: str,
) -> tuple[float, int, int, int, bool]:
    rng = Random(seed)
    quantity, unit_price, code = rng.randint(1, 20), rng.randint(10, 100), rng.randint(1000, 9999)
    order = json.dumps({
        "quantity": quantity, "unit_price": unit_price,
        "declared_total": quantity * unit_price + int(not valid), "code": str(code),
    })
    calls = prompt_tokens = output_tokens = 0

    async def validate(inputs: tuple[str, ...]) -> str:
        item = json.loads(inputs[0])
        return "ok" if item["quantity"] * item["unit_price"] == item["declared_total"] else "reject"

    async def extract(inputs: tuple[str, ...]) -> str:
        nonlocal calls, prompt_tokens, output_tokens
        if prompt_style == "json":
            prompt = f"Order record: {inputs[1]}\nReturn only the four digits in the code field."
        else:
            item = json.loads(inputs[1])
            prompt = (
                f"Record: This order has verification code {item['code']}.\n"
                "Question: What is the verification code? Return only the four digits."
            )
        calls += 1
        response = await client.post("/api/chat", json={
            "model": MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_predict": 16, "seed": seed},
        })
        response.raise_for_status()
        body = response.json()
        prompt_tokens += body["prompt_eval_count"]
        output_tokens += body["eval_count"]
        return body["message"]["content"].strip()

    async def decision(inputs: tuple[str, ...]) -> str:
        return inputs[1] if inputs[0] == "ok" else "reject"

    engine = Orchestrator({"validate": validate, "extract": extract, "decision": decision})
    tasks = [
        Task("validate", "validate", input=order),
        Task("extract", "extract", ("validate",), input=order),
        Task("decision", "decision", ("validate", "extract")),
    ]

    def stop(task_id: str, output: object) -> bool:
        return task_id == "validate" and output == "reject"

    started = perf_counter_ns()
    result = await engine.run(tasks, stop_when=stop if early else None)
    elapsed = (perf_counter_ns() - started) / 1_000_000
    if calls != int(valid or not early):
        raise ValueError("Unexpected number of Ollama calls")
    answer = result["decision"] if valid or not early else result["validate"]
    correct = answer == (str(code) if valid else "reject")
    return elapsed, calls, prompt_tokens, output_tokens, correct


async def run(prompt_style: str) -> list[dict]:
    modes = [(valid, early) for valid in (True, False) for early in (False, True)]
    samples = {mode: [] for mode in modes}
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434", timeout=120, trust_env=False,
    ) as client:
        version = await client.get("/api/version")
        version.raise_for_status()
        for seed in (2026, *SEEDS):
            order = modes.copy()
            Random(seed).shuffle(order)
            for mode in order:
                row = await measure(client, seed, *mode, prompt_style)
                if seed != 2026:
                    samples[mode].append(row)

    results = []
    for (valid, early), rows in samples.items():
        times, calls, prompt, output, correct = zip(*rows, strict=True)
        latency = quantiles(times, n=100, method="inclusive")
        rng = Random(2026)
        bootstrap = [mean(rng.choices(times, k=len(rows))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        case = "valid" if valid else "invalid"
        policy = "early" if early else "full"
        results.append({
            "configuration": f"{case}_{policy}", "runs": len(rows), "seeds": SEEDS,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms per graph", "model_calls": sum(calls),
            "prompt_eval_tokens": sum(prompt), "output_tokens": sum(output),
            "exact_matches": sum(correct), "model": MODEL, "ollama": version.json()["version"],
            "host": platform.platform(), "python": platform.python_version(),
            "prompt_style": prompt_style,
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-style", choices=("json", "record"), default="record")
    print(json.dumps(asyncio.run(run(parser.parse_args().prompt_style)), indent=2))
