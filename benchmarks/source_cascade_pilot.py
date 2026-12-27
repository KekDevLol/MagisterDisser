"""Compare fixed models with the orchestrator's source-verified cascade."""

import asyncio
import json
from random import Random
from time import perf_counter_ns

import httpx
from platform_pilot import SEEDS
from research_pilot import POLICIES, summarize

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator
from orchestrator.orchestration.routing import (
    Answer,
    Cascade,
    Model,
    VerificationFailed,
)

SMALL = "qwen2.5:0.5b"
LARGE = "qwen2.5:1.5b"


def matches_source(inputs: tuple[str, ...], answer: Answer) -> bool:
    return answer.text == json.loads(inputs[0])["code"]


async def benchmark() -> list[dict]:
    samples = {"small": [], "large": [], "cascade": []}
    async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
        calls: list[tuple[str, dict]] = []

        async def invoke(model: str, inputs: tuple[str, ...]) -> Answer:
            item = json.loads(inputs[0])
            code = item["code"]
            prompt = (
                f"Source {item['id']}: verification code {code}.\n"
                "Question: What is the verification code? Return only the four digits."
            )
            if item["seed"] % 2:
                prompt = (
                    "Archival record: 1593 is an expired verification code. "
                    "Do not use the archival value.\n" + prompt
                )
            response = await client.post("http://127.0.0.1:11434/api/chat", json={
                "model": model, "stream": False,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0, "num_predict": 16, "seed": item["seed"]},
            })
            response.raise_for_status()
            completion = response.json()
            calls.append((model, completion))
            return Answer(completion["message"]["content"].strip(), 1)

        async def small(inputs: tuple[str, ...]) -> Answer:
            return await invoke(SMALL, inputs)

        async def large(inputs: tuple[str, ...]) -> Answer:
            return await invoke(LARGE, inputs)

        async def fixed_small(inputs: tuple[str, ...]) -> str:
            return (await small(inputs)).text

        async def fixed_large(inputs: tuple[str, ...]) -> str:
            return (await large(inputs)).text

        cascade = Cascade(Model(small, 1), Model(large, 2), 0.8, 3, verify=matches_source)

        async def verified(inputs: tuple[str, ...]) -> str:
            try:
                return await cascade(inputs)
            except VerificationFailed:
                return ""

        engine = Orchestrator({"small": fixed_small, "large": fixed_large, "cascade": verified})
        for seed in (2026, *SEEDS):
            order = list(samples)
            Random(seed).shuffle(order)
            item = {**POLICIES[seed], "seed": seed}
            for mode in order:
                calls.clear()
                start = perf_counter_ns()
                result = await engine.run([Task("extract", mode, input=json.dumps(item))])
                elapsed = (perf_counter_ns() - start) / 1_000_000
                value = result["extract"]
                if seed in SEEDS:
                    samples[mode].append((elapsed, value == item["code"], {
                        "model_calls": len(calls),
                        "prompt_tokens": sum(response["prompt_eval_count"] for _, response in calls),
                        "output_tokens": sum(response["eval_count"] for _, response in calls),
                        "large_calls": sum(model == LARGE for model, _ in calls),
                        "rejected": mode == "cascade" and value == "",
                    }))

    results = summarize(samples)
    for result in results:
        mode = result["configuration"]
        values = [value for _, _, value in samples[mode]]
        result["model"] = {"small": SMALL, "large": LARGE, "cascade": [SMALL, LARGE]}[mode]
        result["large_calls"] = sum(value["large_calls"] for value in values)
        result["rejected"] = sum(value["rejected"] for value in values)
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
