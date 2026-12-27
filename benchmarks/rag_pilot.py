"""Compare retrieval and generation using a shared Ollama backend."""

import argparse
import asyncio
import json
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from platform_pilot import SEEDS

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

MODEL = "qwen2.5:0.5b"
DOCUMENTS = {
    f"device-{index:02}": str(random_value)
    for index, random_value in enumerate(Random(2026).sample(range(1000, 9999), 30))
}


def retrieve(item: dict) -> str:
    return (
        f"Record: {item['key']} has verification code {item['documents'][item['key']]}.\n"
        "Question: What is the verification code? Return only the four digits."
    )


class State(TypedDict, total=False):
    item: dict
    prompt: str
    completion: dict


async def run(model_url: str, n8n_url: str) -> list[dict]:
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        async def generate(prompt: str) -> dict:
            response = await client.post(model_url + "/api/chat", json={
                "model": MODEL, "stream": False,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0, "num_predict": 16},
            })
            response.raise_for_status()
            return response.json()

        async def retrieve_agent(inputs: tuple[str, ...]) -> str:
            return retrieve(json.loads(inputs[0]))

        async def generate_agent(inputs: tuple[str, ...]) -> str:
            return json.dumps(await generate(inputs[0]))

        engine = Orchestrator({"retrieve": retrieve_agent, "generate": generate_agent})

        async def orchestrator(item: dict) -> dict:
            result = await engine.run([
                Task("retrieve", "retrieve", input=json.dumps(item)),
                Task("generate", "generate", ("retrieve",)),
            ])
            return json.loads(result["generate"])

        async def graph_generate(state: State) -> dict:
            return {"completion": await generate(state["prompt"])}

        graph = StateGraph(State)
        graph.add_node("retrieve", lambda state: {"prompt": retrieve(state["item"])})
        graph.add_node("generate", graph_generate)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        compiled = graph.compile()

        async def langgraph(item: dict) -> dict:
            return (await compiled.ainvoke({"item": item}))["completion"]

        async def n8n(item: dict) -> dict:
            response = await client.post(n8n_url, json=item)
            response.raise_for_status()
            return response.json()

        runners = {"orchestrator": orchestrator, "langgraph": langgraph, "n8n": n8n}
        samples = {name: [] for name in runners}
        for seed in (-1, *SEEDS):
            key = f"device-{max(seed, 0):02}"
            item = {"key": key, "documents": DOCUMENTS}
            order = list(runners)
            Random(seed).shuffle(order)
            for name in order:
                start = perf_counter_ns()
                result = await runners[name](item)
                end_to_end = (perf_counter_ns() - start) / 1_000_000
                server = result["total_duration"] / 1_000_000
                correct = result["message"]["content"].strip() == DOCUMENTS[key]
                if seed >= 0:
                    samples[name].append((end_to_end, server, correct))

    results = []
    for name, rows in samples.items():
        durations, server_durations, correctness = zip(*rows, strict=True)
        random = Random(2026)
        bootstrap = [mean(random.choices(durations, k=len(rows))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        latency = quantiles(durations, n=100, method="inclusive")
        results.append({
            "configuration": name,
            "runs": len(rows),
            "seeds": SEEDS,
            "p50": latency[49],
            "p95": latency[94],
            "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "ollama_p50": quantiles(server_durations, n=100, method="inclusive")[49],
            "latency_unit": "ms",
            "exact_matches": sum(correctness),
            "model": MODEL,
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-url", default="http://127.0.0.1:11434")
    parser.add_argument("--n8n-url", default="http://127.0.0.1:5678/webhook/rag-pilot")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.model_url.rstrip("/"), args.n8n_url)), indent=2))
