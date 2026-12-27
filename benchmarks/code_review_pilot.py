"""Compare generation and review of Python expressions on three platforms."""

import ast
import asyncio
import json
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from platform_pilot import SEEDS
from rag_pilot import MODEL

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

OLLAMA = "http://127.0.0.1:11434/api/chat"
WEBHOOK = "http://127.0.0.1:5678/webhook/code-review-pilot"
REVIEW = "\nReview the draft for correctness and return the final Python expression only.\nDraft: "


class State(TypedDict, total=False):
    request: dict
    draft: dict
    review: dict


def expression(source: str) -> str | None:
    source = source.strip()
    if source.startswith("```") and source.endswith("```"):
        source = source.partition("\n")[2][:-3].strip()
    try:
        return ast.dump(ast.parse(source, mode="eval"))
    except (SyntaxError, ValueError, RecursionError):
        return None


async def run() -> list[dict]:
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        async def call(url: str, payload: dict) -> dict:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            return response.json()

        async def generate(state: State) -> dict:
            return {"draft": await call(OLLAMA, state["request"])}

        async def review(state: State) -> dict:
            request = state["request"]
            prompt = request["messages"][0]["content"]
            prompt += REVIEW + state["draft"]["message"]["content"]
            payload = {**request, "messages": [{"role": "user", "content": prompt}]}
            return {"review": await call(OLLAMA, payload)}

        async def draft_agent(inputs: tuple[str, ...]) -> str:
            return json.dumps(await generate({"request": json.loads(inputs[0])}))

        async def review_agent(inputs: tuple[str, ...]) -> str:
            state = {"request": json.loads(inputs[0]), **json.loads(inputs[1])}
            return json.dumps(await review(state))

        async def input_agent(inputs: tuple[str, ...]) -> str:
            return inputs[0]

        engine = Orchestrator({"input": input_agent, "draft": draft_agent, "review": review_agent})

        async def orchestrator(request: dict) -> dict:
            result = await engine.run([
                Task("input", "input", input=json.dumps(request)),
                Task("draft", "draft", ("input",)),
                Task("review", "review", ("input", "draft")),
            ])
            return {**json.loads(result["draft"]), **json.loads(result["review"])}

        graph = StateGraph(State)
        graph.add_node("input", lambda state: {"request": state["request"]})
        graph.add_node("draft", generate)
        graph.add_node("review", review)
        graph.add_edge(START, "input")
        graph.add_edge("input", "draft")
        graph.add_edge("draft", "review")
        graph.add_edge("review", END)
        compiled = graph.compile()

        async def langgraph(request: dict) -> dict:
            return await compiled.ainvoke({"request": request})

        async def n8n(request: dict) -> dict:
            return await call(WEBHOOK, request)

        runners = {"orchestrator": orchestrator, "langgraph": langgraph, "n8n": n8n}
        samples = {name: [] for name in runners}
        for seed in (-1, *SEEDS):
            number = seed + 2
            operation, symbol = (("addition of", "+"), ("subtraction of", "-"), ("multiplication by", "*"))[seed % 3]
            instruction = (
                f"Write one Python expression for {operation} {number}, with x as the left operand. "
                "Return only the expression."
            )
            request = {
                "model": MODEL,
                "stream": False,
                "messages": [{"role": "user", "content": instruction}],
                "options": {"temperature": 0, "num_predict": 64, "seed": max(seed, 0)},
            }
            expected = expression(f"x {symbol} {number}")
            order = list(runners)
            Random(seed).shuffle(order)
            for name in order:
                start = perf_counter_ns()
                result = await runners[name](request)
                duration = (perf_counter_ns() - start) / 1_000_000
                if seed >= 0:
                    samples[name].append((duration, expected, result))

    results = []
    for name, rows in samples.items():
        durations = [duration for duration, _, _ in rows]
        random = Random(2026)
        bootstrap = [mean(random.choices(durations, k=len(rows))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        latency = quantiles(durations, n=100, method="inclusive")
        completions = [row[2][step] for row in rows for step in ("draft", "review")]
        results.append({
            "configuration": name,
            "runs": len(rows),
            "seeds": SEEDS,
            "p50": latency[49],
            "p95": latency[94],
            "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms",
            "draft_exact_matches": sum(
                expression(result["draft"]["message"]["content"]) == expected
                for _, expected, result in rows
            ),
            "exact_matches": sum(
                expression(result["review"]["message"]["content"]) == expected
                for _, expected, result in rows
            ),
            "model": MODEL,
            "model_calls": len(completions),
            "prompt_tokens": sum(item["prompt_eval_count"] for item in completions),
            "completion_tokens": sum(item["eval_count"] for item in completions),
        })
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
