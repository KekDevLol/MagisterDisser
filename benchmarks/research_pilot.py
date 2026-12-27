"""Compare a fixed two-source research workflow on three platforms."""

import asyncio
import json
import platform
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from random import Random
from statistics import mean, quantiles
from threading import Thread
from time import perf_counter_ns
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from platform_pilot import SEEDS

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

CORPUS_PORT = 18765
MODEL = "qwen2.5:0.5b"
CASES = (2026, *SEEDS)
ORDERS = {seed: {"id": f"order-{seed}", "age_days": 10 if seed % 2 == 0 else 40} for seed in CASES}
POLICIES = {
    seed: {"id": f"policy-{seed}", "limit_days": 30, "code": str(Random(seed).randint(1000, 9999))}
    for seed in CASES
}


class CorpusHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        try:
            kind, number = self.path.strip("/").split("/")
            item = {"orders": ORDERS, "policies": POLICIES}[kind][int(number)]
        except (KeyError, ValueError):
            self.send_error(404)
            return
        body = json.dumps(item).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


def verify(order: dict, policy: dict) -> dict:
    return {
        "eligible": order["age_days"] <= policy["limit_days"],
        "sources": [order["id"], policy["id"]],
        "code": policy["code"],
    }


def answer(facts: dict, completion: dict | None = None) -> dict:
    if facts["eligible"] and completion is None:
        raise ValueError("Eligible order requires a model result")
    code = completion["message"]["content"].strip() if completion and facts["eligible"] else None
    return {
        "eligible": facts["eligible"],
        "sources": facts["sources"],
        "code": code,
        "model_calls": int(completion is not None),
        "prompt_tokens": completion["prompt_eval_count"] if completion else 0,
        "output_tokens": completion["eval_count"] if completion else 0,
    }


class State(TypedDict, total=False):
    seed: int
    order: dict
    policy: dict
    facts: dict
    answer: dict


async def benchmark() -> list[dict]:
    async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
        async def fetch(kind: str, seed: int) -> dict:
            response = await client.get(f"http://127.0.0.1:{CORPUS_PORT}/{kind}/{seed}")
            response.raise_for_status()
            return response.json()

        async def generate(facts: dict) -> dict:
            prompt = (
                f"Record: This order has verification code {facts['code']}.\n"
                "Question: What is the verification code? Return only the four digits."
            )
            response = await client.post("http://127.0.0.1:11434/api/chat", json={
                "model": MODEL, "stream": False,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0, "num_predict": 16},
            })
            response.raise_for_status()
            return answer(facts, response.json())

        async def order_agent(inputs: tuple[str, ...]) -> str:
            return json.dumps(await fetch("orders", int(inputs[0])))

        async def policy_agent(inputs: tuple[str, ...]) -> str:
            return json.dumps(await fetch("policies", int(inputs[0])))

        async def verify_agent(inputs: tuple[str, ...]) -> str:
            return json.dumps(verify(*(json.loads(item) for item in inputs)))

        async def generate_agent(inputs: tuple[str, ...]) -> str:
            return json.dumps(await generate(json.loads(inputs[0])))

        engine = Orchestrator({
            "order": order_agent, "policy": policy_agent, "verify": verify_agent,
            "generate": generate_agent,
        })

        def stop(task_id: str, output: object) -> bool:
            return task_id == "verify" and isinstance(output, str) and not json.loads(output)["eligible"]

        async def orchestrator(seed: int, early: bool) -> dict:
            result = await engine.run([
                Task("order", "order", input=str(seed)),
                Task("policy", "policy", input=str(seed)),
                Task("verify", "verify", ("order", "policy")),
                Task("generate", "generate", ("verify",)),
            ], stop_when=stop if early else None)
            if "generate" in result:
                return json.loads(result["generate"])
            return answer(json.loads(result["verify"]))

        async def graph_order(state: State) -> dict:
            return {"order": await fetch("orders", state["seed"])}

        async def graph_policy(state: State) -> dict:
            return {"policy": await fetch("policies", state["seed"])}

        async def graph_generate(state: State) -> dict:
            return {"answer": await generate(state["facts"])}

        graph = StateGraph(State)
        graph.add_node("get_order", graph_order)
        graph.add_node("get_policy", graph_policy)
        graph.add_node("verify", lambda state: {"facts": verify(state["order"], state["policy"])})
        graph.add_node("generate", graph_generate)
        graph.add_edge(START, "get_order")
        graph.add_edge(START, "get_policy")
        graph.add_edge(["get_order", "get_policy"], "verify")
        graph.add_edge("verify", "generate")
        graph.add_edge("generate", END)
        compiled = graph.compile()

        async def langgraph(seed: int) -> dict:
            return (await compiled.ainvoke({"seed": seed}))["answer"]

        async def n8n(seed: int) -> dict:
            response = await client.post("http://127.0.0.1:5678/webhook/research-pilot", json={"seed": seed})
            response.raise_for_status()
            return response.json()

        runners = {
            "orchestrator_full": lambda seed: orchestrator(seed, False),
            "orchestrator_early": lambda seed: orchestrator(seed, True),
            "langgraph": langgraph, "n8n": n8n,
        }
        samples = {name: [] for name in runners}
        for seed in CASES:
            order = list(runners)
            Random(seed).shuffle(order)
            expected = (seed % 2 == 0, [f"order-{seed}", f"policy-{seed}"],
                        POLICIES[seed]["code"] if seed % 2 == 0 else None)
            for name in order:
                started = perf_counter_ns()
                value = await runners[name](seed)
                elapsed = (perf_counter_ns() - started) / 1_000_000
                actual = (value["eligible"], value["sources"], value["code"])
                if seed in SEEDS:
                    samples[name].append((elapsed, actual == expected, value))
    return summarize(samples)


def summarize(samples: dict) -> list[dict]:
    results = []
    for name, rows in samples.items():
        times, matches, values = zip(*rows, strict=True)
        latency = quantiles(times, n=100, method="inclusive")
        rng = Random(2026)
        bootstrap = [mean(rng.choices(times, k=len(rows))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        results.append({
            "configuration": name, "runs": len(rows), "seeds": SEEDS,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms", "exact_matches": sum(matches), "model": MODEL,
            "model_calls": sum(value["model_calls"] for value in values),
            "prompt_tokens": sum(value["prompt_tokens"] for value in values),
            "output_tokens": sum(value["output_tokens"] for value in values),
            "host": platform.platform(), "python": platform.python_version(),
        })
    return results


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", CORPUS_PORT), CorpusHandler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            results = asyncio.run(benchmark())
        finally:
            server.shutdown()
            worker.join()
    print(json.dumps(results, indent=2))
