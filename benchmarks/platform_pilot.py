"""Compare a deterministic fan-out/fan-in DAG across workflow platforms."""

import argparse
import asyncio
import json
import platform
from collections.abc import Awaitable, Callable
from importlib.metadata import version
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns
from typing import TypedDict

import httpx

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

SEEDS = tuple(range(30))


class State(TypedDict, total=False):
    value: int
    doubled: int
    squared: int
    result: int


Runner = Callable[[int], Awaitable[int]]


def langgraph_runner() -> Runner:
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(State)
    graph.add_node("double", lambda state: {"doubled": state["value"] * 2})
    graph.add_node("square", lambda state: {"squared": state["value"] ** 2})
    graph.add_node("join", lambda state: {"result": state["doubled"] + state["squared"]})
    graph.add_edge(START, "double")
    graph.add_edge(START, "square")
    graph.add_edge(["double", "square"], "join")
    graph.add_edge("join", END)
    compiled = graph.compile()

    async def run(value: int) -> int:
        return (await compiled.ainvoke({"value": value}))["result"]

    return run


def orchestrator_runner() -> Runner:
    async def double(inputs: tuple[str, ...]) -> str:
        return str(int(inputs[0]) * 2)

    async def square(inputs: tuple[str, ...]) -> str:
        return str(int(inputs[0]) ** 2)

    async def join(inputs: tuple[str, ...]) -> str:
        return str(sum(map(int, inputs)))

    engine = Orchestrator({"double": double, "square": square, "join": join})

    async def run(value: int) -> int:
        results = await engine.run([
            Task("double", "double", input=str(value)),
            Task("square", "square", input=str(value)),
            Task("join", "join", ("double", "square")),
        ])
        return int(results["join"])

    return run


async def benchmark(runners: dict[str, Runner]) -> list[dict]:
    values = {seed: Random(seed).randint(-1000, 1000) for seed in SEEDS}
    samples = {name: [] for name in runners}
    for name, run in runners.items():
        for value in values.values():
            if await run(value) != value * (value + 2):
                raise ValueError(f"{name}: incorrect answer for {value}")

    for seed, value in values.items():
        order = list(runners)
        Random(seed).shuffle(order)
        for name in order:
            start = perf_counter_ns()
            result = await runners[name](value)
            elapsed = (perf_counter_ns() - start) / 1_000_000
            if result != value * (value + 2):
                raise ValueError(f"{name}: incorrect answer for seed {seed}")
            samples[name].append(elapsed)

    aggregates = []
    for name, durations in samples.items():
        random = Random(2026)
        bootstrap = [mean(random.choices(durations, k=len(durations))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        latency = quantiles(durations, n=100, method="inclusive")
        aggregates.append({
            "configuration": name,
            "runs": len(durations),
            "seeds": SEEDS,
            "p50": latency[49],
            "p95": latency[94],
            "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms",
            "measurement_boundary": "HTTP round trip" if name == "n8n" else "in-process",
            "host": platform.platform(),
            "python": platform.python_version(),
            "exact_matches": len(durations),
        })
    return aggregates


async def run_comparison(n8n_url: str | None) -> None:
    versions = {
        "orchestrator": version("thesis-agent-orchestrator"),
        "langgraph": version("langgraph"),
        "n8n": "1.123.0",
    }
    runners = {"orchestrator": orchestrator_runner(), "langgraph": langgraph_runner()}
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
        if n8n_url is not None:
            async def n8n(value: int) -> int:
                response = await client.post(n8n_url, json={"value": value})
                response.raise_for_status()
                result = response.json()["result"]
                if type(result) is not int:
                    raise ValueError("n8n response must contain an integer result")
                return result

            runners["n8n"] = n8n
        results = await benchmark(runners)
    for row in results:
        row["version"] = versions[row["configuration"]]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n8n-url", default="http://127.0.0.1:5678/webhook/dag-pilot")
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_comparison(None if args.local_only else args.n8n_url))
