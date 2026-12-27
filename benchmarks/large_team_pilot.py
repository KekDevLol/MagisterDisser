"""Compare 16 model-backed agents on a shared collection of incident reports."""

import argparse
import asyncio
import json
import platform
import re
import sys
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter
from typing import TypedDict

import httpx
from langgraph.graph import END, START, StateGraph

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

AGENTS = json.loads(Path(__file__).with_name("large-team-agents.json").read_text(encoding="utf-8"))
OLLAMA = "http://127.0.0.1:11434"
N8N = "http://127.0.0.1:5678/webhook/large-team"


def workload(seed):
    rng = Random(seed)
    values = iter(rng.sample(range(100, 1000), 12))
    documents, prompts, expected = {}, {}, {}
    for agent in AGENTS:
        name = agent["id"]
        if not agent["dependencies"]:
            code = str(next(values))
            notes = [
                f"During inspection {index}, the {rng.choice(('transit', 'inventory', 'billing', 'support'))} "
                f"team recorded status {rng.choice(('pending', 'reviewed', 'settled', 'confirmed'))}. "
                "The observation was filed in the routine log."
                for index in range(28)
            ]
            notes.insert(rng.randint(5, 22), f"ACTIVE_CODE: {code}. This is the approved incident code.")
            expected[name] = [code]
            documents[name] = "\n".join(notes)
            prompts[name] = "Extract ACTIVE_CODE from the following incident report. Output its three digits only."
        else:
            expected[name] = [code for parent in agent["dependencies"] for code in expected[parent]]
            prompts[name] = (
                f"Make a consolidated audit report containing all {len(expected[name])} three-digit codes. "
                "Copy the codes from the inputs below, in their original order. "
                "Return just the space-separated codes, one line, with no headings."
            )
    return {"seed": seed, "documents": documents, "prompts": prompts}, expected


def model_request(agent, item, responses):
    name = agent["id"]
    content = "\n".join(responses) if agent["dependencies"] else item["documents"][name]
    return {
        "model": agent["model"], "stream": False, "think": False,
        "options": {"temperature": 0, "num_ctx": 2048, "num_predict": agent["limit"], "seed": item["seed"]},
        "messages": [{"role": "user", "content": item["prompts"][name] + "\n" + content}],
    }


def text(response):
    return response["message"]["content"].strip()


async def benchmark(runs):
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        async def call(url, data):
            response = await client.post(url, json=data)
            if response.is_error:
                raise RuntimeError(f"{url}: {response.status_code} {response.text[:400]}")
            return response.json()

        async def generate(agent, item, responses):
            return await call(OLLAMA + "/api/chat", model_request(agent, item, responses))

        def make_worker(agent):
            async def worker(inputs):
                item = json.loads(inputs[-1])
                responses = [text(json.loads(value)) for value in inputs[:-1]]
                return json.dumps(await generate(agent, item, responses))
            return worker

        engine = Orchestrator({agent["id"]: make_worker(agent) for agent in AGENTS})

        async def orchestrator(item):
            payload = json.dumps(item)
            tasks = [Task(a["id"], a["id"], tuple(a["dependencies"]), payload) for a in AGENTS]
            results = await engine.run(tasks, schedule="ready")
            return {name: json.loads(value) for name, value in results.items()}

        # Each node writes its own state field, so concurrent branches never
        # attempt to update the same channel.
        fields = {"item": dict, **{"result_" + a["id"]: dict for a in AGENTS}}
        state = TypedDict("State", fields)
        dag = StateGraph(state)

        def make_node(agent):
            async def invoke(state):
                inputs = [text(state["result_" + name]) for name in agent["dependencies"]]
                return {"result_" + agent["id"]: await generate(agent, state["item"], inputs)}
            return invoke

        for a in AGENTS:
            dag.add_node(a["id"], make_node(a))
        for a in AGENTS:
            dag.add_edge(a["dependencies"] or START, a["id"])
        dag.add_edge("Coordinator", END)
        compiled = dag.compile()

        async def langgraph(item):
            result = await compiled.ainvoke({"item": item}, config={"max_concurrency": 12})
            return {a["id"]: result["result_" + a["id"]] for a in AGENTS}

        async def n8n(item):
            return await call(N8N, item)

        runners = {"orchestrator": orchestrator, "langgraph": langgraph, "n8n": n8n}
        samples = {name: [] for name in runners}
        models = {}
        for seed in (2026, *range(runs)):
            item, expected = workload(seed)
            order = list(runners)
            Random(seed).shuffle(order)
            for name in order:
                started = perf_counter()
                result = await runners[name](item)
                elapsed = (perf_counter() - started) * 1000
                if set(result) != set(expected):
                    raise ValueError(f"Incomplete execution: {name}, seed {seed}")
                answers = {node: re.findall(r"(?<!\d)\d{3}(?!\d)", text(reply))
                           for node, reply in result.items()}
                final = answers["Coordinator"]
                row = {
                    "ms": elapsed, "exact": int(final == expected["Coordinator"]),
                    "recovered": len(set(final) & set(expected["Coordinator"])),
                    "unexpected": len(set(final) - set(expected["Coordinator"])),
                    "readers_exact": sum(answers[a] == expected[a] for a in answers if a.startswith("Read")),
                    "reviewers_exact": sum(answers[a] == expected[a] for a in answers if a.startswith("Review")),
                    "prompt_tokens": sum(reply["prompt_eval_count"] for reply in result.values()),
                    "output_tokens": sum(reply["eval_count"] for reply in result.values()),
                }
                if seed != 2026:
                    samples[name].append(row)
                print(f"{name} seed={seed} ms={elapsed:.0f} facts={row['recovered']}/12",
                      file=sys.stderr, flush=True)
            if seed == 2026:
                loaded = await client.get(OLLAMA + "/api/ps")
                loaded.raise_for_status()
                models = {m["name"]: {k: m.get(k) for k in ("digest", "size", "size_vram", "context_length")}
                          for m in loaded.json()["models"]}
        version = await client.get(OLLAMA + "/api/version")
        version.raise_for_status()

    results = []
    for name, rows in samples.items():
        times = [row["ms"] for row in rows]
        rng = Random(2026)
        bounds = quantiles([mean(rng.choices(times, k=len(times))) for _ in range(2000)], n=40)
        latency = quantiles(times, n=100, method="inclusive") if len(times) > 1 else [times[0]] * 99
        results.append({
            "configuration": name, "runs": len(rows), "seeds": list(range(runs)),
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]], "latency_unit": "ms",
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "exact_matches": sum(row["exact"] for row in rows),
            "mean_recovered_facts": mean(row["recovered"] for row in rows),
            "unexpected_facts": sum(row["unexpected"] for row in rows),
            "reader_exact_matches": sum(row["readers_exact"] for row in rows),
            "reviewer_exact_matches": sum(row["reviewers_exact"] for row in rows),
            "model_calls": len(AGENTS) * len(rows),
            "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "output_tokens": sum(row["output_tokens"] for row in rows),
            "ollama_version": version.json()["version"], "warmup_resident_models": models,
            "host": platform.platform(), "python": platform.python_version(),
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(benchmark(1 if args.smoke else 30)), indent=2))
