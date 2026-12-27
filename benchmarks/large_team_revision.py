"""Measure full and cached reruns after changing one incident report."""

import argparse
import asyncio
import json
import platform
import re
import sys
from importlib.metadata import version as package_version
from random import Random
from statistics import mean, quantiles
from time import perf_counter
from typing import TypedDict

import httpx
from audit_evidence import (
    ACTIVE_PROMPT,
    EXPORT_FOOTER,
    OUTPUT_SCHEMA,
    PROMPT,
    project_evidence,
    release_document,
    resolve_release_code,
)
from langgraph.cache.memory import InMemoryCache
from langgraph.graph import END, START, StateGraph
from langgraph.types import CachePolicy
from large_team_pilot import AGENTS, OLLAMA, model_request, text, workload

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

N8N = "http://127.0.0.1:5678/webhook/large-team-revision"


def langgraph_runner(workers, *, cache):
    state = TypedDict("State", {"payloads": dict, **{name: str for name in workers}})
    graph = StateGraph(state)

    def add_task(agent):
        name, dependencies = agent["id"], agent["dependencies"]

        def inputs(state):
            return (*[state[parent] for parent in dependencies], state["payloads"][name])

        async def invoke(state):
            return {name: await workers[name](inputs(state))}

        def cache_key(state):
            return json.dumps(inputs(state)).encode("utf-8")

        policy = CachePolicy(key_func=cache_key) if cache else None
        graph.add_node(name, invoke, cache_policy=policy)

    for agent in AGENTS:
        add_task(agent)
    for agent in AGENTS:
        graph.add_edge(agent["dependencies"] or START, agent["id"])
    graph.add_edge("Coordinator", END)
    compiled = graph.compile(cache=InMemoryCache() if cache else None)

    async def run(tasks):
        return await compiled.ainvoke(
            {"payloads": {task.id: task.input for task in tasks}},
            config={"max_concurrency": 12},
        )

    return run


async def benchmark(
    seeds, *, deterministic_merge=False, compare_langgraph=False, compare_n8n=False, compare_projection=False,
    release_records=False, resolve_typed=False,
):
    samples = {"full": [], "cached": []}
    originals = {"full_document": 0, "projected_document": 0}
    if resolve_typed:
        samples = {"typed_full": [], "typed_cached": [], "typed_unknown_cached": []}
    elif compare_projection:
        samples.update({"projected_full": [], "projected_cached": []})
    if compare_langgraph:
        samples.update({"langgraph_full": [], "langgraph_cached": []})
    if compare_n8n:
        samples.update({"n8n_full": [], "n8n_reuse": []})
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        version = await client.get(OLLAMA + "/api/version")
        version.raise_for_status()
        for seed in (2026, *seeds):
            item, expected = workload(seed)
            original = expected["Coordinator"]
            source = tuple(item["documents"])[seed % 12]
            old = expected[source][0]
            new = next(str(code) for code in range(100, 1000) if str(code) not in original)
            if release_records:
                rng = Random(seed)
                for name, document in item["documents"].items():
                    item["documents"][name] = release_document(document, expected[name][0], rng)
                    item["prompts"][name] = PROMPT
                old_record = f"Release {old} | review=accepted | scope=production"
                new_record = f"Release {new} | review=accepted | scope=production"
            else:
                old_record, new_record = f"ACTIVE_CODE: {old}.", f"ACTIVE_CODE: {new}."
                if compare_projection:
                    item["prompts"].update(dict.fromkeys(item["documents"], ACTIVE_PROMPT))
            documents = item["documents"] | {
                source: item["documents"][source].replace(old_record, new_record)
            }
            if compare_projection and seed % 6 == 0:
                documents[source] += f"\n{EXPORT_FOOTER}"
            unknown_documents = documents | {source: documents[source] + "\nExport annotation: manual review."}
            updated = [new if code == old else code for code in original]
            calls = []
            executed = []

            def worker(agent, calls, executed, *, project=False):
                async def invoke(inputs):
                    executed.append(agent["id"])
                    if deterministic_merge and agent["dependencies"]:
                        return " ".join(inputs[:-1])
                    local = json.loads(inputs[-1])
                    fallback = False
                    if resolve_typed:
                        code = resolve_release_code(local["documents"][agent["id"]])
                        if code is not None:
                            return code
                        fallback = True
                    if project:
                        name = agent["id"]
                        document = local["documents"][name]
                        evidence = project_evidence(document, release_records=release_records)
                        fallback = evidence == document
                        local["documents"][name] = evidence
                    request = model_request(agent, local, inputs[:-1])
                    if compare_projection:
                        request["format"] = OUTPUT_SCHEMA
                        request["options"]["num_predict"] = 32
                    if release_records:
                        request["model"] = "qwen3:1.7b"
                    response = await client.post(OLLAMA + "/api/chat", json=request)
                    response.raise_for_status()
                    reply = response.json()
                    calls.append((agent["id"], reply["prompt_eval_count"], reply["eval_count"], fallback))
                    answer = text(reply)
                    if compare_projection:
                        return str(json.loads(answer)["code"])
                    if deterministic_merge:
                        codes = re.findall(r"(?<!\d)\d{3}(?!\d)", answer)
                        if len(codes) != 1:
                            raise ValueError(f"Expected one code from {agent['id']}: {answer!r}")
                        return codes[0]
                    return answer

                return invoke

            def tasks(item, documents, *, cache):
                result = []
                for agent in AGENTS:
                    name = agent["id"]
                    local = {
                        "seed": item["seed"],
                        "prompts": {name: item["prompts"][name]},
                        "documents": {name: documents[name]} if name in documents else {},
                    }
                    result.append(Task(name, name, tuple(agent["dependencies"]), json.dumps(local), cache=cache))
                return result

            async def n8n(item, documents, previous):
                local = item | {"documents": documents}
                requests = {a["id"]: model_request(a, local, []) for a in AGENTS if not a["dependencies"]}
                response = await client.post(N8N, json={"requests": requests, "previous": previous})
                response.raise_for_status()
                return response.json()

            def exact(result, codes):
                return re.findall(r"(?<!\d)\d{3}(?!\d)", result["Coordinator"]) == codes

            workers = {agent["id"]: worker(agent, calls, executed) for agent in AGENTS}
            engine = Orchestrator(workers)
            initial_tasks = tasks(item, item["documents"], cache=True)
            baseline = await engine.run(initial_tasks, schedule="ready")
            if compare_projection:
                originals["full_document"] += int(seed != 2026 and exact(baseline, original))
            elif not exact(baseline, original):
                raise ValueError(f"Incorrect original report for seed {seed}: {baseline['Coordinator']!r}")
            if compare_projection and not resolve_typed:
                projected_engine = Orchestrator({
                    agent["id"]: worker(agent, calls, executed, project=True) for agent in AGENTS
                })
                projected_baseline = await projected_engine.run(initial_tasks, schedule="ready")
                originals["projected_document"] += int(seed != 2026 and exact(projected_baseline, original))
            if resolve_typed:
                unknown_engine = Orchestrator(workers)
                await unknown_engine.run(initial_tasks, schedule="ready")
            if compare_langgraph:
                langgraph_full = langgraph_runner(workers, cache=False)
                langgraph_cached = langgraph_runner(workers, cache=True)
                if not exact(await langgraph_cached(initial_tasks), original):
                    raise ValueError(f"Incorrect original LangGraph report for seed {seed}")
            if compare_n8n:
                n8n_original = await n8n(item, item["documents"], {})
                if not exact({name: row["value"] for name, row in n8n_original["results"].items()}, original):
                    raise ValueError(f"Incorrect original n8n report for seed {seed}")
            order = list(samples)
            Random(seed).shuffle(order)
            for mode in order:
                calls.clear()
                executed.clear()
                start = perf_counter()
                full = mode == "full" or mode.endswith("_full")
                use_unknown = mode == "typed_unknown_cached"
                updated_tasks = tasks(item, unknown_documents if use_unknown else documents, cache=not full)
                if mode.startswith("n8n_"):
                    previous = n8n_original["results"] if mode == "n8n_reuse" else {}
                    reply = await n8n(item, documents, previous)
                    result = {name: row["value"] for name, row in reply["results"].items()}
                    executed.extend(reply["executed"])
                    model_calls, input_tokens, output_tokens = reply["calls"], reply["inputTokens"], reply["outputTokens"]
                elif mode == "langgraph_cached":
                    result = await langgraph_cached(updated_tasks)
                elif mode == "langgraph_full":
                    result = await langgraph_full(updated_tasks)
                elif mode.startswith("projected_"):
                    result = await projected_engine.run(updated_tasks, schedule="ready")
                elif use_unknown:
                    result = await unknown_engine.run(updated_tasks, schedule="ready")
                else:
                    result = await engine.run(updated_tasks, schedule="ready")
                elapsed = (perf_counter() - start) * 1000
                if not mode.startswith("n8n_"):
                    model_calls = len(calls)
                    input_tokens = sum(call[1] for call in calls)
                    output_tokens = sum(call[2] for call in calls)
                if resolve_typed and model_calls != int(use_unknown):
                    raise ValueError(f"Unexpected model calls in {mode}, seed {seed}: {model_calls}")
                if not full:
                    reviewer = next(agent["id"] for agent in AGENTS if source in agent["dependencies"])
                    expected_tasks = {source, reviewer, "Coordinator"}
                    if compare_projection and result[source] == (
                        projected_baseline if mode == "projected_cached" else baseline
                    )[source]:
                        expected_tasks = {source}
                    if set(executed) != expected_tasks or len(executed) != len(expected_tasks):
                        raise ValueError(f"Unexpected invalidation for seed {seed}: {executed}")
                elif len(executed) != len(AGENTS):
                    raise ValueError(f"Incomplete full rerun for seed {seed}: {executed}")
                matches = exact(result, updated)
                if not matches:
                    path = [source]
                    for agent in AGENTS:
                        if set(agent["dependencies"]).intersection(path):
                            path.append(agent["id"])
                    print(
                        f"{mode} seed={seed} expected={updated} actual={result['Coordinator']!r}",
                        file=sys.stderr,
                    )
                    for node in path:
                        before = projected_baseline if mode.startswith("projected_") else baseline
                        print(f"  {node}: before={before[node]!r} after={result[node]!r}", file=sys.stderr)
                if seed != 2026:
                    samples[mode].append((
                        elapsed, model_calls, input_tokens, output_tokens, matches, sum(call[3] for call in calls),
                        result[source] == new,
                    ))
                print(
                    f"{mode} seed={seed} ms={elapsed:.1f} tasks={len(executed)} calls={model_calls}",
                    file=sys.stderr, flush=True,
                )

    results = []
    for mode, rows in samples.items():
        times = [row[0] for row in rows]
        rng = Random(2026)
        bounds = quantiles([mean(rng.choices(times, k=len(times))) for _ in range(2000)], n=40)
        latency = quantiles(times, n=100, method="inclusive") if len(times) > 1 else times * 99
        results.append({
            "configuration": mode, "runs": len(rows), "seeds": seeds,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]], "latency_unit": "ms",
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "model_calls": sum(row[1] for row in rows),
            "prompt_tokens": sum(row[2] for row in rows),
            "output_tokens": sum(row[3] for row in rows),
            "exact_matches": sum(row[4] for row in rows),
            "projection_fallbacks": sum(row[5] for row in rows),
            "evidence_layout": ("release_records" if release_records else "active_code") if compare_projection else None,
            "extraction_model": "qwen3:1.7b" if release_records else "qwen3:0.6b",
            "typed_resolution": resolve_typed,
            "changed_document_exact": sum(row[6] for row in rows),
            "prompt_tokens_eligible_revisions": (
                sum(row[2] for seed, row in zip(seeds, rows, strict=True) if seed % 6)
                if compare_projection else None
            ),
            "prompt_tokens_guard_revisions": (
                sum(row[2] for seed, row in zip(seeds, rows, strict=True) if not seed % 6)
                if compare_projection else None
            ),
            "original_reports_exact": (
                originals["projected_document" if mode.startswith("projected_") else "full_document"]
                if compare_projection else None
            ),
            "deterministic_merge": deterministic_merge,
            "langgraph_version": package_version("langgraph") if compare_langgraph else None,
            "ollama_version": version.json()["version"], "host": platform.platform(),
            "python": platform.python_version(),
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(30))
    parser.add_argument("--deterministic-merge", action="store_true")
    parser.add_argument("--compare-langgraph", action="store_true")
    parser.add_argument("--compare-n8n", action="store_true")
    parser.add_argument("--compare-projection", action="store_true")
    parser.add_argument("--release-records", action="store_true")
    parser.add_argument("--resolve-typed", action="store_true")
    args = parser.parse_args()
    if args.compare_n8n and not args.deterministic_merge:
        parser.error("--compare-n8n requires --deterministic-merge")
    if args.compare_projection and (not args.deterministic_merge or args.compare_langgraph or args.compare_n8n):
        parser.error("--compare-projection requires --deterministic-merge and runs on the orchestrator")
    if args.release_records and not args.compare_projection:
        parser.error("--release-records requires --compare-projection")
    if args.resolve_typed and not args.release_records:
        parser.error("--resolve-typed requires --release-records")
    seeds = list(range(30)) if args.seed is None else [args.seed]
    print(json.dumps(asyncio.run(benchmark(
        seeds, deterministic_merge=args.deterministic_merge, compare_langgraph=args.compare_langgraph,
        compare_n8n=args.compare_n8n, compare_projection=args.compare_projection, release_records=args.release_records,
        resolve_typed=args.resolve_typed,
    )), indent=2))
