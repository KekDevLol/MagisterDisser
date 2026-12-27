"""Audit release evidence with 20 reviewers, four leads and a final coordinator."""

import argparse
import asyncio
import json
import platform
from contextlib import AsyncExitStack
from importlib.metadata import version
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter
from typing import TypedDict

import httpx
from artifact_peer_load import PeerPool
from langgraph.graph import END, START, StateGraph
from rust_artifact_peer_pilot import interval, metered_peer

from orchestrator.domain import ArtifactPayload, Task
from orchestrator.orchestration import Orchestrator
from orchestrator.orchestration.admission import ModelAdmission
from orchestrator.orchestration.cache import TaskCache
from orchestrator.orchestration.routing import (
    Answer,
    Cascade,
    Model,
    ScenarioBudget,
    VerificationFailed,
)

HERE = Path(__file__).parent
FILES = (
    "artifact-peer-language-results.json", "kv-routing-results.json",
    "kv-routing-guarded-results.json", "temporal-llm-recovery-verified-results.json",
    "large-team-platform-revision-results.json", "platform-pilot-results.json",
)
REVIEWERS = tuple(f"review_{i:02}" for i in range(20))
LEADS = tuple(f"lead_{i}" for i in range(4))
DAG = dict.fromkeys(REVIEWERS, ()) | {
    name: REVIEWERS[i * 5:(i + 1) * 5] for i, name in enumerate(LEADS)
} | {"release": LEADS}
SMALL, LARGE = "qwen2.5:0.5b", "qwen2.5:1.5b"
CONFIGS = ("orchestrator/full", "orchestrator/projection", "langgraph/projection", "orchestrator/revision-cache")
EXTERNAL = ("n8n/projection", "temporal/projection")
POLICY = (
    "You audit reproducibility evidence for a software release. "
    "A configuration passes only if at least 30 measured runs exist and every measured run passed its exact check. "
    "A group passes only if every child passes. No missing or failed item may be silently ignored. "
    'Return exactly a JSON object with gate set to PASS or BLOCK, e.g. {"gate":"BLOCK"}.\n'
)


def input_cases():
    reports = {name: (HERE / name).read_text(encoding="utf-8") for name in FILES}
    rows = [
        {"source": file, "configuration": row["configuration"], "runs": row["runs"], "exact": row["exact_matches"]}
        for file, text in reports.items() for row in json.loads(text) if "exact_matches" in row
    ]
    return rows, reports


def packet(rows, seed):
    rng = Random(seed)
    passing = [row for row in rows if not violations(row)]
    failing = [row for row in rows if violations(row)]
    chosen = rng.sample(passing, 20 if seed % 2 == 0 else 19)
    if seed % 2:
        chosen.extend(rng.sample(failing, 1))
    rng.shuffle(chosen)
    before = dict(zip(REVIEWERS, chosen, strict=True))
    change = next(name for name, row in before.items() if bool(violations(row)) == bool(seed % 2))
    alternatives = passing if seed % 2 else failing
    alternative = rng.choice([row for row in alternatives if row not in chosen])
    return before, before | {change: alternative}


def violations(row):
    return ([row["source"] + "#" + row["configuration"]]
            if row["runs"] < 30 or row["exact"] != row["runs"] else [])


async def graph_run(engine, execute):
    if engine == "orchestrator":
        agents = {}
        for name in DAG:
            async def node(inputs, node_name=name):
                return await execute(node_name, inputs)
            agents[name] = node
        graph = Orchestrator(agents)
        return await graph.run([Task(name, name, deps) for name, deps in DAG.items()], schedule="ready")

    fields = {name: str for name in DAG}
    graph = StateGraph(TypedDict("AuditState", fields))
    for name in DAG:
        async def node(state, node_name=name):
            return {node_name: await execute(node_name, tuple(state[parent] for parent in DAG[node_name]))}
        graph.add_node(name, node)
    for name, deps in DAG.items():
        graph.add_edge(list(deps) if deps else START, name)
    graph.add_edge("release", END)
    return await graph.compile().ainvoke({}, config={"max_concurrency": 20})


async def audit(pool, client, slots, rows, reports, config, seed, stage, write, cache=None, runner=None, *,
                cache_source=None, capture=None, advisory=True):
    engine, mode = config.split("/")
    run_id = f"{seed}/{config}/{stage}"
    started = perf_counter()
    before = pool.bytes
    call_count = 0
    hits = 0
    reads = 0
    prompt_tokens = 0
    output_tokens = 0
    cache_observations = []
    budget = ScenarioBudget(len(DAG) * 4)

    def event(kind, node, begin, **details):
        write({"run": run_id, "seed": seed, "configuration": config, "stage": stage,
               "node": node, "event": kind, "start_ms": (begin - started) * 1000,
               "end_ms": (perf_counter() - started) * 1000, **details})

    async def recommend(name, model, content, expected):
        nonlocal call_count, prompt_tokens, output_tokens
        queued = perf_counter()
        async with slots.slot():
            admitted = perf_counter()
            response = await client.post("/v1/chat/completions", json={
                "model": model, "stream": False, "temperature": 0, "max_tokens": 24,
                "seed": seed if seed >= 0 else 2026,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": POLICY + content}],
            })
            data = response.raise_for_status().json()
        usage = data["usage"]
        prompt_tokens += usage["prompt_tokens"]
        output_tokens += usage["completion_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if type(cached) is int:
            cache_observations.append(cached)
        call_count += 1
        try:
            recommendation = json.loads(data["choices"][0]["message"]["content"]).get("gate")
        except (ValueError, AttributeError, KeyError, TypeError):
            recommendation = None
        event("model", name, admitted, model=model, wait_ms=(admitted - queued) * 1000,
              prompt_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
              kv_cached_tokens=cached, recommendation=recommendation, oracle=expected)
        return recommendation

    async with pool.acquire() as peer:
        payload = ArtifactPayload(tuple((name, json.dumps(row, sort_keys=True)) for name, row in rows.items())
                                  + tuple(reports.items()))
        begin = perf_counter()
        ref = await peer.put(payload, artifact_id=run_id, run_id=run_id, node_id="evidence")
        event("rust_publish", "evidence", begin, revision=ref.revision)

    async def execute(name, parents):
        nonlocal hits, reads
        begin = perf_counter()
        computed = False

        async def compute():
            nonlocal computed, reads
            computed = True
            if name in rows:
                read_start = perf_counter()
                async with pool.acquire() as peer:
                    evidence = await peer.read(ref, () if mode == "full" else (name,))
                reads += 1
                event("rust_read", name, read_start, mode=mode, revision=ref.revision, fields=len(evidence.fields))
                row = json.loads(dict(evidence.fields)[name])
                reasons = violations(row)
                content = f"Measured runs: {row['runs']}. Exact checks passed: {row['exact']}."
            else:
                children = [json.loads(value) for value in parents]
                reasons = sorted({reason for child in children for reason in child["reasons"]})
                content = "Child gates: " + ", ".join(child["gate"] for child in children)
            expected = "BLOCK" if reasons else "PASS"
            attempted = []

            def model(model_name, cost):
                async def invoke(values):
                    attempted.append(model_name)
                    recommendation = await recommend(name, model_name, values[0], expected)
                    return Answer(recommendation if recommendation in {"PASS", "BLOCK"} else "UNKNOWN", 1)
                return Model(invoke, cost)

            accepted = None
            if advisory:
                cascade = Cascade(model(SMALL, 1), model(LARGE, 3), threshold=1, budget_units=4,
                                  scenario_budget=budget, verify=lambda inputs, answer: answer.text == expected)
                try:
                    await cascade((content,))
                    accepted = True
                except VerificationFailed:
                    accepted = False
            event("validated", name, begin, confidence_source="release_policy", escalation=len(attempted) == 2,
                  model_agreed=accepted, gate=expected, reasons=reasons)
            return json.dumps({"gate": expected, "reasons": reasons})

        source = (json.dumps(rows[name], sort_keys=True),) if name in rows else tuple(parents)
        if cache_source is not None:
            source = cache_source(rows.get(name), parents)
        value = await cache.get((name, source), compute) if cache else await compute()
        if not computed:
            hits += 1
            event("task_cache_hit", name, begin)
        assert isinstance(value, str)
        if capture is not None:
            capture(name, value)
        return value

    try:
        result = await runner(execute) if runner else await graph_run(engine, execute)
        elapsed = (perf_counter() - started) * 1000
        sent = pool.bytes - before
    finally:
        async with pool.acquire() as peer:
            release_start = perf_counter()
            await peer.release(ref)
            event("rust_release", "evidence", release_start)
    reasons_by_node = {}
    for name, parents in DAG.items():
        reasons_by_node[name] = (
            violations(rows[name]) if name in rows else
            sorted({reason for parent in parents for reason in reasons_by_node[parent]})
        )
    verdict = json.loads(result["release"])
    exact = set(result) == set(DAG) and all(
        json.loads(result[name]) == {"gate": "BLOCK" if reasons else "PASS", "reasons": reasons}
        for name, reasons in reasons_by_node.items()
    )
    summary = {"configuration": config, "seed": seed, "stage": stage, "ms": elapsed, "exact": exact,
               "verdict": verdict, "nodes": len(result), "model_calls": call_count, "cache_hits": hits,
               "rust_reads": reads, "protobuf_bytes": sent, "prompt_tokens": prompt_tokens,
               "output_tokens": output_tokens, "model_cost_units": len(DAG) * 4 - budget.remaining_units,
               "kv_observed_calls": len(cache_observations),
               "kv_cached_tokens": sum(cache_observations) if cache_observations else None}
    event("verdict", "release", started, result=summary)
    return summary


def summarize(samples, metadata):
    output = []
    for config, rows in samples.items():
        times = [row["ms"] for row in rows]
        p = quantiles(times, n=100, method="inclusive") if len(times) > 1 else times * 99
        counters = ("model_calls", "model_cost_units", "cache_hits", "rust_reads", "protobuf_bytes", "prompt_tokens",
                    "output_tokens", "kv_observed_calls")
        output.append({"configuration": config, "runs": len(rows), "seeds": [row["seed"] for row in rows],
                       "p50": p[49], "p95": p[94], "p99": p[98], "ci95": interval(times),
                       "latency_unit": "ms", "ci_method": "percentile bootstrap of mean, 2000, seed 2026",
                       "mean_ms": mean(times), "exact_matches": sum(row["exact"] for row in rows),
                       "passed": sum(row["verdict"]["gate"] == "PASS" for row in rows),
                       "agents": 25, **{key: sum(row[key] for row in rows) for key in counters},
                       "kv_cached_tokens": sum(row["kv_cached_tokens"] or 0 for row in rows)
                       if any(row["kv_observed_calls"] for row in rows) else None, **metadata})
    return output


async def run(args):
    rows, reports = input_cases()
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = range(args.runs)
    samples = {config: [] for config in args.config}
    histories = []
    async with AsyncExitStack() as stack:
        pool = PeerPool([await stack.enter_async_context(metered_peer(args.target)) for _ in range(4)])
        client = await stack.enter_async_context(httpx.AsyncClient(base_url=args.ollama, timeout=120, trust_env=False))
        server = (await client.get("/api/version")).raise_for_status().json()
        models = (await client.get("/api/tags")).raise_for_status().json()
        metadata = {"host": platform.platform(), "python": platform.python_version(),
                    "ollama": server["version"], "langgraph": version("langgraph"), "model_slots": 4,
                    "model_digests": {m["name"]: m["digest"] for m in models["models"]
                                      if m["name"] in {SMALL, LARGE}}}
        if len(metadata["model_digests"]) != 2:
            raise RuntimeError("Both audit models must be available locally")
        runners = {}
        if "n8n/projection" in args.config:
            from audit25_n8n import n8n_runner

            webhook_client = await stack.enter_async_context(httpx.AsyncClient(timeout=120, trust_env=False))
            runners["n8n"] = await stack.enter_async_context(
                n8n_runner(DAG, webhook_client, args.n8n_webhook, args.bridge_host, args.bridge_port),
            )
            metadata["n8n"] = args.n8n_version
        if "temporal/projection" in args.config:
            from audit25_temporal import temporal_runner

            runners["temporal"] = await stack.enter_async_context(
                temporal_runner(DAG, histories, binary=args.temporal_binary),
            )
            metadata.update(temporal_sdk=version("temporalio"), temporal_cli="1.4.1")
        trace = stack.enter_context((args.output / "events.jsonl").open("x", encoding="utf-8", buffering=1))
        slots = ModelAdmission(4)
        for seed in (-1, *seeds):
            original, revised = packet(rows, seed)
            order = list(args.config)
            Random(seed).shuffle(order)
            for config in order:
                cache = TaskCache(128) if config.endswith("revision-cache") else None
                if cache:
                    await audit(pool, client, slots, original, reports, config, seed, "prime", trace_write(trace), cache)
                result = await audit(pool, client, slots, revised, reports, config, seed, "measure",
                                     trace_write(trace), cache, runner=runners.get(config.split("/")[0]))
                if not result["exact"]:
                    raise RuntimeError(f"Audit result differs from the reference: {config}, seed {seed}")
                if seed >= 0:
                    samples[config].append(result)
                print(f"{seed:02} {config} {result['ms']:.1f} ms {result['verdict']['gate']} "
                      f"{result['model_calls']} calls {result['cache_hits']} hits exact={result['exact']}", flush=True)
    result = summarize(samples, metadata)
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if histories:
        (args.output / "temporal-history.json").write_text(histories[0] + "\n", encoding="utf-8")


def trace_write(trace):
    return lambda event: trace.write(json.dumps(event, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="127.0.0.1:50061")
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", choices=(*CONFIGS, *EXTERNAL), nargs="+", default=CONFIGS)
    parser.add_argument("--n8n-webhook", default="http://127.0.0.1:15678/webhook/release-audit-25")
    parser.add_argument("--n8n-version", default="1.123.0")
    parser.add_argument("--bridge-host", default="127.0.0.1")
    parser.add_argument("--bridge-port", type=int, default=18766)
    parser.add_argument("--temporal-binary")
    asyncio.run(run(parser.parse_args()))
