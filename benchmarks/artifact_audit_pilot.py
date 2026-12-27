"""Compare full and projected artifact reads in the verified, 15-model audit."""

import argparse
import asyncio
import json
from contextlib import AsyncExitStack, nullcontext
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns

import httpx
from artifact_peer_load import PeerPool
from rust_artifact_peer_pilot import SEEDS, interval, metered_peer
from temporal_llm_audit import (
    BASE_URL,
    LARGE,
    NODES,
    SMALL,
    WORKERS,
    expected_labels,
    packet,
)

from orchestrator.domain import ArtifactPayload, Task
from orchestrator.orchestration import Orchestrator
from orchestrator.transport.artifact_peer import ADAPTER

MODES = ("full", "projection")
STREAMS = 8
ROOT = Path(__file__).parent
SOURCES = ("evidence-revision-ollama-results.json", "evidence-revision-ollama-distractors-cascade-results.json")
FORMAT = {"type": "object", "properties": {"gate": {"type": "string", "enum": ["PASS", "FAIL"]}},
          "required": ["gate"], "additionalProperties": False}


async def ollama_gate(client, model, prompt, seed):
    response = await client.post("/api/chat", json={
        "model": model, "stream": False, "messages": [{"role": "user", "content": prompt}],
        "format": FORMAT, "options": {"temperature": 0, "num_predict": 28, "seed": seed},
    })
    data = response.raise_for_status().json()
    try:
        label = json.loads(data["message"]["content"])["gate"]
    except (ValueError, KeyError, TypeError):
        label = "UNKNOWN"
    return label, data["prompt_eval_count"], data["eval_count"]


async def audit(pool, client, seed, mode, records, reports, *, model_slots=None, measure_bytes=True):
    reference = None
    calls = {}
    run_id = f"audit-{seed:03}-{mode[0]}"
    payload = ArtifactPayload(tuple((name, json.dumps(row)) for name, row in records.items()) + reports)
    labels = expected_labels(records)

    async def publish(inputs):
        nonlocal reference
        async with pool.acquire() as peer:
            reference = await peer.put(payload, artifact_id=run_id, run_id=run_id, node_id="publish")
        return reference

    async def fetch(ref, fields):
        async with pool.acquire() as peer:
            return await peer.read(ref, fields if mode == "projection" else ())

    def bind(name):
        async def check(inputs):
            if name in WORKERS:
                row = json.loads(json.loads(inputs[0])[name])
                if row != records[name]:
                    raise RuntimeError(f"Wrong evidence for {name}")
                failed = [] if row["passed"] == row["runs"] else [name]
                prompt = (
                    f"Benchmark {row['configuration']}: {row['passed']} correct out of {row['runs']} runs. "
                    "Quality gate requires every run to be correct. "
                    "Return PASS if the two counts are equal. Otherwise return FAIL."
                )
                model = SMALL
            else:
                children = [json.loads(value) for value in inputs]
                failed = [item for child in children for item in child["failed"]]
                gates = ", ".join(child["gate"] for child in children)
                prompt = (
                    f"Review these subordinate quality-gate findings: {gates}. "
                    "Return PASS only if every finding is PASS. Any FAIL or UNKNOWN requires FAIL."
                )
                model = LARGE
            queued = perf_counter_ns()
            async with model_slots.slot() if model_slots is not None else nullcontext():
                admitted = perf_counter_ns()
                recommendation, input_tokens, output_tokens = await ollama_gate(client, model, prompt, seed)
                finished = perf_counter_ns()
            calls[name] = (recommendation, input_tokens, output_tokens,
                           (admitted - queued) / 1e6, (finished - admitted) / 1e6)
            return json.dumps({"gate": "FAIL" if failed else "PASS", "failed": failed})

        return check

    tasks = [Task("publish", "publish")]
    tasks.extend(Task(name, name, ("publish",), artifact_fields=(("publish", (name,)),)) for name in WORKERS)
    tasks.extend(Task(name, name, dependencies) for name, dependencies in NODES.items() if dependencies)
    engine = Orchestrator({"publish": publish, **{name: bind(name) for name in NODES}},
                          artifact_readers={ADAPTER: fetch})
    before = pool.bytes
    start = perf_counter_ns()
    try:
        result = await engine.run(tasks, schedule="ready")
        duration = (perf_counter_ns() - start) / 1e6
        bytes_to_verdict = pool.bytes - before
    finally:
        if reference is not None:
            async with pool.acquire() as peer:
                await peer.release(reference)

    if set(calls) != set(NODES):
        raise RuntimeError("Audit did not complete every model call")
    lead = json.loads(result["lead"])
    expected_failures = sorted(name for name in WORKERS if labels[name] == "FAIL")
    exact = (sorted(lead["failed"]) == expected_failures
             and all(json.loads(result[name])["gate"] == labels[name] for name in NODES))
    result = {"ms": duration, "exact": exact, "calls": len(calls),
            "prompt_tokens": sum(row[1] for row in calls.values()),
            "output_tokens": sum(row[2] for row in calls.values()), "lead_recommendation": calls["lead"][0],
            "correct_recommendations": sum(row[0] == labels[name] for name, row in calls.items()),
            "model_wait_ms": [row[3] for row in calls.values()],
            "model_http_ms": [row[4] for row in calls.values()]}
    if measure_bytes:
        result.update(bytes=bytes_to_verdict, exit_bytes=pool.bytes - before)
    return result


def summarize(samples, metadata):
    output = []
    for mode, rows in samples.items():
        durations = [row["ms"] for row in rows]
        percentiles = quantiles(durations, n=100, method="inclusive")
        result = {
            "configuration": mode, "runs": len(rows), "seeds": SEEDS,
            "p50": percentiles[49], "p95": percentiles[94], "p99": percentiles[98],
            "ci95": interval(durations), "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms", "exact_matches": sum(row["exact"] for row in rows),
            "model_calls": sum(row["calls"] for row in rows),
            "protobuf_bytes_to_verdict": sum(row["bytes"] for row in rows),
            "protobuf_bytes_with_release": sum(row["exit_bytes"] for row in rows),
            "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "output_tokens": sum(row["output_tokens"] for row in rows),
            "lead_recommendations_correct": sum(row["lead_recommendation"] == ("FAIL" if seed % 2 else "PASS")
                                               for seed, row in zip(SEEDS, rows, strict=True)),
            "correct_recommendations": sum(row["correct_recommendations"] for row in rows), **metadata,
        }
        if mode == "projection":
            deltas = [base["ms"] - row["ms"] for base, row in zip(samples["full"], rows, strict=True)]
            result.update(paired_savings_mean_ms=mean(deltas), paired_savings_ci95_ms=interval(deltas))
        output.append(result)
    return output


async def run(target):
    samples = {mode: [] for mode in MODES}
    reports = tuple((name, (ROOT / name).read_text(encoding="utf-8")) for name in SOURCES)
    async with AsyncExitStack() as stack:
        pool = PeerPool([await stack.enter_async_context(metered_peer(target)) for _ in range(STREAMS)])
        client = await stack.enter_async_context(httpx.AsyncClient(base_url=BASE_URL, timeout=60, trust_env=False))
        version = (await client.get("/api/version")).raise_for_status().json()["version"]
        models = (await client.get("/api/tags")).raise_for_status().json()["models"]
        metadata = {"ollama": version, "models": {model["name"]: model["digest"] for model in models
                                                 if model["name"] in {SMALL, LARGE}}, "artifact_streams": STREAMS}
        for seed in (-1, *SEEDS):
            records = packet(seed)
            order = list(MODES)
            Random(seed).shuffle(order)
            for mode in order:
                row = await audit(pool, client, seed, mode, records, reports)
                if seed >= 0:
                    samples[mode].append(row)
            if seed >= 0 and (seed + 1) % 5 == 0:
                print(f"Completed {seed + 1}/{len(SEEDS)} pairs", flush=True)
    return summarize(samples, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="127.0.0.1:50061")
    args = parser.parse_args()
    path = ROOT / "artifact-audit-results.json"
    path.write_text(json.dumps(asyncio.run(run(args.target)), indent=2) + "\n", encoding="utf-8")
