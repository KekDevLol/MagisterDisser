"""Measure live ArtifactPeer audits sharing one inference admission queue."""

import argparse
import asyncio
import json
import platform
from contextlib import AsyncExitStack
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns

import httpx
from artifact_audit_pilot import MODES, ROOT, SOURCES, STREAMS, audit
from artifact_peer_load import PeerPool
from rust_artifact_peer_pilot import SEEDS, interval, metered_peer
from temporal_llm_audit import BASE_URL, LARGE, SMALL, packet

from orchestrator.orchestration.admission import ModelAdmission

CONCURRENCY = (2, 4)
MODEL_SLOTS = 4


async def wave(pool, client, reports, slots, *, seed, concurrency, mode):
    workload = [(seed * max(CONCURRENCY) + index, packet(seed * max(CONCURRENCY) + index))
                for index in range(concurrency)]
    before = pool.bytes
    started = perf_counter_ns()
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(audit(pool, client, audit_seed, mode, records, reports,
                                         model_slots=slots, measure_bytes=False))
                 for audit_seed, records in workload]
    return {"ms": (perf_counter_ns() - started) / 1e6, "bytes": pool.bytes - before,
            "audits": [task.result() for task in tasks]}


def summarize(concurrency, samples, metadata):
    output = []
    for mode, waves in samples.items():
        times = [wave["ms"] for wave in waves]
        latency = quantiles(times, n=100, method="inclusive")
        audits = [row for wave in waves for row in wave["audits"]]
        audit_times = quantiles([row["ms"] for row in audits], n=100, method="inclusive")
        waits = quantiles([wait for row in audits for wait in row["model_wait_ms"]], n=100, method="inclusive")
        http = quantiles([elapsed for row in audits for elapsed in row["model_http_ms"]], n=100, method="inclusive")
        result = {
            "configuration": f"{concurrency}audits/{mode}", "runs": len(waves), "seeds": SEEDS,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": interval(times), "ci_method": "mean wave latency, percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms", "audit_p50_ms": audit_times[49], "audit_p95_ms": audit_times[94],
            "audit_p99_ms": audit_times[98], "audits_per_second": 1000 * concurrency / mean(times),
            "model_wait_p50_ms": waits[49], "model_wait_p95_ms": waits[94], "model_http_p95_ms": http[94],
            "protobuf_bytes_with_release": sum(wave["bytes"] for wave in waves),
            "audits": len(audits), "exact_audits": sum(row["exact"] for row in audits),
            "model_calls": sum(row["calls"] for row in audits), "prompt_tokens": sum(row["prompt_tokens"] for row in audits),
            "output_tokens": sum(row["output_tokens"] for row in audits), "model_slots": MODEL_SLOTS,
            "artifact_streams": STREAMS, **metadata,
        }
        if mode == "projection":
            deltas = [base["ms"] - row["ms"] for base, row in zip(samples["full"], waves, strict=True)]
            result.update(paired_wave_savings_mean_ms=mean(deltas), paired_wave_savings_ci95_ms=interval(deltas))
        output.append(result)
    return output


async def run(target):
    reports = tuple((name, (ROOT / name).read_text(encoding="utf-8")) for name in SOURCES)
    output = []
    async with AsyncExitStack() as stack:
        pool = PeerPool([await stack.enter_async_context(metered_peer(target)) for _ in range(STREAMS)])
        client = await stack.enter_async_context(httpx.AsyncClient(base_url=BASE_URL, timeout=60, trust_env=False))
        version = (await client.get("/api/version")).raise_for_status().json()["version"]
        models = (await client.get("/api/tags")).raise_for_status().json()["models"]
        metadata = {"ollama": version, "models": {model["name"]: model["digest"] for model in models
                                                 if model["name"] in {SMALL, LARGE}}, "host": platform.platform(),
                    "python": platform.python_version()}
        slots = ModelAdmission(MODEL_SLOTS)
        for concurrency in CONCURRENCY:
            samples = {mode: [] for mode in MODES}
            for seed in (-2, -1, *SEEDS):
                order = list(MODES)
                Random(seed).shuffle(order)
                for mode in order:
                    row = await wave(pool, client, reports, slots, seed=seed, concurrency=concurrency, mode=mode)
                    if seed >= 0:
                        samples[mode].append(row)
                if seed >= 0 and (seed + 1) % 5 == 0:
                    print(f"{concurrency} concurrent audits: {seed + 1}/{len(SEEDS)} pairs", flush=True)
            output.extend(summarize(concurrency, samples, metadata))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="127.0.0.1:50061")
    args = parser.parse_args()
    path: Path = ROOT / "artifact-audit-load-results.json"
    path.write_text(json.dumps(asyncio.run(run(args.target)), indent=2) + "\n", encoding="utf-8")
