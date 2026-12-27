"""Compare recovery of a local audit DAG after abrupt worker exit."""
import argparse
import asyncio
import csv
import json
import os
import sys
from collections import Counter
from datetime import timedelta
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from uuid import uuid4

from temporalio import activity, workflow
from temporalio.client import Client
from temporalio.common import RetryPolicy
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

with workflow.unsafe.imports_passed_through():
    from temporal_llm_audit import (
        BASE_URL,
        LARGE,
        NODES,
        SMALL,
        expected_labels,
        model_step,
        packet,
    )

EXIT_CODE = 42
SERVER_VERSION = "v1.4.1"


def step(root: Path, crash: bool, name: str, values: tuple[str, ...]) -> str:
    log = root / "attempts.jsonl"
    with log.open("a", encoding="utf-8") as output:
        output.write(json.dumps(name) + "\n")
    if name == "status":
        return "APPROVED"
    if name == "findings":
        return "1"
    verdict = "ALLOW" if values == ("APPROVED", "0") else "BLOCK"
    marker = root / "crashed"
    if crash and not marker.exists():
        marker.touch()
        os._exit(EXIT_CODE)
    return verdict


@activity.defn
async def audit_step(root: str, crash: bool, name: str, values: list[str]) -> str:
    return step(Path(root), crash, name, tuple(values))


@activity.defn
async def llm_step(root: str, crash: bool, name: str, values: list[str]) -> str:
    directory = Path(root)
    label = await model_step(directory, name, values)
    marker = directory / "crashed"
    if crash and name == "lead" and not marker.exists():
        marker.touch()
        os._exit(EXIT_CODE)
    return label


@workflow.defn
class Audit:
    @workflow.run
    async def run(self, root: str, crash: bool, live: bool) -> str:
        def schedule(name, values):
            return workflow.start_activity(
                llm_step if live else audit_step, args=[root, crash, name, values],
                start_to_close_timeout=timedelta(seconds=3 if name == "lead" else 8 if live else 2),
                retry_policy=RetryPolicy(initial_interval=timedelta(milliseconds=100), maximum_attempts=2),
            )

        if live:
            async def execute(name):
                values = await asyncio.gather(*(tasks[dep] for dep in NODES[name]))
                return await schedule(name, list(values))

            tasks = {name: asyncio.create_task(execute(name)) for name in NODES}
            return await tasks["lead"]

        status, findings = await asyncio.gather(schedule("status", []), schedule("findings", []))
        return await schedule("audit", [status, findings])


async def run_worker(mode, root, crash, address, queue):
    live = (root / "evidence.json").exists()
    if mode == "temporal":
        client = await Client.connect(address)
        await Worker(
            client, task_queue=queue, workflows=[Audit], activities=[audit_step, llm_step], max_cached_workflows=0,
            max_concurrent_activities=4 if live else None,
        ).run()
        return

    from orchestrator.domain import Task
    from orchestrator.orchestration import Orchestrator
    from orchestrator.orchestration.checkpoint import open_checkpoint

    tasks = [
        Task("status", "read", input="status"),
        Task("findings", "read", input="findings"),
        Task("audit", "audit", ("status", "findings")),
    ]

    async def read(inputs):
        return step(root, crash, inputs[0], ())

    async def audit(inputs):
        return step(root, crash, "audit", inputs)

    async def run_model(inputs):
        return await llm_step(str(root), crash, inputs[-1], list(inputs[:-1]))

    if live:
        tasks = [Task(name, "llm", dependencies, name) for name, dependencies in NODES.items()]
    engine = Orchestrator({"read": read, "audit": audit, "llm": run_model})
    with open_checkpoint(root / "audit.sqlite", tasks, namespace="temporal-pilot-v1") as checkpoint:
        results = await engine.run(tasks, schedule="ready", checkpoint=checkpoint, max_parallel=4 if live else 2)
    (root / "result").write_text(results["lead" if live else "audit"], encoding="utf-8")


async def run_case(client, address, mode, crash, root, records=None, seed=0, verified=False):
    live = records is not None
    if live:
        (root / "evidence.json").write_text(json.dumps({"records": records, "seed": seed, "verified": verified}), encoding="utf-8")
    queue = uuid4().hex

    async def spawn():
        return await asyncio.create_subprocess_exec(
            sys.executable, __file__, "--worker", mode, str(root), str(int(crash)), address, queue,
        )

    async def stop(process):
        if process.returncode is None:
            process.terminate()
        await process.wait()

    started = perf_counter_ns()
    process = await spawn()
    result_task = None
    recovery_started = None
    try:
        if mode == "temporal":
            handle = await client.start_workflow(Audit.run, args=[str(root), crash, live], id=queue, task_queue=queue)
            result_task = asyncio.create_task(handle.result())
            if crash:
                code = await asyncio.wait_for(process.wait(), 90 if live else 20)
                if code != EXIT_CODE:
                    raise RuntimeError(f"Temporal worker exited with {code}")
                recovery_started = perf_counter_ns()
                process = await spawn()
            result = await asyncio.wait_for(result_task, 90 if live else 20)
        else:
            code = await asyncio.wait_for(process.wait(), 90 if live else 20)
            if crash:
                if code != EXIT_CODE:
                    raise RuntimeError(f"SQLite worker exited with {code}")
                recovery_started = perf_counter_ns()
                process = await spawn()
                code = await asyncio.wait_for(process.wait(), 90 if live else 20)
            if code != 0:
                raise RuntimeError(f"SQLite worker exited with {code}")
            result = (root / "result").read_text(encoding="utf-8")
        ended = perf_counter_ns()
    finally:
        if result_task is not None and not result_task.done():
            result_task.cancel()
        await stop(process)

    metrics = {"model_calls": 0, "prompt_tokens": 0, "output_tokens": 0}
    if live:
        events = [
            json.loads(line) for line in (root / "llm.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        counts = Counter(event["node"] for event in events)
        oracle = expected_labels(records)
        # The last attempt is the one returned to the engine.
        observed = {event["node"]: event["label"] for event in events}
        decision = json.loads(result) if verified else {"gate": result, "failed": []}
        result = decision["gate"]
        expected_failures = [node for node in records if oracle[node] == "FAIL"]
        reasons_exact = verified and sorted(decision["failed"]) == sorted(expected_failures)
        valid = result == oracle["lead"]
        metrics.update(
            model_calls=len(events),
            prompt_tokens=sum(event["prompt_tokens"] for event in events),
            output_tokens=sum(event["output_tokens"] for event in events),
            nodes_correct=sum(observed.get(name) == label for name, label in oracle.items()),
            expected=oracle["lead"], observed=result, reasons_exact=reasons_exact,
            failed_checks="|".join(decision["failed"]),
            failed_sources=json.dumps([records[node] for node in decision["failed"]]),
            false_accept=oracle["lead"] == "FAIL" and result == "PASS",
            model_disagreements=sum(event["label"] != event["recommendation"] for event in events),
            model_lead=next(event["recommendation"] for event in reversed(events) if event["node"] == "lead"),
            events=events,
        )
        required = dict.fromkeys(NODES, 1) | {"lead": 1 + crash}
    else:
        counts = Counter(map(json.loads, (root / "attempts.jsonl").read_text(encoding="utf-8").splitlines()))
        valid = result == "BLOCK"
        required = {"status": 1, "findings": 1, "audit": 1 + crash}
    if counts != required or (not live and not valid):
        raise AssertionError((mode, crash, result, counts))
    return (ended - started) / 1e6, valid, {
        **metrics, "attempts": dict(counts),
        "recovery_ms": (ended - recovery_started) / 1e6 if recovery_started else None,
    }


async def benchmark(smoke, live, verified=False):
    from platform_pilot import SEEDS
    from research_pilot import summarize

    model_info = {}
    if live:
        import httpx

        async with httpx.AsyncClient(base_url=BASE_URL, trust_env=False) as client:
            version = (await client.get("/api/version")).raise_for_status().json()["version"]
            tags = (await client.get("/api/tags")).raise_for_status().json()["models"]
            digests = {model: next(tag["digest"] for tag in tags if tag["name"] == model) for model in (SMALL, LARGE)}
        model_info = {"ollama_version": version, "model_digests": digests}

    configs = [(mode, crash) for mode in ("sqlite", "temporal") for crash in (False, True)]
    samples = {f"{mode}/{'crash' if crash else 'normal'}": [] for mode, crash in configs}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        async with await WorkflowEnvironment.start_local(dev_server_download_version=SERVER_VERSION) as env:
            address = env.client.service_client.config.target_host
            for seed in (-1,) if smoke else (-1, *SEEDS):
                Random(seed).shuffle(configs)
                for mode, crash in configs:
                    name = f"{mode}/{'crash' if crash else 'normal'}"
                    work = root / str(seed) / name
                    work.mkdir(parents=True)
                    model_seed = 1 if smoke and verified else max(seed, 0)
                    records = packet(model_seed) if live else None
                    sample = await run_case(env.client, address, mode, crash, work, records, model_seed, verified)
                    if verified and (not sample[1] or not sample[2]["reasons_exact"]):
                        raise AssertionError((seed, mode, crash, sample[2]))
                    if smoke:
                        print(name, sample[:2], sample[2]["attempts"], flush=True)
                    elif seed >= 0:
                        samples[name].append(sample)
                if live and seed >= 0 and (seed + 1) % 5 == 0:
                    print(f"{seed + 1}/{len(SEEDS)} paired seeds completed", flush=True)
    if smoke:
        return
    results = summarize(samples)
    recovery_samples = {
        name: [(row[2]["recovery_ms"], row[1], row[2]) for row in rows]
        for name, rows in samples.items() if name.endswith("/crash")
    }
    recovery = {row["configuration"]: row for row in summarize(recovery_samples)}
    for row in results:
        name = row["configuration"]
        row.update(model=[SMALL, LARGE] if live else None, temporal_cli=SERVER_VERSION, temporal_sdk="1.18.2", temporal_server="1.28.0",
                   temporal_activity_timeout_seconds=8 if live else 2, temporal_max_cached_workflows=0,
                   attempts=dict(sum((Counter(value["attempts"]) for _, _, value in samples[name]), Counter())))
        if name in recovery:
            row["recovery_ms"] = {key: recovery[name][key] for key in ("p50", "p95", "p99", "ci95", "ci_method")}
        if live:
            row.update(model_info, temporal_lead_timeout_seconds=3, nodes_correct=sum(values["nodes_correct"] for _, _, values in samples[name]),
                       expected_nodes=len(NODES) * len(samples[name]))
            for key in ("reasons_exact", "false_accept", "model_disagreements"):
                row[key] = sum(values[key] for _, _, values in samples[name])
    prefix = "temporal-llm-recovery" if live else "temporal-recovery"
    if verified:
        prefix += "-verified"
    output = Path(__file__).with_name(f"{prefix}-results.json")
    if live:
        export_samples(samples, SEEDS, output)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def export_samples(samples, seeds, output):
    runs = []
    calls = []
    for name, rows in samples.items():
        for seed, (elapsed, valid, values) in zip(seeds, rows, strict=True):
            run = {"configuration": name, "seed": seed}
            runs.append({
                **run, "elapsed_ms": elapsed, "recovery_ms": values["recovery_ms"], "exact": valid,
                **{key: values[key] for key in (
                    "expected", "observed", "nodes_correct", "model_calls", "prompt_tokens", "output_tokens",
                    "false_accept", "reasons_exact", "failed_checks", "failed_sources", "model_disagreements", "model_lead",
                )},
            })
            events = values["events"]
            origin = min(event["started_ns"] for event in events)
            attempts = Counter()
            for event in events:
                node = event["node"]
                attempts[node] += 1
                calls.append({
                    **run, "node": node, "attempt": attempts[node], "model": event["model"], "label": event["label"],
                    "recommendation": event["recommendation"],
                    "start_ms": (event["started_ns"] - origin) / 1e6,
                    "end_ms": (event["finished_ns"] - origin) / 1e6,
                    "prompt_tokens": event["prompt_tokens"], "output_tokens": event["output_tokens"],
                })
    for suffix, rows in (("runs", runs), ("calls", calls)):
        path = output.with_name(output.name.replace("-results.json", f"-{suffix}.csv"))
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--verified", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", nargs=5)
    args = parser.parse_args()
    if args.verified and not args.llm:
        parser.error("--verified requires --llm")
    if args.worker:
        mode, root, crash, address, queue = args.worker
        asyncio.run(run_worker(mode, Path(root), bool(int(crash)), address, queue))
    else:
        asyncio.run(benchmark(args.smoke, args.llm, args.verified))
