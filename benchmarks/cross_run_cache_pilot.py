"""Measure reuse across concurrent and sequential graph runs."""

import argparse
import asyncio
import json
import platform
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from random import Random
from statistics import mean, quantiles
from threading import Lock, Thread
from time import perf_counter_ns, sleep

import httpx
from platform_pilot import SEEDS

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator

COHORT = 16
CAPACITY = 4
DELAYS = (2, 40)


class LookupServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int]) -> None:
        super().__init__(address, LookupHandler)
        self.calls = 0
        self.call_lock = Lock()


class LookupHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: LookupServer

    def do_POST(self) -> None:
        item = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with self.server.call_lock:
            self.server.calls += 1
        sleep(item["delay_ms"] / 1000)
        body = json.dumps({"value": item["key"].upper()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


async def measure(
    seed: int, delay_ms: int, shared: bool, cached: bool,
    server: LookupServer | None, client: httpx.AsyncClient | None,
) -> tuple[float, int, int, int]:
    slots = asyncio.Semaphore(CAPACITY)
    calls = 0

    async def lookup(inputs: tuple[str, ...]) -> str:
        nonlocal calls
        async with slots:
            if client is not None:
                response = await client.post("/", json={"key": inputs[0], "delay_ms": delay_ms})
                response.raise_for_status()
                return response.json()["value"]
            calls += 1
            await asyncio.sleep(delay_ms / 1000)
            return inputs[0].upper()

    async def assemble(inputs: tuple[str, ...]) -> str:
        return "|".join(inputs)

    engine = Orchestrator({"lookup": lookup, "assemble": assemble})
    keys = [f"record-{seed}-{0 if shared else index}" for index in range(COHORT)]

    async def request(index: int) -> str:
        result = await engine.run([
            Task("lookup", "lookup", input=keys[index], cache=cached),
            Task("answer", "assemble", ("lookup",), input=str(index)),
        ])
        return result["answer"]

    before = server.calls if server is not None else 0
    started = perf_counter_ns()
    outputs = await asyncio.gather(*(request(index) for index in range(COHORT)))
    elapsed = (perf_counter_ns() - started) / 1_000_000
    expected = [f"{key.upper()}|{index}" for index, key in enumerate(keys)]
    if outputs != expected:
        raise ValueError("Unexpected cohort results")
    cohort_calls = server.calls - before if server is not None else calls
    hits = engine.cache_metrics.hits
    if await request(0) != expected[0]:
        raise ValueError("Unexpected replay result")
    total_calls = server.calls - before if server is not None else calls
    replay_calls = total_calls - cohort_calls
    if cohort_calls != (1 if shared and cached else COHORT) or replay_calls != int(not cached):
        raise ValueError("Unexpected backend call count")
    return elapsed, cohort_calls, hits, replay_calls


async def run(
    server: LookupServer | None = None, client: httpx.AsyncClient | None = None,
) -> list[dict]:
    delays = (40,) if server is not None else DELAYS
    modes = [(delay, shared, cached) for delay in delays
             for shared in (False, True) for cached in (False, True)]
    samples = {mode: [] for mode in modes}
    for seed in (-1, *SEEDS):
        order = modes.copy()
        Random(seed).shuffle(order)
        for mode in order:
            row = await measure(seed, *mode, server, client)
            if seed >= 0:
                samples[mode].append(row)

    results = []
    for (delay, shared, cached), rows in samples.items():
        times, calls, hits, replay_calls = zip(*rows, strict=True)
        latency = quantiles(times, n=100, method="inclusive")
        random = Random(2026)
        bootstrap = [mean(random.choices(times, k=len(rows))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        workload = "shared" if shared else "unique"
        policy = "cached" if cached else "uncached"
        results.append({
            "configuration": f"{delay}ms_{workload}_{policy}", "runs": len(rows), "seeds": SEEDS,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms per cohort", "graphs_per_cohort": COHORT,
            "backend_capacity": CAPACITY, "backend_delay_ms": delay, "backend_calls": sum(calls),
            "cohort_cache_hits": sum(hits), "replay_backend_calls": sum(replay_calls),
            "exact_matches": len(rows) * COHORT, "host": platform.platform(),
            "python": platform.python_version(),
            "backend": "loopback_http" if server is not None else "asyncio_sleep",
        })
    return results


async def run_http(server: LookupServer) -> list[dict]:
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False,
        limits=httpx.Limits(max_connections=CAPACITY),
    ) as client:
        return await run(server, client)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--http", action="store_true")
    if parser.parse_args().http:
        with LookupServer(("127.0.0.1", 0)) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                results = asyncio.run(run_http(server))
            finally:
                server.shutdown()
                thread.join()
    else:
        results = asyncio.run(run())
    print(json.dumps(results, indent=2))
