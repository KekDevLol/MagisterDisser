"""Stress ArtifactPeer with concurrent DAGs and independent reader agents."""

import argparse
import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns

from rust_artifact_peer_pilot import MODES, SEEDS, Meter, interval, metered_peer

from orchestrator.domain import ArtifactPayload, ArtifactReference, Task
from orchestrator.orchestration import Orchestrator
from orchestrator.transport.artifact_peer import ADAPTER, ArtifactPeer

LOADS = (8, 32)
READERS = 8
FIELDS = ("verdict", "failed_sources")
EVIDENCE_BYTES = 65536


class PeerPool:
    def __init__(self, peers: list[tuple[ArtifactPeer, Meter]]) -> None:
        self._meters = [meter for _, meter in peers]
        self._available: asyncio.Queue[ArtifactPeer] = asyncio.Queue()
        for peer, _ in peers:
            self._available.put_nowait(peer)

    @asynccontextmanager
    async def acquire(self):
        peer = await self._available.get()
        try:
            yield peer
        finally:
            self._available.put_nowait(peer)

    @property
    def bytes(self) -> int:
        return sum(meter.total for meter in self._meters)


async def run_dag(pool: PeerPool, run_id: str, evidence: str, mode: str) -> float:
    expected = {"verdict": "BLOCK", "failed_sources": run_id}
    payload = ArtifactPayload((*expected.items(), ("evidence", evidence)))
    reference: ArtifactReference | None = None
    verified = []

    async def publish(inputs: tuple[str, ...]) -> ArtifactReference:
        nonlocal reference
        async with pool.acquire() as peer:
            reference = await peer.put(payload, artifact_id=run_id, run_id=run_id, node_id="publish")
        return reference

    async def fetch(ref: ArtifactReference, fields: tuple[str, ...]) -> ArtifactPayload:
        async with pool.acquire() as peer:
            return await peer.read(ref, fields if mode == "projection" else ())

    def reader(name: str):
        async def consume(inputs: tuple[str, ...]) -> str:
            if json.loads(inputs[0]) != expected:
                raise RuntimeError(f"{name} received incorrect values for {run_id}")
            verified.append(name)
            return expected["verdict"]

        return consume

    names = tuple(f"read_{index}" for index in range(READERS))
    tasks = [Task("publish", "publish")]
    tasks.extend(Task(name, name, ("publish",), artifact_fields=(("publish", FIELDS),)) for name in names)
    engine = Orchestrator({"publish": publish, **{name: reader(name) for name in names}},
                          artifact_readers={ADAPTER: fetch})
    started = perf_counter_ns()
    try:
        await engine.run(tasks, schedule="ready")
    finally:
        if reference is not None:
            async with pool.acquire() as peer:
                await peer.release(reference)
    if set(verified) != set(names) or len(verified) != READERS:
        raise RuntimeError(f"Missing or repeated agents in {run_id}")
    return (perf_counter_ns() - started) / 1e6


@dataclass(slots=True)
class Wave:
    milliseconds: float
    dag_ms: list[float]
    payload_bytes: int


async def wave(pool: PeerPool, load: int, mode: str, seed: int, evidence: str) -> Wave:
    before = pool.bytes
    started = perf_counter_ns()
    async with asyncio.TaskGroup() as group:
        dags = [group.create_task(run_dag(pool, f"{seed:03}-{mode[0]}-{index:02}", evidence, mode))
                for index in range(load)]
    return Wave((perf_counter_ns() - started) / 1e6, [dag.result() for dag in dags], pool.bytes - before)


def summarize(server: str, load: int, mode: str, waves: list[Wave], python: list[Wave]) -> dict:
    times = [item.milliseconds for item in waves]
    percentiles = quantiles(times, n=100, method="inclusive")
    dags = quantiles([time for item in waves for time in item.dag_ms], n=100, method="inclusive")
    result = {
        "configuration": f"{server}/{load}dags/{mode}", "runs": len(waves), "seeds": SEEDS,
        "p50": percentiles[49], "p95": percentiles[94], "p99": percentiles[98],
        "ci95": interval(times), "ci_method": "mean wave latency, percentile bootstrap, 2000 resamples, seed 2026",
        "latency_unit": "ms", "dag_p50_ms": dags[49], "dag_p95_ms": dags[94], "dag_p99_ms": dags[98],
        "dags_per_wave": load, "streams": load, "verification_agents_per_dag": READERS,
        "exact_dags": load * len(waves), "verified_reads": load * READERS * len(waves),
        "dags_per_second": 1000 * load / mean(times), "protobuf_bytes": sum(item.payload_bytes for item in waves),
    }
    if server == "rust":
        pairs = list(zip(python, waves, strict=True))
        if any(other.payload_bytes != item.payload_bytes for other, item in pairs):
            raise RuntimeError(f"Protobuf byte counts differ for {load}/{mode}")
        deltas = [other.milliseconds - item.milliseconds for other, item in pairs]
        result.update(paired_rust_savings_mean_ms=mean(deltas), paired_rust_savings_ci95_ms=interval(deltas))
    return result


async def run(targets: dict[str, str]) -> list[dict]:
    results = []
    for load in LOADS:
        samples: dict[tuple[str, str], list[Wave]] = {(server, mode): [] for server in targets for mode in MODES}
        async with AsyncExitStack() as stack:
            pools = {server: PeerPool([await stack.enter_async_context(metered_peer(target)) for _ in range(load)])
                     for server, target in targets.items()}
            for seed in (-3, -2, -1, *SEEDS):
                rng = Random(seed)
                evidence = rng.randbytes(EVIDENCE_BYTES // 2).hex()
                order = list(samples)
                rng.shuffle(order)
                for server, mode in order:
                    item = await wave(pools[server], load, mode, seed, evidence)
                    if seed >= 0:
                        samples[server, mode].append(item)
        results.extend(summarize(server, load, mode, waves, samples["python", mode])
                       for (server, mode), waves in samples.items())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="127.0.0.1:50061")
    parser.add_argument("--python-target", default="127.0.0.1:50062")
    args = parser.parse_args()
    output = Path(__file__).with_name("artifact-peer-load-results.json")
    output.write_text(json.dumps(asyncio.run(run({"rust": args.target, "python": args.python_target})),
                                 indent=2) + "\n", encoding="utf-8")
