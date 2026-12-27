"""Compare full and projected reads through the same Rust artifact peer."""

import argparse
import asyncio
import json
import platform
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns

import grpc
from google.protobuf import __version__ as protobuf_version

from orchestrator.domain import ArtifactPayload
from orchestrator.transport import artifact_peer_pb2 as wire
from orchestrator.transport.artifact_peer import METHOD, ArtifactPeer

SEEDS = tuple(range(30))
SIZES = (256, 65536)
FANOUTS = (1, 8)
MODES = ("full", "projection")


@dataclass(slots=True)
class Sample:
    publish_ms: float
    reads_ms: float
    release_ms: float
    publish_bytes: int
    read_request_bytes: int
    read_reply_bytes: int
    release_bytes: int

    @property
    def cycle_ms(self) -> float:
        return self.publish_ms + self.reads_ms + self.release_ms

    @property
    def byte_counts(self) -> tuple[int, int, int, int]:
        return self.publish_bytes, self.read_request_bytes, self.read_reply_bytes, self.release_bytes


@dataclass(slots=True)
class Meter:
    sent: int = 0
    received: int = 0

    def encode(self, request: wire.Request) -> bytes:
        payload = request.SerializeToString()
        self.sent += len(payload)
        return payload

    def decode(self, payload: bytes) -> wire.Reply:
        self.received += len(payload)
        return wire.Reply.FromString(payload)

    @property
    def total(self) -> int:
        return self.sent + self.received


async def measure(peer: ArtifactPeer, meter: Meter, payload: ArtifactPayload, *,
                  seed: int, size: int, fanout: int, mode: str) -> Sample:
    before = meter.total
    started = perf_counter_ns()
    reference = await peer.put(payload, artifact_id=f"peer-{size}-{fanout}-{seed:03}-{mode[0]}",
                               run_id="artifact-study", node_id="publish")
    publish_ms = (perf_counter_ns() - started) / 1e6
    publish_bytes = meter.total - before

    fields = ("verdict", "failed_sources")
    sent, received = meter.sent, meter.received
    started = perf_counter_ns()
    reads = [await peer.read(reference, fields if mode == "projection" else ()) for _ in range(fanout)]
    reads_ms = (perf_counter_ns() - started) / 1e6
    read_request_bytes, read_reply_bytes = meter.sent - sent, meter.received - received

    before = meter.total
    started = perf_counter_ns()
    await peer.release(reference)
    release_ms = (perf_counter_ns() - started) / 1e6
    release_bytes = meter.total - before

    expected = payload.fields[:2]
    for read in reads:
        actual = read.fields if mode == "projection" else tuple((field, dict(read.fields)[field]) for field in fields)
        if actual != expected or (mode == "full" and read != payload):
            raise RuntimeError("Artifact content differed between the two read modes")

    return Sample(publish_ms, reads_ms, release_ms, publish_bytes, read_request_bytes,
                  read_reply_bytes, release_bytes)


def interval(values: list[float]) -> list[float]:
    rng = Random(2026)
    bootstrap = [mean(rng.choices(values, k=len(values))) for _ in range(2000)]
    bounds = quantiles(bootstrap, n=40, method="inclusive")
    return [bounds[0], bounds[-1]]


def summarize(size: int, fanout: int, mode: str, rows: list[Sample], baseline: list[Sample]) -> dict:
    times = [row.cycle_ms for row in rows]
    percentiles = quantiles(times, n=100, method="inclusive")
    reads = quantiles([row.reads_ms for row in rows], n=100, method="inclusive")
    result = {
        "configuration": f"{size}B/{fanout}reads/{mode}", "runs": len(rows), "seeds": SEEDS,
        "p50": percentiles[49], "p95": percentiles[94], "p99": percentiles[98],
        "ci95": interval(times), "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
        "latency_unit": "ms", "reads_p50_ms": reads[49], "reads_p95_ms": reads[94], "reads_p99_ms": reads[98],
        "publish_mean_ms": mean(row.publish_ms for row in rows),
        "release_mean_ms": mean(row.release_ms for row in rows),
        "publish_bytes": sum(row.publish_bytes for row in rows),
        "read_request_bytes": sum(row.read_request_bytes for row in rows),
        "read_reply_bytes": sum(row.read_reply_bytes for row in rows),
        "release_bytes": sum(row.release_bytes for row in rows),
        "exact_matches": len(rows), "host": platform.platform(), "python": platform.python_version(),
        "grpc": grpc.__version__, "protobuf": protobuf_version,
    }
    if mode == "projection":
        deltas = [base.cycle_ms - row.cycle_ms for base, row in zip(baseline, rows, strict=True)]
        result.update(paired_cycle_savings_mean_ms=mean(deltas), paired_cycle_savings_ci95_ms=interval(deltas))
    return result


@asynccontextmanager
async def metered_peer(target: str):
    meter = Meter()
    async with grpc.aio.insecure_channel(target) as channel:
        call = channel.stream_stream(METHOD, request_serializer=meter.encode, response_deserializer=meter.decode)()
        peer = ArtifactPeer(call, timeout=5)
        try:
            await peer.negotiate()
            yield peer, meter
        finally:
            call.cancel()


async def run(target: str, python_target: str | None = None) -> list[dict]:
    targets = {"rust": target}
    if python_target is not None:
        targets["python"] = python_target
    samples: dict[tuple[str, int, int, str], list[Sample]] = {
        (server, size, fanout, mode): [] for server in targets for size in SIZES for fanout in FANOUTS for mode in MODES
    }
    async with AsyncExitStack() as stack:
        peers = {server: await stack.enter_async_context(metered_peer(address)) for server, address in targets.items()}
        for seed in (-1, *SEEDS):
            rng = Random(seed)
            server_rng = Random(seed + 2026)
            cases = [(size, fanout) for size in SIZES for fanout in FANOUTS]
            rng.shuffle(cases)
            for size, fanout in cases:
                payload = ArtifactPayload((("verdict", "BLOCK"), ("failed_sources", f"S{seed:03}"),
                                           ("evidence", rng.randbytes(size // 2).hex())))
                order = list(MODES)
                rng.shuffle(order)
                for mode in order:
                    servers = list(peers)
                    server_rng.shuffle(servers)
                    for server in servers:
                        peer, meter = peers[server]
                        row = await measure(peer, meter, payload, seed=seed, size=size, fanout=fanout, mode=mode)
                        if seed >= 0:
                            samples[server, size, fanout, mode].append(row)

    output = []
    for (server, size, fanout, mode), rows in samples.items():
        result = summarize(size, fanout, mode, rows, samples[server, size, fanout, "full"])
        if python_target is not None:
            result["configuration"] = f"{server}/{result['configuration']}"
            if server == "rust":
                python_rows = samples["python", size, fanout, mode]
                if any(other.byte_counts != row.byte_counts for other, row in zip(python_rows, rows, strict=True)):
                    raise RuntimeError(f"Protocol byte counts differed for {size}/{fanout}/{mode}")
                deltas = [other.cycle_ms - row.cycle_ms for other, row in zip(python_rows, rows, strict=True)]
                result.update(paired_rust_savings_mean_ms=mean(deltas), paired_rust_savings_ci95_ms=interval(deltas))
        output.append(result)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="127.0.0.1:50061")
    parser.add_argument("--python-target")
    args = parser.parse_args()
    filename = "artifact-peer-language-results.json" if args.python_target else "rust-artifact-peer-results.json"
    output = Path(__file__).with_name(filename)
    output.write_text(json.dumps(asyncio.run(run(args.target, args.python_target)), indent=2) + "\n", encoding="utf-8")
