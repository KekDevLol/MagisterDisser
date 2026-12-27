"""Measure sequential batches over a loopback gRPC connection."""

import asyncio
import json
from random import Random
from statistics import mean, quantiles
from time import perf_counter

from orchestrator.domain import Message
from orchestrator.transport import BinaryLoopback, encode_batch
from orchestrator.transport.rpc import GrpcTransport, batch_server, stream_session
from orchestrator.transport.shared import SharedMemoryTransport

SEEDS = tuple(range(30))


async def run() -> None:
    local = {"messagepack": BinaryLoopback(), "shared_memory": SharedMemoryTransport()}
    measurements: dict[str, list[float]] = {name: [] for name in ("unary", "stream", *local)}
    batches = [(Message(str(index), "x" * 4096),) for index in range(16)]

    async with batch_server("127.0.0.1:0") as (_, port):
        target = f"127.0.0.1:{port}"
        transport = GrpcTransport(target)
        for seed in (-1, *SEEDS):
            random = Random(seed)
            order = list(measurements)
            random.shuffle(order)

            for mode in order:
                start = perf_counter()
                if mode == "stream":
                    async with stream_session(target) as session:
                        received = [await session.exchange(batch) for batch in batches]
                else:
                    selected = local.get(mode, transport)
                    received = [await selected.exchange(batch) for batch in batches]
                elapsed = (perf_counter() - start) * 1000
                if received != batches:
                    raise ValueError("Transport changed the batch")
                if seed >= 0:
                    measurements[mode].append(elapsed)

    rows = []
    for mode, durations in measurements.items():
        random = Random(2026)
        bootstrap = [mean(random.choices(durations, k=len(durations))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        percentiles = quantiles(durations, n=100, method="inclusive")
        rows.append({
            "configuration": mode,
            "runs": len(durations),
            "seeds": SEEDS,
            "p50": percentiles[49],
            "p95": percentiles[94],
            "p99": percentiles[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms per 16 sequential batches",
            "payload_bytes_one_way": sum(len(encode_batch(batch)) for batch in batches),
        })
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    asyncio.run(run())
