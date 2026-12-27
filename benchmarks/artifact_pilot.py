"""Measure selective artifact delivery through the real DAG and MessagePack codec."""

import asyncio
import json
from random import Random
from statistics import mean, quantiles
from time import perf_counter_ns

from platform_pilot import SEEDS

from orchestrator.domain import ArtifactPayload, Message, Task
from orchestrator.orchestration import Orchestrator
from orchestrator.transport import decode_batch, encode_batch


class CountingTransport:
    bytes_sent = 0

    async def exchange(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        data = encode_batch(messages)
        self.bytes_sent += len(data)
        return decode_batch(data)


async def run() -> list[dict]:
    transport = CountingTransport()

    async def produce(inputs: tuple[str, ...]) -> ArtifactPayload:
        return ArtifactPayload((("status", inputs[0]), ("body", "x" * 65536)))

    async def consume(inputs: tuple[str, ...]) -> str:
        return json.loads(inputs[0])["status"]

    engine = Orchestrator({"produce": produce, "consume": consume}, transport=transport)
    samples = {"full": [], "projected": []}
    for seed in (-1, *SEEDS):
        order = list(samples)
        Random(seed).shuffle(order)
        for mode in order:
            transport.bytes_sent = 0
            fields = (("source", ("status",)),) if mode == "projected" else ()
            tasks = [
                Task("source", "produce", input=str(seed)),
                *(Task(str(i), "consume", ("source",), artifact_fields=fields) for i in range(3)),
            ]
            started = perf_counter_ns()
            result = await engine.run(tasks)
            elapsed = (perf_counter_ns() - started) / 1_000_000
            if any(result[str(i)] != str(seed) for i in range(3)):
                raise ValueError("Unexpected DAG result")
            if seed >= 0:
                samples[mode].append((elapsed, transport.bytes_sent))

    results = []
    for mode, rows in samples.items():
        durations, sizes = zip(*rows, strict=True)
        keys = quantiles(durations, n=100, method="inclusive")
        random = Random(2026)
        bootstrap = [mean(random.choices(durations, k=len(rows))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        results.append({
            "configuration": mode, "runs": len(rows), "seeds": SEEDS,
            "p50": keys[49], "p95": keys[94], "p99": keys[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms", "mean_messagepack_bytes": mean(sizes),
            "exact_matches": 3 * len(rows),
        })
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
