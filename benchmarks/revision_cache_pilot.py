"""Measure selective rechecks after one source in a graph changes revision."""

import asyncio
import json
from random import Random
from time import perf_counter_ns

from artifact_pilot import CountingTransport
from platform_pilot import SEEDS
from research_pilot import summarize

from orchestrator.domain import ArtifactPayload, ArtifactReference, Task
from orchestrator.orchestration import Orchestrator

SOURCES = ("orders", "policy", "payments", "shipping")


async def benchmark() -> list[dict]:
    samples = {"uncached": [], "value_cache": [], "revision_cache": []}
    transport = CountingTransport()
    reads = checks = 0

    async def source(inputs: tuple[str, ...]) -> ArtifactReference:
        name, revision = inputs[0].split(":")
        return ArtifactReference("source", name, revision)

    async def read(reference: ArtifactReference, fields: tuple[str, ...]) -> ArtifactPayload:
        nonlocal reads
        reads += 1
        await asyncio.sleep(0.005)
        body = f"{reference.artifact_id}/{reference.revision}"
        return ArtifactPayload((("body", body),))

    async def check(inputs: tuple[str, ...]) -> str:
        nonlocal checks
        checks += 1
        return json.loads(inputs[0])["body"]

    async def combine(inputs: tuple[str, ...]) -> str:
        return "|".join(inputs)

    engine = Orchestrator(
        {"source": source, "check": check, "combine": combine},
        transport=transport, artifact_readers={"source": read},
    )

    def graph(mode: str, revisions: dict[str, int]) -> list[Task]:
        tasks = [Task(name, "source", input=f"{name}:{revisions[name]}") for name in SOURCES]
        reviews = tuple(f"check-{name}" for name in SOURCES)
        for name, review in zip(SOURCES, reviews, strict=True):
            tasks.append(Task(
                review, "check", (name,), cache=mode != "uncached",
                artifact_fields=((name, ("body",)),), cache_by_revision=mode == "revision_cache",
            ))
        return [*tasks, Task("summary", "combine", reviews)]

    for seed in (-1, *SEEDS):
        order = list(samples)
        rng = Random(seed)
        rng.shuffle(order)
        changed = rng.choice(SOURCES)
        initial = dict.fromkeys(SOURCES, 1)
        updated = {**initial, changed: 2}
        for mode in order:
            scope = f"{mode}/{seed}"
            await engine.run(graph(mode, initial), cache_scope=scope)
            reads = checks = transport.bytes_sent = 0
            start = perf_counter_ns()
            result = await engine.run(graph(mode, updated), cache_scope=scope)
            elapsed = (perf_counter_ns() - start) / 1_000_000
            expected = "|".join(f"{name}/{updated[name]}" for name in SOURCES)
            expected_reads = 1 if mode == "revision_cache" else 4
            expected_checks = 4 if mode == "uncached" else 1
            if (result["summary"], reads, checks) != (expected, expected_reads, expected_checks):
                raise ValueError(f"Unexpected result or work in {mode}, seed {seed}")
            if seed >= 0:
                samples[mode].append((elapsed, True, {
                    "model_calls": 0, "prompt_tokens": 0, "output_tokens": 0,
                    "reads": reads, "checks": checks, "bytes": transport.bytes_sent,
                }))

    results = summarize(samples)
    for result in results:
        values = [value for _, _, value in samples[result["configuration"]]]
        del result["model"]
        for name in ("reads", "checks", "bytes"):
            result[f"mean_{name}"] = sum(value[name] for value in values) / len(values)
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(benchmark()), indent=2))
