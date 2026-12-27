"""Measure full code snapshots against patches with revision-scoped context reads."""

import ast
import asyncio
import json
import platform
import sqlite3
from contextlib import closing
from random import Random
from statistics import mean, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from artifact_pilot import CountingTransport
from platform_pilot import SEEDS

from orchestrator.domain import ArtifactPayload, ArtifactReference, Task
from orchestrator.orchestration import Orchestrator

REVISION = "base"
FILES = ("app.py", "contract.py", "notes.txt")
SIZES = (0, 65536)


def read_files(
    db: sqlite3.Connection, reference: ArtifactReference, fields: tuple[str, ...],
) -> ArtifactPayload:
    values = []
    for name in fields:
        row = db.execute(
            "SELECT content FROM files WHERE project = ? AND revision = ? AND path = ?",
            (reference.artifact_id, reference.revision, name),
        ).fetchone()
        if row is None:
            raise ValueError(f"Missing {name} at {reference.revision}")
        values.append((name, row[0]))
    return ArtifactPayload(tuple(values))


def apply_patch(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError("Patch does not match base file")
    return source.replace(old, new, 1)


async def measure(db: sqlite3.Connection, notes_size: int) -> list[dict]:
    transport = CountingTransport()
    queries = storage_bytes = 0

    async def read(reference: ArtifactReference, fields: tuple[str, ...]) -> ArtifactPayload:
        nonlocal queries, storage_bytes
        payload = read_files(db, reference, fields)
        queries += len(fields)
        storage_bytes += sum(len(value.encode("utf-8")) for _, value in payload.fields)
        return payload

    async def select_revision(inputs: tuple[str, ...]) -> ArtifactReference:
        return ArtifactReference("code", inputs[0], REVISION)

    async def generate_patch(inputs: tuple[str, ...]) -> str:
        seed = int(inputs[0])
        # Every third seed deliberately generates a different expression.
        value = seed + 2 + (seed % 3 == 0)
        return json.dumps({"old": "return x", "new": f"return x + {value}"})

    async def snapshot(inputs: tuple[str, ...]) -> ArtifactPayload:
        project, patch = inputs
        base = dict((await read(ArtifactReference("code", project, REVISION), FILES)).fields)
        base["app.py"] = apply_patch(base["app.py"], **json.loads(patch))
        return ArtifactPayload(tuple(base.items()))

    def review(code: str, contract: str) -> str:
        accepted = ast.dump(ast.parse(code)) == ast.dump(ast.parse(contract))
        return json.dumps({"accepted": accepted})

    async def review_snapshot(inputs: tuple[str, ...]) -> str:
        files = json.loads(inputs[0])
        return review(files["app.py"], files["contract.py"])

    async def review_patch(inputs: tuple[str, ...]) -> str:
        patch, context = inputs
        files = json.loads(context)
        return review(apply_patch(files["app.py"], **json.loads(patch)), files["contract.py"])

    async def identity(inputs: tuple[str, ...]) -> str:
        return inputs[0]

    engine = Orchestrator(
        {
            "select_revision": select_revision,
            "generate": generate_patch,
            "snapshot": snapshot,
            "review_snapshot": review_snapshot,
            "review_patch": review_patch,
            "identity": identity,
        },
        transport=transport,
        artifact_readers={"code": read},
    )
    samples = {"snapshot": [], "patch": []}
    for seed in (-1, *SEEDS):
        project = str(seed)
        base = [
            (project, REVISION, "app.py", "def increment(x):\n    return x\n"),
            (project, REVISION, "contract.py", f"def increment(x):\n    return x + {seed + 2}\n"),
            (project, REVISION, "notes.txt", "a" * notes_size),
            (project, "working", "app.py", "def increment(x):\n    return -x\n"),
        ]
        db.executemany("INSERT INTO files VALUES (?, ?, ?, ?)", base)
        db.commit()
        order = list(samples)
        Random(seed).shuffle(order)
        for mode in order:
            transport.bytes_sent = queries = storage_bytes = 0
            tasks = [
                Task("project", "identity", input=project),
                Task("patch", "generate", ("project",)),
            ]
            if mode == "snapshot":
                tasks.extend([
                    Task("snapshot", "snapshot", ("project", "patch")),
                    Task("review", "review_snapshot", ("snapshot",)),
                ])
            else:
                tasks.extend([
                    Task("base", "select_revision", ("project",)),
                    Task("review", "review_patch", ("patch", "base"),
                         artifact_fields=(("base", FILES[:2]),)),
                ])
            start = perf_counter_ns()
            results = await engine.run(tasks)
            duration = (perf_counter_ns() - start) / 1_000_000
            accepted = json.loads(results["review"])["accepted"]
            if accepted != (seed % 3 != 0):
                raise ValueError(f"Unexpected verdict for {mode}, seed {seed}")
            if seed >= 0:
                samples[mode].append((duration, transport.bytes_sent, queries, storage_bytes, accepted))

    aggregates = []
    for mode, rows in samples.items():
        durations, wire, reads, read_bytes, accepted = zip(*rows, strict=True)
        latency = quantiles(durations, n=100, method="inclusive")
        random = Random(2026)
        bootstrap = [mean(random.choices(durations, k=len(rows))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        aggregates.append({
            "configuration": f"{mode}_{notes_size}",
            "runs": len(rows),
            "seeds": SEEDS,
            "p50": latency[49],
            "p95": latency[94],
            "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms",
            "exact_matches": len(rows),
            "accepted_patches": sum(accepted),
            "notes_bytes": notes_size,
            "mean_messagepack_bytes": mean(wire),
            "mean_sql_queries": mean(reads),
            "mean_sql_value_bytes": mean(read_bytes),
            "host": platform.platform(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
        })
    return aggregates


async def run() -> list[dict]:
    results = []
    for notes_size in SIZES:
        with TemporaryDirectory() as temp, closing(sqlite3.connect(f"{temp}/code.db")) as db:
            db.execute("""
                CREATE TABLE files (
                    project TEXT, revision TEXT, path TEXT, content TEXT,
                    PRIMARY KEY (project, revision, path)
                )
            """)
            results.extend(await measure(db, notes_size))
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
