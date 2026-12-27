"""Measure full and selective SQLite reads in an order-review DAG."""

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

FIELDS = ("status", "quantity", "price", "terms", "attachment")
REVISION = "rev-1"


class OrderReader:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection
        self.calls = 0
        self.value_bytes = 0

    async def __call__(
        self, reference: ArtifactReference, fields: tuple[str, ...],
    ) -> ArtifactPayload:
        if not fields or not set(fields).issubset(FIELDS):
            raise ValueError("Unknown order field")
        columns = ", ".join(fields)
        row = self.connection.execute(
            f"SELECT {columns} FROM orders WHERE id = ? AND revision = ?",
            (reference.artifact_id, reference.revision),
        ).fetchone()
        if row is None:
            raise ValueError("Unknown order revision")
        self.calls += 1
        self.value_bytes += sum(len(value.encode("utf-8")) for value in row)
        return ArtifactPayload(tuple(zip(fields, row, strict=True)))


def initialize(connection: sqlite3.Connection) -> None:
    connection.execute("""
        CREATE TABLE orders (
            id TEXT, revision TEXT, status TEXT, quantity TEXT, price TEXT,
            terms TEXT, attachment TEXT, PRIMARY KEY (id, revision)
        )
    """)
    connection.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (str(seed), REVISION, "shipped" if seed % 2 else "pending",
             str(seed + 2), "19", "verified", "x" * 65536)
            for seed in (-1, *SEEDS)
        ],
    )
    connection.commit()


async def measure(connection: sqlite3.Connection) -> dict[str, list[tuple[float, int, int, int]]]:
    reader = OrderReader(connection)
    transport = CountingTransport()

    async def reference(inputs: tuple[str, ...]) -> ArtifactReference:
        return ArtifactReference("orders", inputs[0], REVISION)

    async def materialize(inputs: tuple[str, ...]) -> ArtifactPayload:
        return await reader(await reference(inputs), FIELDS)

    async def delivery(inputs: tuple[str, ...]) -> str:
        return json.loads(inputs[0])["status"]

    async def invoice(inputs: tuple[str, ...]) -> str:
        row = json.loads(inputs[0])
        return str(int(row["quantity"]) * int(row["price"]))

    async def contract(inputs: tuple[str, ...]) -> str:
        return json.loads(inputs[0])["terms"]

    async def assemble(inputs: tuple[str, ...]) -> str:
        return "|".join(inputs)

    engine = Orchestrator(
        {"reference": reference, "materialize": materialize, "delivery": delivery, "invoice": invoice,
         "contract": contract, "assemble": assemble},
        transport=transport, artifact_readers={"orders": reader},
    )
    selections = {"delivery": ("status",), "invoice": ("quantity", "price"), "contract": ("terms",)}
    samples = {"full_once": [], "full_per_edge": [], "projected": []}
    for seed in (-1, *SEEDS):
        order = list(samples)
        Random(seed).shuffle(order)
        for mode in order:
            reader.calls = reader.value_bytes = transport.bytes_sent = 0
            producer = "materialize" if mode == "full_once" else "reference"
            tasks = [Task("order", producer, input=str(seed))]
            for name, fields in selections.items():
                selection = fields if mode == "projected" else FIELDS
                tasks.append(Task(name, name, ("order",), artifact_fields=(("order", selection),)))
            tasks.append(Task("summary", "assemble", tuple(selections)))
            started = perf_counter_ns()
            result = await engine.run(tasks)
            elapsed = (perf_counter_ns() - started) / 1_000_000
            status = "shipped" if seed % 2 else "pending"
            if result["summary"] != f"{status}|{(seed + 2) * 19}|verified":
                raise ValueError(f"Unexpected result for {mode}, seed {seed}")
            if seed >= 0:
                samples[mode].append((elapsed, reader.calls, reader.value_bytes, transport.bytes_sent))
    return samples


def run() -> list[dict]:
    with TemporaryDirectory() as directory, closing(sqlite3.connect(f"{directory}/orders.db")) as db:
        initialize(db)
        samples = asyncio.run(measure(db))

    results = []
    for mode, rows in samples.items():
        times, reads, storage_bytes, wire_bytes = zip(*rows, strict=True)
        latency = quantiles(times, n=100, method="inclusive")
        random = Random(2026)
        bootstrap = [mean(random.choices(times, k=len(rows))) for _ in range(2000)]
        bounds = quantiles(bootstrap, n=40, method="inclusive")
        results.append({
            "configuration": mode, "runs": len(rows), "seeds": SEEDS,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [bounds[0], bounds[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms",
            "mean_sql_queries": mean(reads),
            "mean_sql_value_bytes": mean(storage_bytes),
            "mean_messagepack_bytes": mean(wire_bytes),
            "exact_matches": len(rows),
            "host": platform.platform(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
        })
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
