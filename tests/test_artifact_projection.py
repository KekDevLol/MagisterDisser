import asyncio
import json

import pytest

from orchestrator.domain import ArtifactPayload, ArtifactReference, Task
from orchestrator.orchestration import Orchestrator
from orchestrator.transport import BinaryLoopback


def test_artifact_projection_delivers_only_requested_fields():
    artifact = ArtifactPayload((("status", "ready"), ("body", "large payload")))

    async def produce(inputs):
        return artifact

    async def consume(inputs):
        assert json.loads(inputs[0]) == {"status": "ready"}
        return "verified"

    engine = Orchestrator({"produce": produce, "consume": consume}, transport=BinaryLoopback())
    result = asyncio.run(engine.run([
        Task("source", "produce"),
        Task("check", "consume", ("source",), artifact_fields=(("source", ("status",)),)),
    ]))
    assert result["source"] == artifact.encode()
    assert result["check"] == "verified"


def test_versioned_artifact_is_read_only_for_selected_fields():
    reference = ArtifactReference("records", "order-42", "rev-2")
    reads = []

    async def produce(inputs):
        return reference

    async def read(ref, fields):
        reads.append((ref, fields))
        record = {"status": "ready", "total": "42", "body": "x" * 65536}
        return ArtifactPayload(tuple((field, record[field]) for field in fields))

    async def consume(inputs):
        return inputs[0]

    engine = Orchestrator(
        {"produce": produce, "consume": consume},
        transport=BinaryLoopback(),
        artifact_readers={"records": read},
    )
    result = asyncio.run(engine.run([
        Task("source", "produce", cache=True),
        Task("status", "consume", ("source",), artifact_fields=(("source", ("status",)),)),
        Task("total", "consume", ("source",), artifact_fields=(("source", ("total",)),)),
        Task("reference", "consume", ("source",)),
    ]))
    assert reads == [(reference, ("status",)), (reference, ("total",))]
    assert json.loads(result["source"]) == {
        "adapter": "records", "artifact_id": "order-42", "revision": "rev-2",
    }
    assert result["reference"] == result["source"]
    assert json.loads(result["status"]) == {"status": "ready"}
    assert json.loads(result["total"]) == {"total": "42"}


def test_reference_projection_requires_registered_reader():
    async def produce(inputs):
        return ArtifactReference("missing", "order-42", "rev-2")

    engine = Orchestrator({"produce": produce})
    with pytest.raises(ExceptionGroup) as errors:
        asyncio.run(engine.run([
            Task("source", "produce"),
            Task("consumer", "produce", ("source",), artifact_fields=(("source", ("status",)),)),
        ]))
    assert str(errors.value.exceptions[0]) == "Unknown artifact reader: missing"
