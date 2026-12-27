import asyncio
import struct

import pytest

from orchestrator.domain import LatentPayload, Message, Task
from orchestrator.orchestration import Orchestrator
from orchestrator.transport import BinaryLoopback, decode_batch, encode_batch
from orchestrator.transport.quantization import dequantize_int8, quantize_int8


def test_latent_and_text_messages_round_trip_together():
    latent = LatentPayload("model:layer", struct.pack("<2f", 1, 2), "fallback")
    batch = (Message("text", ""), Message("latent", latent, 2))
    assert decode_batch(encode_batch(batch)) == batch


@pytest.mark.parametrize(("compatible", "expected"), [(True, "3"), (False, "fallback")])
def test_hybrid_dependency_uses_latent_reader_or_fallback(compatible, expected):
    async def source(inputs):
        return LatentPayload("model:layer", struct.pack("<2f", 1, 2), "fallback")

    async def reader(payload):
        if not compatible or payload.space != "model:layer":
            return None
        return str(int(sum(struct.unpack("<2f", payload.vector))))

    async def sink(inputs):
        return inputs[0]

    engine = Orchestrator(
        {"source": source, "sink": sink},
        transport=BinaryLoopback(),
        latent_readers={"sink": reader},
    )
    tasks = [Task("source", "source", cache=True), Task("sink", "sink", ("source",))]
    assert asyncio.run(engine.run(tasks)) == {"source": "fallback", "sink": expected}


def test_latent_vector_must_have_complete_float32_values():
    with pytest.raises(ValueError, match="float32"):
        LatentPayload("model:layer", b"x", "fallback")


def test_int8_message_uses_version_three_and_preserves_scale():
    values = (-1.0, 0.0, 0.5, 1.0)
    quantized = quantize_int8(struct.pack("<4f", *values))
    payload = LatentPayload("model:layer", quantized, "fallback", "int8")
    batch = (Message("source", payload, payload.wire_version),)
    assert payload.wire_version == 3
    assert decode_batch(encode_batch(batch)) == batch
    restored = struct.unpack("<4f", dequantize_int8(quantized, 4))
    assert restored == pytest.approx(values, abs=1 / 127)


def test_int8_rejects_invalid_dimensions_and_scale():
    with pytest.raises(ValueError, match="dimensions"):
        dequantize_int8(b"\0" * 5, 2)
    with pytest.raises(ValueError, match="scale"):
        dequantize_int8(b"\0" * 5, 1)
    with pytest.raises(ValueError, match="non-finite"):
        quantize_int8(struct.pack("<f", float("nan")))


def test_text_receiver_gets_fallback_without_vector_on_wire():
    sent = []

    class RecordingTransport(BinaryLoopback):
        async def exchange(self, messages):
            sent.extend(messages)
            return await super().exchange(messages)

    async def source(inputs):
        return LatentPayload("model:layer", struct.pack("<f", 1.0), "fallback")

    async def sink(inputs):
        return inputs[0]

    engine = Orchestrator({"source": source, "sink": sink}, transport=RecordingTransport())
    tasks = [Task("source", "source"), Task("sink", "sink", ("source",))]
    assert asyncio.run(engine.run(tasks))["sink"] == "fallback"
    assert sent == [Message("source", "fallback")]
