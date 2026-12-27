"""MessagePack codec and in-process binary transport."""

import msgspec

from orchestrator.domain import LatentPayload, Message


class _WireMessage(msgspec.Struct, array_like=True, frozen=True, tag=1):
    task_id: str
    payload: str


class _WireLatent(msgspec.Struct, array_like=True, frozen=True, tag=2):
    task_id: str
    space: str
    vector: bytes
    fallback: str


class _WireQuantized(msgspec.Struct, array_like=True, frozen=True, tag=3):
    task_id: str
    space: str
    vector: bytes
    fallback: str


_decoder = msgspec.msgpack.Decoder(tuple[_WireMessage | _WireLatent | _WireQuantized, ...])


def encode_batch(messages: tuple[Message, ...]) -> bytes:
    batch = []
    for message in messages:
        payload = message.payload
        if isinstance(payload, LatentPayload):
            if message.version != payload.wire_version:
                raise ValueError("Latent payload encoding does not match its wire version")
            batch.append((message.version, message.task_id, payload.space, payload.vector, payload.fallback))
        else:
            batch.append((message.version, message.task_id, payload))
    return msgspec.msgpack.encode(batch)


def decode_batch(data: bytes | memoryview) -> tuple[Message, ...]:
    try:
        messages = []
        for item in _decoder.decode(data):
            if isinstance(item, (_WireLatent, _WireQuantized)):
                encoding = "int8" if isinstance(item, _WireQuantized) else "float32"
                payload = LatentPayload(item.space, item.vector, item.fallback, encoding)
                messages.append(Message(item.task_id, payload, payload.wire_version))
            else:
                messages.append(Message(item.task_id, item.payload))
        return tuple(messages)
    except (msgspec.DecodeError, ValueError) as error:
        raise ValueError("Invalid message batch") from error


class BinaryLoopback:
    async def exchange(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        return decode_batch(encode_batch(messages))
