from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory

from orchestrator.domain import Message
from orchestrator.transport import decode_batch, encode_batch


@dataclass(frozen=True, slots=True)
class SharedBatch:
    name: str
    byte_length: int

    def read(self) -> tuple[Message, ...]:
        consumer = SharedMemory(name=self.name)
        try:
            if not 0 < self.byte_length <= consumer.size:
                raise ValueError("Invalid shared memory batch length")
            with consumer.buf[:self.byte_length] as payload:
                return decode_batch(payload)
        finally:
            consumer.close()


class SharedMemoryTransport:
    def __init__(self, max_batch_bytes: int = 8 * 1024 * 1024) -> None:
        if type(max_batch_bytes) is not int or max_batch_bytes < 1:
            raise ValueError("Shared memory limit must be a positive integer")
        self._max_batch_bytes = max_batch_bytes

    @contextmanager
    def publish(self, messages: tuple[Message, ...]) -> Iterator[SharedBatch]:
        encoded = encode_batch(messages)
        if len(encoded) > self._max_batch_bytes:
            raise ValueError("Message batch exceeds shared memory limit")
        producer = SharedMemory(create=True, size=len(encoded))
        try:
            producer.buf[:] = encoded
            yield SharedBatch(producer.name, len(encoded))
        finally:
            try:
                producer.unlink()
            finally:
                producer.close()

    async def exchange(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        with self.publish(messages) as batch:
            return batch.read()
