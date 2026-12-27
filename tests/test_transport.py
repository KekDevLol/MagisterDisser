import asyncio
from multiprocessing import get_context

import pytest

from orchestrator.domain import Message, Task
from orchestrator.model_adapters import length, uppercase
from orchestrator.orchestration import Orchestrator
from orchestrator.transport import BinaryLoopback, decode_batch, encode_batch
from orchestrator.transport.shared import SharedBatch, SharedMemoryTransport


def check_shared_batch(batch: SharedBatch) -> None:
    assert batch.read() == (Message("task", "данные"),)


def test_batch_round_trip_preserves_order_and_unicode():
    batch = (Message("left", "данные"), Message("right", ""))
    assert decode_batch(encode_batch(batch)) == batch


@pytest.mark.parametrize("invalid", [b"\xc1", b"\x91\x80", b"\x90\x90"])
def test_invalid_batch(invalid):
    with pytest.raises(ValueError, match="Invalid message batch"):
        decode_batch(invalid)


def test_unsupported_version():
    with pytest.raises(ValueError, match="Invalid message batch"):
        decode_batch(encode_batch((Message("task", "payload", 2),)))


def test_dag_exchanges_binary_messages():
    class RecordingLoopback(BinaryLoopback):
        async def exchange(self, messages):
            observed.append(messages)
            return await super().exchange(messages)

    observed = []
    engine = Orchestrator(
        {"uppercase": uppercase, "length": length}, transport=RecordingLoopback(),
    )
    tasks = [
        Task("first", "uppercase", input="данные"),
        Task("last", "length", ("first",)),
    ]
    assert asyncio.run(engine.run(tasks)) == {"first": "ДАННЫЕ", "last": "6"}
    assert observed == [(Message("first", "ДАННЫЕ"),)]


def test_shared_memory_round_trip_and_size_limit():
    async def run():
        transport = SharedMemoryTransport(max_batch_bytes=100)
        batch = (Message("task", "данные"),)
        assert await transport.exchange(batch) == batch
        with pytest.raises(ValueError, match="exceeds shared memory limit"):
            await transport.exchange((Message("task", "x" * 100),))

    asyncio.run(run())


def test_shared_memory_other_process():
    transport = SharedMemoryTransport()
    with transport.publish((Message("task", "данные"),)) as batch:
        process = get_context("spawn").Process(target=check_shared_batch, args=(batch,))
        process.start()
        try:
            process.join(10)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()
    with pytest.raises(FileNotFoundError):
        batch.read()


def test_shared_memory_released_on_failure():
    with (
        pytest.raises(RuntimeError),
        SharedMemoryTransport().publish((Message("task", "payload"),)) as batch,
    ):
        raise RuntimeError("worker failure")
    with pytest.raises(FileNotFoundError):
        batch.read()


def test_shared_memory_released_on_cancellation():
    async def run():
        published = asyncio.Future()

        async def producer():
            with SharedMemoryTransport().publish((Message("task", "payload"),)) as batch:
                published.set_result(batch)
                await asyncio.Future()

        task = asyncio.create_task(producer())
        batch = await published
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        with pytest.raises(FileNotFoundError):
            batch.read()

    asyncio.run(run())
