import asyncio
import json
import sys

import grpc
import pytest

from orchestrator.domain import LatentPayload, Message
from orchestrator.transport.rpc import METHOD, GrpcTransport, batch_server


@pytest.mark.parametrize("transport", ["grpc", "grpc_stream"])
def test_grpc_cli_exchanges_batch(tmp_path, transport):
    async def run():
        async with batch_server("127.0.0.1:0") as (_, port):
            config = tmp_path / "graph.yaml"
            config.write_text(
                f"transport: {transport}\ngrpc_target: 127.0.0.1:{port}\n"
                "tasks:\n  - {id: first, agent: uppercase, input: hello}\n"
                "  - {id: last, agent: length, dependencies: [first]}\n"
                "  - {id: parallel, agent: uppercase, dependencies: [first]}\n",
                encoding="utf-8",
            )
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "orchestrator", "run", str(config),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            try:
                output, errors = await asyncio.wait_for(child.communicate(), 15)
                assert child.returncode == 0, errors.decode()
                assert json.loads(output) == {"first": "HELLO", "last": "5", "parallel": "HELLO"}
            finally:
                if child.returncode is None:
                    child.kill()
                    await child.wait()

    asyncio.run(run())


def test_grpc_stream_preserves_batches_and_releases_slot():
    async def run():
        latent = LatentPayload("model:last", b"\x00" * 4, "fallback")
        batches = [(Message("first", "данные"),), (), (Message("last", latent, 2),)]

        async def source():
            for batch in batches:
                yield batch

        async with batch_server("127.0.0.1:0") as (_, port):
            transport = GrpcTransport(f"127.0.0.1:{port}", max_in_flight=1)
            assert [batch async for batch in transport.exchange_stream(source())] == batches
            assert await asyncio.wait_for(transport.exchange(batches[0]), 5) == batches[0]

    asyncio.run(run())


def test_grpc_rejects_invalid_batch():
    async def run():
        async with (
            batch_server("127.0.0.1:0") as (_, port),
            grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel,
        ):
            with pytest.raises(grpc.aio.AioRpcError) as caught:
                await channel.unary_unary(METHOD)(b"\xc1", timeout=5)
            assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    asyncio.run(run())
