import asyncio
import os
import subprocess
import sys
from hashlib import sha256
from uuid import uuid4

import grpc
import pytest


@pytest.mark.parametrize("implementation", ["python", "rust"])
def test_artifact_peer_recovers_projection_after_disconnect(implementation):
    command = [sys.executable, "-m", "orchestrator.transport.artifact_peer_server"]
    if implementation == "rust":
        executable = os.getenv("ORCHESTRATOR_ARTIFACT_PEER_TEST_BINARY")
        if not executable:
            pytest.skip("Set ORCHESTRATOR_ARTIFACT_PEER_TEST_BINARY to the compiled Rust peer")
        command = [executable]
    pytest.importorskip("google.protobuf")
    from orchestrator.domain import ArtifactPayload, Task
    from orchestrator.orchestration import Orchestrator
    from orchestrator.transport import artifact_peer_pb2 as wire
    from orchestrator.transport.artifact_peer import ADAPTER, artifact_session

    async def exercise(target):
        payload = ArtifactPayload((("verdict", "BLOCK"), ("evidence", "x" * 65536)))
        identity = {"artifact_id": uuid4().hex, "run_id": "audit", "node_id": "publish"}
        async with artifact_session(target) as peer:
            reference = await peer.put(payload, **identity)
            put = wire.Put(**identity, fields=[wire.Field(name=name, value=value) for name, value in payload.fields])
            assert reference.revision == sha256(put.SerializeToString()).hexdigest()
            assert await peer.read(reference) == payload

        async with artifact_session(target) as peer:
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await peer.put(ArtifactPayload((("verdict", "ALLOW"),)), **identity)
            assert error.value.code() is grpc.StatusCode.ALREADY_EXISTS

        async with artifact_session(target) as peer:
            assert await peer.put(payload, **identity) == reference

            async def publish(inputs):
                return reference

            async def decide(inputs):
                assert inputs == ('{"verdict":"BLOCK"}',)
                return "BLOCK"

            engine = Orchestrator({"publish": publish, "decide": decide}, artifact_readers={ADAPTER: peer.read})
            result = await engine.run([
                Task("publish", "publish"),
                Task("decide", "decide", ("publish",), artifact_fields=(("publish", ("verdict",)),)),
            ])
            assert result["decide"] == "BLOCK"
            await peer.release(reference)
            await peer.release(reference)
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await peer.read(reference)
            assert error.value.code() is grpc.StatusCode.NOT_FOUND

    with subprocess.Popen([*command, "0"], stdout=subprocess.PIPE, text=True) as process:
        try:
            assert process.stdout is not None
            target = process.stdout.readline().strip()
            assert target.startswith("127.0.0.1:")
            asyncio.run(exercise(target))
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=5)
