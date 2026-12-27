"""Python client for the Rust artifact peer over a versioned gRPC stream."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import grpc

from orchestrator.domain import ArtifactPayload, ArtifactReference
from orchestrator.transport import artifact_peer_pb2 as wire

ADAPTER = "grpc_artifact_peer"
METHOD = "/orchestrator.artifact.v1.ArtifactPeer/Exchange"


class ArtifactPeer:
    def __init__(self, stream: grpc.aio.StreamStreamCall, timeout: float) -> None:
        self._stream = stream
        self._timeout = timeout
        self._lock = asyncio.Lock()
        self.max_artifact_bytes = 0
        self.lease_seconds = 0

    async def _exchange(self, request: wire.Request, expected: str) -> wire.Reply:
        async with self._lock:
            try:
                async with asyncio.timeout(self._timeout):
                    await self._stream.write(request)
                    reply = await self._stream.read()
            except (asyncio.CancelledError, TimeoutError):
                self._stream.cancel()
                raise
            if reply is grpc.aio.EOF or reply.WhichOneof("result") != expected:
                self._stream.cancel()
                raise ValueError(f"Artifact peer did not return {expected}")
            return reply

    async def negotiate(self) -> None:
        reply = await self._exchange(wire.Request(hello=wire.Hello(version=1)), "limits")
        limits = reply.limits
        if limits.version != 1 or not limits.max_artifact_bytes or not limits.lease_seconds:
            raise ValueError("Unsupported artifact peer capabilities")
        self.max_artifact_bytes = limits.max_artifact_bytes
        self.lease_seconds = limits.lease_seconds

    async def put(
        self, payload: ArtifactPayload, *, artifact_id: str, run_id: str, node_id: str,
    ) -> ArtifactReference:
        put = wire.Put(artifact_id=artifact_id, run_id=run_id, node_id=node_id,
                       fields=[wire.Field(name=name, value=value) for name, value in payload.fields])
        if put.ByteSize() > self.max_artifact_bytes:
            raise ValueError("Artifact exceeds negotiated byte limit")
        reply = await self._exchange(wire.Request(put=put), "reference")
        return ArtifactReference(ADAPTER, reply.reference.artifact_id, reply.reference.revision)

    @staticmethod
    def _reference(reference: ArtifactReference) -> wire.Reference:
        if reference.adapter != ADAPTER:
            raise ValueError("Reference belongs to another artifact adapter")
        return wire.Reference(artifact_id=reference.artifact_id, revision=reference.revision)

    async def read(self, reference: ArtifactReference, fields: tuple[str, ...] = ()) -> ArtifactPayload:
        read = wire.Read(reference=self._reference(reference), fields=fields)
        reply = await self._exchange(wire.Request(read=read), "projection")
        return ArtifactPayload(tuple((field.name, field.value) for field in reply.projection.fields))

    async def release(self, reference: ArtifactReference) -> None:
        release = wire.Release(reference=self._reference(reference))
        await self._exchange(wire.Request(release=release), "released")


@asynccontextmanager
async def artifact_session(target: str, *, timeout: float = 5) -> AsyncIterator[ArtifactPeer]:
    async with grpc.aio.insecure_channel(target) as channel:
        call = channel.stream_stream(
            METHOD, request_serializer=wire.Request.SerializeToString, response_deserializer=wire.Reply.FromString,
        )()
        try:
            peer = ArtifactPeer(call, timeout)
            await peer.negotiate()
            yield peer
        finally:
            call.cancel()
