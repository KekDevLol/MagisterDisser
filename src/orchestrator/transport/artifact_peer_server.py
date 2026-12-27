"""Python reference implementation of the ArtifactPeer v1 service."""

import argparse
import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
from time import monotonic

import grpc

from orchestrator.transport import artifact_peer_pb2 as wire
from orchestrator.transport.artifact_peer import METHOD

MAX_BYTES = 1024 * 1024
MAX_ARTIFACTS = 64
LEASE_SECONDS = 60


class ProtocolError(Exception):
    def __init__(self, code: grpc.StatusCode, detail: str) -> None:
        super().__init__(detail)
        self.code = code


@dataclass(slots=True)
class Artifact:
    revision: str
    fields: dict[str, str]
    expires: float


class Store:
    def __init__(self) -> None:
        self._artifacts: dict[str, Artifact] = {}

    def put(self, put: wire.Put, now: float) -> wire.Reply:
        put.DiscardUnknownFields()
        if put.ByteSize() > MAX_BYTES:
            raise ProtocolError(grpc.StatusCode.RESOURCE_EXHAUSTED, "artifact exceeds byte limit")
        fields = {field.name: field.value for field in put.fields}
        if (not put.artifact_id or not put.run_id or not put.node_id or not fields
                or "" in fields or len(fields) != len(put.fields)):
            raise ProtocolError(grpc.StatusCode.INVALID_ARGUMENT, "invalid artifact identity or fields")
        revision = sha256(put.SerializeToString()).hexdigest()
        previous = self._artifacts.get(put.artifact_id)
        if previous is None:
            if len(self._artifacts) >= MAX_ARTIFACTS:
                raise ProtocolError(grpc.StatusCode.RESOURCE_EXHAUSTED, "artifact store is full")
            self._artifacts[put.artifact_id] = Artifact(revision, fields, now + LEASE_SECONDS)
        elif revision != previous.revision:
            raise ProtocolError(grpc.StatusCode.ALREADY_EXISTS, "artifact ID belongs to another revision")
        return wire.Reply(reference=wire.Reference(artifact_id=put.artifact_id, revision=revision))

    def find(self, reference: wire.Reference) -> Artifact:
        artifact = self._artifacts.get(reference.artifact_id)
        if artifact is None or artifact.revision != reference.revision:
            raise ProtocolError(grpc.StatusCode.NOT_FOUND, "artifact revision unavailable")
        return artifact

    def read(self, read: wire.Read) -> wire.Reply:
        if not read.HasField("reference"):
            raise ProtocolError(grpc.StatusCode.INVALID_ARGUMENT, "reference required")
        fields = self.find(read.reference).fields
        names = read.fields or fields.keys()
        seen = set()
        projection = wire.Projection()
        for name in names:
            if name in seen:
                raise ProtocolError(grpc.StatusCode.INVALID_ARGUMENT, "duplicate requested field")
            if name not in fields:
                raise ProtocolError(grpc.StatusCode.NOT_FOUND, "field not found")
            seen.add(name)
            projection.fields.add(name=name, value=fields[name])
        return wire.Reply(projection=projection)

    def operation(self, request: wire.Request) -> wire.Reply:
        now = monotonic()
        for key in [key for key, value in self._artifacts.items() if value.expires <= now]:
            del self._artifacts[key]
        match request.WhichOneof("operation"):
            case "put":
                return self.put(request.put, now)
            case "read":
                return self.read(request.read)
            case "release":
                if not request.release.HasField("reference"):
                    raise ProtocolError(grpc.StatusCode.INVALID_ARGUMENT, "reference required")
                reference = request.release.reference
                if reference.artifact_id in self._artifacts:
                    self.find(reference)
                    del self._artifacts[reference.artifact_id]
                return wire.Reply(released=wire.Released())
            case "hello":
                raise ProtocolError(grpc.StatusCode.FAILED_PRECONDITION, "handshake already completed")
            case _:
                raise ProtocolError(grpc.StatusCode.INVALID_ARGUMENT, "operation required")


@asynccontextmanager
async def artifact_server(port: int) -> AsyncIterator[int]:
    store = Store()

    async def exchange(requests: AsyncIterator[wire.Request], context: grpc.aio.ServicerContext):
        first = await anext(requests, None)
        if first is None or not first.HasField("hello") or first.hello.version != 1:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "protocol v1 handshake required")
        yield wire.Reply(limits=wire.Limits(version=1, max_artifact_bytes=MAX_BYTES, lease_seconds=LEASE_SECONDS))
        async for request in requests:
            try:
                yield store.operation(request)
            except ProtocolError as error:
                await context.abort(error.code, str(error))

    server = grpc.aio.server()
    service, method = METHOD[1:].split("/")
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(service, {
        method: grpc.stream_stream_rpc_method_handler(
            exchange, request_deserializer=wire.Request.FromString, response_serializer=wire.Reply.SerializeToString,
        ),
    }),))
    bound = server.add_insecure_port(f"127.0.0.1:{port}")
    await server.start()
    try:
        yield bound
    finally:
        await server.stop(grace=0)


async def serve(port: int) -> None:
    async with artifact_server(port) as bound:
        print(f"127.0.0.1:{bound}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, nargs="?", default=50062)
    try:
        asyncio.run(serve(parser.parse_args().port))
    except KeyboardInterrupt:
        pass
