import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import grpc

from orchestrator.domain import Message
from orchestrator.transport import decode_batch, encode_batch

SERVICE = "orchestrator.transport.v1.Batches"
METHOD = f"/{SERVICE}/Exchange"
STREAM_METHOD = f"/{SERVICE}/ExchangeStream"
LIMIT = 8 * 1024 * 1024
OPTIONS = (("grpc.max_send_message_length", LIMIT), ("grpc.max_receive_message_length", LIMIT))


class GrpcStreamSession:
    def __init__(self, stream: grpc.aio.StreamStreamCall) -> None:
        self._stream = stream
        self._lock = asyncio.Lock()

    async def exchange(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        async with self._lock:
            payload = encode_batch(messages)
            if len(payload) > LIMIT:
                raise ValueError("Message batch exceeds gRPC limit")
            try:
                await self._stream.write(payload)
                response = await self._stream.read()
            except asyncio.CancelledError:
                self._stream.cancel()
                raise
            except grpc.aio.AioRpcError as error:
                raise ValueError(f"gRPC exchange failed ({error.code().name})") from None
            if response is grpc.aio.EOF:
                raise ValueError("gRPC stream ended before acknowledging a batch")
            return decode_batch(response)


@asynccontextmanager
async def stream_session(target: str) -> AsyncIterator[GrpcStreamSession]:
    async with grpc.aio.insecure_channel(target, options=OPTIONS) as channel:
        stream = channel.stream_stream(STREAM_METHOD)()
        try:
            yield GrpcStreamSession(stream)
        finally:
            stream.cancel()


class GrpcTransport:
    def __init__(self, target: str, max_in_flight: int = 8) -> None:
        if type(max_in_flight) is not int or max_in_flight < 1:
            raise ValueError("gRPC concurrency must be a positive integer")
        self._target = target
        self._slots = asyncio.Semaphore(max_in_flight)

    async def exchange(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        async with self._slots:
            payload = encode_batch(messages)
            if len(payload) > LIMIT:
                raise ValueError("Message batch exceeds gRPC limit")
            async with grpc.aio.insecure_channel(self._target, options=OPTIONS) as channel:
                try:
                    response = await channel.unary_unary(METHOD)(payload, timeout=30)
                except grpc.aio.AioRpcError as error:
                    raise ValueError(f"gRPC exchange failed ({error.code().name})") from None
            return decode_batch(response)

    async def exchange_stream(
        self, batches: AsyncIterator[tuple[Message, ...]],
    ) -> AsyncIterator[tuple[Message, ...]]:
        async with (
            self._slots,
            grpc.aio.insecure_channel(self._target, options=OPTIONS) as channel,
        ):
            stream = channel.stream_stream(STREAM_METHOD)(timeout=30)
            try:
                async for batch in batches:
                    payload = encode_batch(batch)
                    if len(payload) > LIMIT:
                        raise ValueError("Message batch exceeds gRPC limit")
                    await stream.write(payload)
                    response = await stream.read()
                    if response is grpc.aio.EOF:
                        raise ValueError("gRPC stream ended before acknowledging a batch")
                    yield decode_batch(response)
                await stream.done_writing()
                if await stream.read() is not grpc.aio.EOF:
                    raise ValueError("gRPC stream returned an unexpected batch")
            except grpc.aio.AioRpcError as error:
                raise ValueError(f"gRPC exchange failed ({error.code().name})") from None
            finally:
                stream.cancel()


async def _exchange(payload: bytes, context: grpc.aio.ServicerContext) -> bytes:
    try:
        decode_batch(payload)
    except ValueError:
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Invalid message batch")
    return payload


async def _exchange_stream(
    batches: AsyncIterator[bytes], context: grpc.aio.ServicerContext,
) -> AsyncIterator[bytes]:
    async for batch in batches:
        yield await _exchange(batch, context)


@asynccontextmanager
async def batch_server(address: str) -> AsyncIterator[tuple[grpc.aio.Server, int]]:
    server = grpc.aio.server(options=OPTIONS, maximum_concurrent_rpcs=32)
    server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
        SERVICE, {
            "Exchange": grpc.unary_unary_rpc_method_handler(_exchange),
            "ExchangeStream": grpc.stream_stream_rpc_method_handler(_exchange_stream),
        },
    ),))
    port = server.add_insecure_port(address)
    await server.start()
    try:
        yield server, port
    finally:
        await server.stop(grace=1)
