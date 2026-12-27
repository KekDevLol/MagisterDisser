import asyncio

import httpx
import pytest

from orchestrator.model_adapters.chat import ChatCompletions, ChatResult
from orchestrator.model_adapters.resilience import CircuitOpen, ProviderUnavailable


@pytest.mark.parametrize(("usage", "expected"), [
    ({}, ChatResult("ok", None, None)),
    ({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}}, ChatResult("ok", 10, 0)),
    ({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 8}}, ChatResult("ok", 10, 8)),
    ({"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 11}}, ChatResult("ok", 10, None)),
])
def test_completion_reports_prefix_cache_usage(monkeypatch, usage, expected):
    client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={
        "choices": [{"message": {"content": "ok"}}], "usage": usage,
    }))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=transport, **kwargs))
    adapter = ChatCompletions("http://127.0.0.1:11434/v1", "test")
    assert asyncio.run(adapter.complete(("query",))) == expected


def test_provider_circuit_rejects_calls_until_probe_succeeds(monkeypatch):
    now = 0
    monkeypatch.setattr("orchestrator.model_adapters.resilience.monotonic", lambda: now)
    statuses = iter([503, 503, 429, 200, 200])
    adapter = ChatCompletions("http://localhost/v1", "test")

    async def run():
        nonlocal now
        transport = httpx.MockTransport(lambda request: httpx.Response(next(statuses), json={
            "choices": [{"message": {"content": "ok"}}],
        }))
        async with httpx.AsyncClient(transport=transport) as client:
            for status in (503, 503, 429):
                with pytest.raises(ProviderUnavailable, match=f"HTTP {status}"):
                    await adapter.complete(("query",), client=client)
            with pytest.raises(CircuitOpen):
                await adapter.complete(("query",), client=client)
            now = 15
            assert (await adapter.complete(("query",), client=client)).text == "ok"
            assert (await adapter.complete(("query",), client=client)).text == "ok"

    asyncio.run(run())


def test_connection_error_retries_but_read_timeout_is_not_replayed():
    outcomes = iter([httpx.ConnectError("connect"), httpx.ReadTimeout("read")])

    def fail(request):
        raise next(outcomes)

    async def run():
        adapter = ChatCompletions("http://localhost/v1", "test")
        async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
            with pytest.raises(ProviderUnavailable, match="ReadTimeout"):
                await adapter.complete(("query",), client=client)

    asyncio.run(run())
