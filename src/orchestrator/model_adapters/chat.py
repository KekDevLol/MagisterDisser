import asyncio
import os
from dataclasses import dataclass, field
from math import isfinite
from urllib.parse import urlsplit

import httpx

from orchestrator.model_adapters.resilience import CircuitBreaker, ProviderUnavailable


@dataclass(frozen=True, slots=True)
class ChatResult:
    text: str
    prompt_tokens: int | None
    cached_tokens: int | None


def _token_count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True, slots=True)
class ChatCompletions:
    base_url: str
    model: str
    api_key_env: str | None = None
    timeout_seconds: float = 30
    max_tokens: int = 256
    trust_env: bool = True
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker, repr=False, compare=False)

    def __post_init__(self) -> None:
        url = urlsplit(self.base_url)
        if (
            url.scheme not in {"http", "https"} or not url.hostname or url.username
            or url.password or url.query or url.fragment
        ):
            raise ValueError("Expected an HTTP(S) base URL without credentials, query or fragment")
        if not self.model or not isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("Model and a finite positive HTTP timeout are required")
        if type(self.max_tokens) is not int or self.max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")

    async def __call__(self, inputs: tuple[str, ...]) -> str:
        return (await self.complete(inputs)).text

    async def complete(
        self, inputs: tuple[str, ...], *, client: httpx.AsyncClient | None = None,
    ) -> ChatResult:
        if client is None:
            async with httpx.AsyncClient(trust_env=self.trust_env) as session:
                return await self.complete(inputs, client=session)
        headers = {}
        if self.api_key_env:
            key = os.getenv(self.api_key_env)
            if not key:
                raise ValueError(f"Missing API key environment variable: {self.api_key_env}")
            headers["Authorization"] = f"Bearer {key}"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "\n\n".join(inputs)}],
            "temperature": 0,
            "max_tokens": self.max_tokens,
        }
        with self.breaker.request():
            try:
                async with asyncio.timeout(self.timeout_seconds):
                    response = await self._request(client, payload, headers)
            except TimeoutError:
                raise ProviderUnavailable("Model request exceeded its time budget") from None
            status = response.status_code
            if status == 429 or status >= 500:
                raise ProviderUnavailable(f"Model server returned HTTP {status}")
        if not response.is_success:
            raise ValueError(f"Model server returned HTTP {status}")
        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Empty model response")
        except (IndexError, KeyError, TypeError, ValueError):
            raise ValueError("Model server returned no non-empty text completion") from None
        usage = data.get("usage")
        if not isinstance(usage, dict):
            return ChatResult(content, None, None)
        prompt_tokens = _token_count(usage.get("prompt_tokens"))
        details = usage.get("prompt_tokens_details")
        cached_tokens = _token_count(details.get("cached_tokens")) if isinstance(details, dict) else None
        if prompt_tokens is not None and cached_tokens is not None and cached_tokens > prompt_tokens:
            cached_tokens = None
        return ChatResult(content, prompt_tokens, cached_tokens)

    async def _request(self, client: httpx.AsyncClient, payload: dict, headers: dict) -> httpx.Response:
        for backoff in (0, 0.1, 0.2):
            if backoff:
                await asyncio.sleep(backoff)
            try:
                return await client.post(
                    self.base_url.rstrip("/") + "/chat/completions", json=payload, headers=headers,
                    timeout=self.timeout_seconds,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                if backoff == 0.2:
                    raise ProviderUnavailable(f"Model request failed ({type(error).__name__})") from None
            except httpx.RequestError as error:
                raise ProviderUnavailable(f"Model request failed ({type(error).__name__})") from None
        raise AssertionError("Connection attempt did not complete")
