"""Circuit breaker for one model provider on an asyncio event loop."""

from collections.abc import Iterator
from contextlib import contextmanager
from time import monotonic


class ProviderUnavailable(ValueError):
    pass


class CircuitOpen(ProviderUnavailable):
    pass


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, cooldown_seconds: float = 15) -> None:
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._failures = 0
        self._open_until: float | None = None
        self._probe = False
        self._generation = 0

    @contextmanager
    def request(self) -> Iterator[None]:
        probing = self._open_until is not None
        if probing:
            if monotonic() < self._open_until or self._probe:
                raise CircuitOpen("Model provider circuit is open")
            self._probe = True
        generation = self._generation
        try:
            yield
        except ProviderUnavailable:
            if generation == self._generation:
                self._failures += 1
                if probing or self._failures >= self._threshold:
                    self._open_until = monotonic() + self._cooldown
                    self._generation += 1
            raise
        else:
            if generation == self._generation:
                self._failures = 0
                self._open_until = None
        finally:
            if probing:
                self._probe = False
