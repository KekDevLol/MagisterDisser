"""Conservative latency estimates for verified, prefix-aware model routing."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from time import monotonic


@dataclass(slots=True)
class _Latency:
    samples: int = 0
    seconds: float = 0.0

    def add(self, seconds: float) -> None:
        self.seconds = seconds if self.samples == 0 else 0.8 * self.seconds + 0.2 * seconds
        self.samples += 1


class KVRoutePolicy:
    """Track one recent explicit prefix per model and separate warm and cold latency."""

    def __init__(self, *, max_extra_cost: int = 0, ttl_seconds: float = 10,
                 min_samples: int = 5, min_savings_seconds: float = 0.005) -> None:
        if type(max_extra_cost) is not int or max_extra_cost < 0:
            raise ValueError("Maximum extra cost must be a non-negative integer")
        if type(min_samples) is not int or min_samples < 1:
            raise ValueError("Minimum samples must be a positive integer")
        if not isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("Prefix TTL must be finite and positive")
        if not isfinite(min_savings_seconds) or min_savings_seconds < 0:
            raise ValueError("Minimum savings must be finite and non-negative")
        self.max_extra_cost = max_extra_cost
        self._ttl = ttl_seconds
        self._minimum = min_samples
        self._savings = min_savings_seconds
        self._recent: dict[str, tuple[bytes, float]] = {}
        self._latency = {(role, warm): _Latency() for role in ("small", "large") for warm in (False, True)}

    def observe(self, role: str, prefix: str, *, seconds: float, prompt_tokens: int | None,
                cached_tokens: int | None) -> None:
        if role not in {"small", "large"} or not prefix or not isfinite(seconds) or seconds < 0:
            raise ValueError("Expected a model role, explicit prefix and finite non-negative latency")
        if not prompt_tokens or cached_tokens is None or not 0 <= cached_tokens <= prompt_tokens:
            self._recent.pop(role, None)
            return
        self._recent[role] = (sha256(prefix.encode()).digest(), monotonic() + self._ttl)
        self._latency[role, cached_tokens * 2 >= prompt_tokens].add(seconds)

    def prefer_large(self, inputs: tuple[str, ...]) -> bool:
        if len(inputs) < 2 or not inputs[0]:
            return False
        prefix = sha256(inputs[0].encode()).digest()
        now = monotonic()

        def warm(role: str) -> bool:
            recent = self._recent.get(role)
            return recent is not None and recent[0] == prefix and recent[1] > now

        if not warm("large"):
            return False
        small = self._latency["small", warm("small")]
        large = self._latency["large", True]
        return (min(small.samples, large.samples) >= self._minimum
                and small.seconds - large.seconds > self._savings)
