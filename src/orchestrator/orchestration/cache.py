import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import monotonic

from orchestrator.domain import AgentOutput

type RevisionDependency = tuple[str, tuple[str, ...] | None, AgentOutput]
type CacheKey = tuple[str, tuple[str, ...]] | tuple[str, str, tuple[RevisionDependency, ...]]
type PartitionedKey = tuple[CacheKey, str | None, float | None]
type CacheValue = AgentOutput


@dataclass(frozen=True, slots=True)
class CacheMetrics:
    hits: int
    misses: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class TaskCache:
    def __init__(self, capacity: int) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Cache capacity must be a positive integer")
        self._capacity = capacity
        self._values: OrderedDict[PartitionedKey, tuple[CacheValue, float | None]] = OrderedDict()
        self._pending: dict[PartitionedKey, asyncio.Future[CacheValue | None]] = {}
        self._hits = 0
        self._misses = 0

    @property
    def metrics(self) -> CacheMetrics:
        return CacheMetrics(self._hits, self._misses)

    async def get(
        self, lookup: CacheKey, compute: Callable[[], Awaitable[CacheValue]], *,
        scope: str | None = None, ttl: float | None = None,
    ) -> CacheValue:
        key = (lookup, scope, ttl)
        while key in self._pending:
            result = await asyncio.shield(self._pending[key])
            if result is not None:
                self._hits += 1
                return result
        if key in self._values:
            value, expires_at = self._values[key]
            if expires_at is None or monotonic() < expires_at:
                self._hits += 1
                self._values.move_to_end(key)
                return value
            del self._values[key]

        self._misses += 1
        pending = asyncio.get_running_loop().create_future()
        self._pending[key] = pending
        try:
            result = await compute()
            expires_at = None if ttl is None else monotonic() + ttl
            self._values[key] = (result, expires_at)
            if len(self._values) > self._capacity:
                self._values.popitem(last=False)
            pending.set_result(result)
            return result
        finally:
            del self._pending[key]
            if not pending.done():
                pending.set_result(None)
