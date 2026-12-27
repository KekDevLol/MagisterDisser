"""Admission to a shared inference server on one asyncio event loop."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from heapq import heapify, heappop, heappush
from itertools import count
from math import inf


class ModelAdmission:
    def __init__(self, capacity: int) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Model capacity must be a positive integer")
        self._available = capacity
        self._sequence = count()
        self._pending = 0
        self._waiting: list[tuple[float, int, asyncio.Future[None]]] = []

    def _compact(self) -> None:
        # Count suspended callers, including grants awaiting resumption.
        # Rebuild only when stale entries outnumber pending callers.
        if len(self._waiting) > 2 * self._pending:
            self._waiting = [row for row in self._waiting if not row[2].done()]
            heapify(self._waiting)

    def _release(self) -> None:
        while self._waiting:
            _, _, waiter = heappop(self._waiting)
            if not waiter.done():
                waiter.set_result(None)
                return
        self._available += 1

    @asynccontextmanager
    async def slot(self, deadline: float = inf) -> AsyncIterator[None]:
        if self._available:
            self._available -= 1
        else:
            waiter = asyncio.get_running_loop().create_future()
            heappush(self._waiting, (deadline, next(self._sequence), waiter))
            self._pending += 1
            try:
                await waiter
            except asyncio.CancelledError:
                if not waiter.cancelled():
                    self._release()
                raise
            finally:
                self._pending -= 1
                self._compact()
        try:
            yield
        finally:
            self._release()
