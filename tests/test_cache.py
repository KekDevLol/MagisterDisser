import asyncio

import pytest

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator
from orchestrator.orchestration.cache import TaskCache


def test_cancelled_cache_owner_releases_waiter():
    async def run():
        cache = TaskCache(2)
        key = ("agent", ("input",))
        blocked = asyncio.Event()

        async def owner():
            blocked.set()
            await asyncio.Future()

        async def retry():
            return "recovered"

        first = asyncio.create_task(cache.get(key, owner))
        await blocked.wait()
        second = asyncio.create_task(cache.get(key, retry))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await asyncio.wait_for(second, 1) == "recovered"
        assert await cache.get(key, retry) == "recovered"
        assert cache.metrics.misses == 2
        assert cache.metrics.hits == 1

    asyncio.run(run())


def test_cache_coalesces_parallel_tasks_and_reuses_across_runs():
    async def run():
        calls = []

        async def agent(inputs):
            calls.append(inputs)
            await asyncio.sleep(0)
            return "|".join(inputs)

        engine = Orchestrator({"agent": agent})
        tasks = [
            Task("a", "agent", input="first", cache=True),
            Task("b", "agent", input="first", cache=True),
            Task("c", "agent", input="second", cache=True),
        ]
        assert await engine.run(tasks) == {"a": "first", "b": "first", "c": "second"}
        assert await engine.run(tasks[:1]) == {"a": "first"}
        assert calls == [("first",), ("second",)]
        assert engine.cache_metrics.hits == 2
        assert engine.cache_metrics.misses == 2
        assert engine.cache_metrics.hit_rate == 0.5

    asyncio.run(run())


def test_cache_evicts_least_recently_used_entry():
    async def run():
        calls = []

        async def agent(inputs):
            calls.extend(inputs)
            return inputs[0]

        engine = Orchestrator({"agent": agent}, cache_capacity=2)
        for item in ("a", "b", "a", "c", "b"):
            await engine.run([Task("node", "agent", input=item, cache=True)])
        assert calls == ["a", "b", "c", "b"]

    asyncio.run(run())


def test_failed_cache_entry_can_be_retried():
    async def run():
        attempts = 0

        async def agent(inputs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ValueError("failure")
            return ""

        engine = Orchestrator({"agent": agent})
        tasks = [Task("a", "agent", cache=True)]
        with pytest.raises(ExceptionGroup):
            await engine.run(tasks)
        assert await engine.run(tasks) == {"a": ""}
        assert await engine.run(tasks) == {"a": ""}
        assert attempts == 2

    asyncio.run(run())
