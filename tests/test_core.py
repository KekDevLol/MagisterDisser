import asyncio

import pytest

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator


def test_dependencies():
    async def run():
        async def increment(inputs):
            return str(sum(map(int, inputs)) + 1)

        engine = Orchestrator({"increment": increment})
        return await engine.run([
            Task("last", "increment", ("first",)),
            Task("first", "increment"),
        ])

    assert asyncio.run(run()) == {"first": "1", "last": "2"}


@pytest.mark.parametrize("tasks, message", [
    ([Task("a", "missing")], "Unknown agent"),
    ([Task("a", "agent", ("missing",))], "Unknown dependency"),
    ([Task("a", "agent", ("a",))], "Cycle"),
    ([Task("a", "agent"), Task("a", "agent")], "Duplicate task"),
])
def test_invalid_graph(tasks, message):
    async def agent(inputs):
        return ""

    with pytest.raises(ValueError, match=message):
        asyncio.run(Orchestrator({"agent": agent}).run(tasks))


def test_parallel_fan_out_and_fan_in():
    async def run():
        both_started = asyncio.Event()
        started = set()

        async def branch(inputs):
            value, = inputs
            started.add(value)
            if len(started) == 2:
                both_started.set()
            await both_started.wait()
            return value

        async def join(inputs):
            return "+".join(inputs)

        engine = Orchestrator({"branch": branch, "join": join})
        return await asyncio.wait_for(engine.run([
            Task("left", "branch", input="A"),
            Task("right", "branch", input="B"),
            Task("joined", "join", ("right", "left")),
        ]), timeout=2)

    assert asyncio.run(run())["joined"] == "B+A"


def test_task_timeout_cancels_running_agent():
    async def run():
        stopped = asyncio.Event()

        async def agent(inputs):
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        with pytest.raises(ExceptionGroup) as failure:
            await Orchestrator({"agent": agent}).run([
                Task("slow", "agent", timeout_seconds=0.01),
            ])
        assert isinstance(failure.value.exceptions[0], TimeoutError)
        assert stopped.is_set()

    asyncio.run(run())


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        Task("task", "agent", timeout_seconds=timeout)
