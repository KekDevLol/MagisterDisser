import asyncio

import pytest

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator


@pytest.mark.parametrize("schedule", ["wave", "ready"])
def test_early_stop_cancels_running_branch_and_skips_descendants(schedule):
    async def scenario():
        started = asyncio.Event()
        cleaned_up = asyncio.Event()

        async def evidence(inputs):
            await started.wait()
            return "failed"

        async def review(inputs):
            started.set()
            try:
                await asyncio.Future()
            finally:
                cleaned_up.set()

        async def summarize(inputs):
            raise AssertionError("Summary must not execute")

        engine = Orchestrator({"evidence": evidence, "review": review, "summarize": summarize})
        reports = []
        result = await asyncio.wait_for(engine.run([
            Task("test", "evidence"),
            Task("review", "review"),
            Task("summary", "summarize", ("test", "review")),
        ], schedule=schedule, on_stop=reports.append,
            stop_when=lambda task_id, output: task_id == "test" and output == "failed"), 2)
        assert result == {"test": "failed"}
        assert cleaned_up.is_set()
        report, = reports
        assert (report.evidence_task, report.evidence) == ("test", "failed")
        assert report.skipped == ("summary",)
        assert report.started_without_result == ("review",)

    asyncio.run(scenario())


def test_nonmatching_evidence_keeps_all_results():
    async def echo(inputs):
        return "|".join(inputs)

    engine = Orchestrator({"echo": echo})
    tasks = [Task("test", "echo", input="passed"), Task("summary", "echo", ("test",))]
    result = asyncio.run(engine.run(tasks, stop_when=lambda _, value: value == "failed"))
    assert result == {"test": "passed", "summary": "passed"}


def test_ready_schedule_starts_successor_before_unrelated_branch_finishes():
    async def scenario():
        successor_started = asyncio.Event()

        async def fast(inputs):
            return "fast"

        async def slow(inputs):
            await successor_started.wait()
            return "slow"

        async def successor(inputs):
            assert inputs == ("fast",)
            successor_started.set()
            return "done"

        engine = Orchestrator({"fast": fast, "slow": slow, "next": successor})
        tasks = [Task("a", "fast"), Task("b", "slow"), Task("c", "next", ("a",))]
        results = await asyncio.wait_for(engine.run(tasks, schedule="ready"), 2)
        assert results == {"a": "fast", "b": "slow", "c": "done"}

    asyncio.run(scenario())
