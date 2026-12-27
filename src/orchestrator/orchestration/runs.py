"""Lifecycle of background runs owned by one event loop."""

import asyncio
from collections.abc import Awaitable, Callable
from uuid import uuid4

from orchestrator.observability import ExecutionTelemetry, active_run


class RunCapacityError(RuntimeError):
    pass


class Runs:
    def __init__(self, capacity: int = 128) -> None:
        self._capacity = capacity
        self._tasks: dict[str, asyncio.Task[dict]] = {}
        self.telemetry = ExecutionTelemetry()

    def start(self, execute: Callable[[], Awaitable[dict]]) -> dict:
        if len(self._tasks) >= self._capacity:
            expired = next((key for key, task in self._tasks.items() if task.done()), None)
            if expired is None:
                raise RunCapacityError("Run capacity reached")
            del self._tasks[expired]
        run_id = uuid4().hex
        async def traced_run() -> dict:
            token = active_run.set((self.telemetry, run_id))
            try:
                with self.telemetry.run(run_id):
                    return await execute()
            finally:
                active_run.reset(token)

        task = asyncio.create_task(traced_run())
        task.add_done_callback(self._collect_error)
        self._tasks[run_id] = task
        return {"id": run_id, "status": "running"}

    @staticmethod
    def _collect_error(task: asyncio.Task[dict]) -> None:
        if not task.cancelled():
            task.exception()

    async def status(self, run_id: str, *, cancel: bool = False) -> dict:
        task = self._tasks[run_id]
        response = {"id": run_id}
        if cancel and not task.done() and not task.cancelling():
            task.cancel()
        if task.cancelled():
            return {**response, "status": "cancelled"}
        if not task.done():
            return {**response, "status": "cancelling" if task.cancelling() else "running"}
        error = task.exception()
        if error is not None:
            return {**response, "status": "failed", "error": type(error).__name__}
        return {**response, "status": "succeeded", "result": task.result()}
