"""Temporal transport for the shared audit agent contract."""

import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from uuid import uuid4

from temporalio import activity, workflow
from temporalio.common import RetryPolicy
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker


@workflow.defn
class ReleaseAudit25:
    @workflow.run
    async def run(self, run_id: str, graph: dict[str, list[str]]) -> dict[str, str]:
        async def execute(name):
            parents = await asyncio.gather(*(tasks[parent] for parent in graph[name]))
            return await workflow.execute_activity(
                "release-audit-25-agent", args=[run_id, name, parents],
                start_to_close_timeout=timedelta(seconds=30),
                retry_policy=RetryPolicy(maximum_attempts=1),
                result_type=str,
            )

        tasks = {name: asyncio.create_task(execute(name)) for name in graph}
        return dict(zip(tasks, await asyncio.gather(*tasks.values()), strict=True))


@asynccontextmanager
async def temporal_runner(graph, histories, binary=None):
    callbacks = {}
    queue = f"audit25-{uuid4().hex}"

    @activity.defn(name="release-audit-25-agent")
    async def agent(run_id: str, name: str, inputs: list[str]) -> str:
        return await callbacks[run_id](name, tuple(inputs))

    async with (
        await WorkflowEnvironment.start_local(dev_server_download_version="v1.4.1",
                                              dev_server_existing_path=binary) as env,
        Worker(env.client, task_queue=queue, workflows=[ReleaseAudit25], activities=[agent]),
    ):
        async def run(execute):
            run_id = "audit25-" + uuid4().hex
            callbacks[run_id] = execute
            try:
                handle = await env.client.start_workflow(ReleaseAudit25.run, args=[run_id, graph],
                                                         id=run_id, task_queue=queue)
                result = await handle.result()
                if not histories:
                    histories.append(handle)
                return result
            finally:
                callbacks.pop(run_id)

        yield run
        if histories:
            # Export after the timed series, without adding a read to any measured run.
            histories[0] = (await histories[0].fetch_history()).to_json()
