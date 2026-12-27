import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from graphlib import CycleError, TopologicalSorter

from orchestrator.domain import (
    AgentOutput,
    ArtifactPayload,
    ArtifactReference,
    LatentPayload,
    Message,
    MessageTransport,
    Task,
)
from orchestrator.observability import NodeSpan, active_run
from orchestrator.orchestration.cache import CacheMetrics, TaskCache
from orchestrator.orchestration.checkpoint import Checkpoint

type Output = AgentOutput
type Agent = Callable[[tuple[str, ...]], Awaitable[Output]]
type LatentReader = Callable[[LatentPayload], Awaitable[str | None]]
type ArtifactReader = Callable[[ArtifactReference, tuple[str, ...]], Awaitable[ArtifactPayload]]
type StopCondition = Callable[[str, Output], bool]
type ExecuteNode = Callable[[Task], Awaitable[Output]]


@dataclass(frozen=True, slots=True)
class StopReport:
    evidence_task: str
    evidence: Output
    skipped: tuple[str, ...]
    started_without_result: tuple[str, ...]


async def _stop_on_result(
    executions: Mapping[str, asyncio.Task[Output]],
    results: dict[str, Output],
    condition: StopCondition,
) -> bool:
    task_ids = {execution: task_id for task_id, execution in executions.items()}
    pending = set(task_ids)
    while pending:
        completed, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        batch = {task_ids[execution]: execution.result() for execution in completed}
        results.update(batch)
        if any(condition(task_id, batch[task_id]) for task_id in sorted(batch)):
            for execution in pending:
                execution.cancel()
            return True
    return False


class Orchestrator:
    def __init__(
        self, agents: Mapping[str, Agent], *, transport: MessageTransport | None = None,
        cache_capacity: int = 128,
        latent_readers: Mapping[str, LatentReader] | None = None,
        artifact_readers: Mapping[str, ArtifactReader] | None = None,
    ) -> None:
        self._agents = dict(agents)
        self._transport = transport
        self._cache = TaskCache(cache_capacity)
        self._latent_readers = dict(latent_readers or {})
        self._artifact_readers = dict(artifact_readers or {})

    @property
    def cache_metrics(self) -> CacheMetrics:
        return self._cache.metrics

    async def _read(self, agent: str, payload: str | LatentPayload) -> str:
        if isinstance(payload, str):
            return payload
        reader = self._latent_readers.get(agent)
        decoded = await reader(payload) if reader is not None else None
        return payload.fallback if decoded is None else decoded

    def _dependency_messages(
        self, task: Task, payloads: tuple[str | LatentPayload, ...],
    ) -> tuple[Message, ...]:
        messages = []
        accepts_latent = task.agent in self._latent_readers
        for parent, payload in zip(task.dependencies, payloads, strict=True):
            if isinstance(payload, LatentPayload):
                if accepts_latent:
                    messages.append(Message(parent, payload, payload.wire_version))
                    continue
                payload = payload.fallback
            messages.append(Message(parent, payload))
        return tuple(messages)

    async def _dependency_payloads(
        self, task: Task, results: Mapping[str, Output],
    ) -> tuple[str | LatentPayload, ...]:
        projections = dict(task.artifact_fields)
        payloads = []
        for parent in task.dependencies:
            payload = results[parent]
            fields = projections.get(parent)
            if isinstance(payload, ArtifactReference):
                if fields is None:
                    payload = payload.encode()
                else:
                    reader = self._artifact_readers.get(payload.adapter)
                    if reader is None:
                        raise ValueError(f"Unknown artifact reader: {payload.adapter}")
                    payload = (await reader(payload, fields)).encode(fields)
            elif isinstance(payload, ArtifactPayload):
                payload = payload.encode(fields)
            elif fields is not None:
                raise ValueError(f"Dependency {parent} did not produce an artifact")
            payloads.append(payload)
        return tuple(payloads)

    async def _agent_inputs(self, task: Task, results: Mapping[str, Output]) -> tuple[str, ...]:
        payloads = await self._dependency_payloads(task, results)
        if self._transport is not None and payloads:
            messages = self._dependency_messages(task, payloads)
            exchanged = await self._transport.exchange(messages)
            if tuple(message.task_id for message in exchanged) != task.dependencies:
                raise ValueError("Transport returned mismatched dependencies")
            payloads = tuple(message.payload for message in exchanged)
        inputs = tuple([await self._read(task.agent, payload) for payload in payloads])
        return inputs + (task.input,) if task.input else inputs

    async def _execute_node(
        self, task: Task, results: Mapping[str, Output], cache_scope: str | None,
    ) -> Output:
        async with asyncio.timeout(task.timeout_seconds):
            agent = self._agents[task.agent]
            if task.cache_by_revision:
                projections = dict(task.artifact_fields)
                dependencies = tuple(
                    (parent, projections.get(parent), results[parent]) for parent in task.dependencies
                )

                async def compute() -> Output:
                    return await agent(await self._agent_inputs(task, results))

                return await self._cache.get(
                    (task.agent, task.input, dependencies), compute,
                    scope=cache_scope, ttl=task.cache_ttl_seconds,
                )

            inputs = await self._agent_inputs(task, results)
            if task.cache:
                return await self._cache.get(
                    (task.agent, inputs), lambda: agent(inputs),
                    scope=cache_scope, ttl=task.cache_ttl_seconds,
                )
            return await agent(inputs)

    async def _run_ready(
        self, graph: TopologicalSorter[str], by_id: Mapping[str, Task],
        results: dict[str, Output], execute: ExecuteNode, stop_when: StopCondition | None,
        launched: set[str],
    ) -> None:
        pending: dict[asyncio.Task[Output], str] = {}
        finished: asyncio.Queue[asyncio.Task[Output]] = asyncio.Queue()
        async with asyncio.TaskGroup() as group:
            while graph.is_active():
                for task_id in graph.get_ready():
                    launched.add(task_id)
                    execution = group.create_task(execute(by_id[task_id]))
                    pending[execution] = task_id
                    execution.add_done_callback(finished.put_nowait)
                completed = [await finished.get()]
                while not finished.empty():
                    completed.append(finished.get_nowait())
                batch = {pending.pop(execution): execution.result() for execution in completed}
                results.update(batch)
                if stop_when is not None and any(
                    stop_when(task_id, batch[task_id]) for task_id in sorted(batch)
                ):
                    for execution in pending:
                        execution.cancel()
                    break
                graph.done(*batch)

    async def run(
        self, tasks: Sequence[Task], *, cache_scope: str | None = None,
        stop_when: StopCondition | None = None, schedule: str = "wave",
        on_stop: Callable[[StopReport], None] | None = None,
        checkpoint: Checkpoint | None = None, max_parallel: int | None = None,
    ) -> dict[str, str]:
        if cache_scope is not None and (not isinstance(cache_scope, str) or not cache_scope.strip()):
            raise ValueError("Cache scope must be a non-empty string")
        if schedule not in ("wave", "ready"):
            raise ValueError("Schedule must be wave or ready")
        by_id = {task.id: task for task in tasks}
        if len(by_id) != len(tasks):
            raise ValueError("Duplicate task ID")

        graph = TopologicalSorter[str]()
        for task in tasks:
            if task.agent not in self._agents:
                raise ValueError(f"Unknown agent: {task.agent}")
            for dependency in task.dependencies:
                if dependency not in by_id:
                    raise ValueError(f"Unknown dependency: {dependency}")
            graph.add(task.id, *task.dependencies)
        try:
            graph.prepare()
        except CycleError as error:
            raise ValueError("Cycle in task graph") from error

        if max_parallel is not None and (type(max_parallel) is not int or max_parallel < 1):
            raise ValueError("max_parallel must be a positive integer")
        slots = asyncio.Semaphore(max_parallel) if max_parallel is not None else None
        results: dict[str, Output] = {}

        async def run_node(task: Task, span: NodeSpan | None = None) -> Output:
            if checkpoint is not None:
                saved = checkpoint.read(task.id)
                if saved is not None:
                    if span is not None:
                        span.outcome = "restored"
                    return saved
            if slots is None:
                return await execute_attempt(task)
            async with slots:
                return await execute_attempt(task)

        async def execute_attempt(task: Task) -> Output:
            if checkpoint is None:
                return await self._execute_node(task, results, cache_scope)
            attempt = checkpoint.start_attempt(task.id)
            try:
                with checkpoint.effect_scope(task.id):
                    output = await self._execute_node(task, results, cache_scope)
                checkpoint.save(task.id, output, attempt=attempt)
            except asyncio.CancelledError:
                checkpoint.finish_attempt(attempt, "cancelled")
                raise
            except Exception:
                checkpoint.finish_attempt(attempt, "failed")
                raise
            return output

        execute = run_node
        telemetry_context = active_run.get()
        if telemetry_context is not None:
            telemetry, run_id = telemetry_context

            async def traced_node(task: Task) -> Output:
                with telemetry.node(run_id, task.id) as span:
                    return await run_node(task, span)

            execute = traced_node
        elif checkpoint is None and slots is None:
            execute = partial(self._execute_node, results=results, cache_scope=cache_scope)
        launched: set[str] = set()
        evidence: tuple[str, Output] | None = None

        def record_stop(task_id: str, value: Output) -> bool:
            nonlocal evidence
            if stop_when is not None and stop_when(task_id, value):
                evidence = (task_id, value)
                return True
            return False

        condition = record_stop if stop_when is not None and on_stop is not None else stop_when
        if schedule == "ready":
            await self._run_ready(graph, by_id, results, execute, condition, launched)
        else:
            while graph.is_active():
                ready = graph.get_ready()
                executions: dict[str, asyncio.Task[Output]] = {}
                stopped = False
                async with asyncio.TaskGroup() as group:
                    for task_id in ready:
                        launched.add(task_id)
                        task = by_id[task_id]
                        executions[task_id] = group.create_task(
                            execute(task),
                        )
                    if condition is not None:
                        stopped = await _stop_on_result(executions, results, condition)
                if stopped:
                    break
                if condition is None:
                    for task_id, execution in executions.items():
                        results[task_id] = execution.result()
                graph.done(*ready)
        if evidence is not None and on_stop is not None:
            on_stop(StopReport(
                evidence_task=evidence[0], evidence=evidence[1],
                skipped=tuple(task_id for task_id in by_id if task_id not in launched),
                started_without_result=tuple(
                    task_id for task_id in by_id if task_id in launched and task_id not in results
                ),
            ))
        return {
            key: (
                result.encode() if isinstance(result, (ArtifactPayload, ArtifactReference))
                else result.fallback if isinstance(result, LatentPayload) else result
            )
            for key, result in results.items()
        }
