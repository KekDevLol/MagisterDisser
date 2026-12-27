import asyncio
import re
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from math import inf
from time import perf_counter_ns

import yaml

from orchestrator.domain import MessageTransport, Task
from orchestrator.domain.ontology import validate_ontology
from orchestrator.model_adapters import length, uppercase
from orchestrator.model_adapters.chat import ChatCompletions
from orchestrator.orchestration import Agent, Orchestrator
from orchestrator.orchestration.admission import ModelAdmission
from orchestrator.orchestration.cache import CacheMetrics
from orchestrator.orchestration.checkpoint import Checkpoint
from orchestrator.orchestration.routing import Answer, Cascade, Model, ScenarioBudget
from orchestrator.transport import BinaryLoopback
from orchestrator.transport.rpc import GrpcTransport, stream_session
from orchestrator.transport.shared import SharedMemoryTransport

DEMO = (Task("uppercase", "uppercase", input="hello"), Task("length", "length", ("uppercase",)))


def configured_engine(
    graph: dict, *, session: MessageTransport | None = None,
    model_slots: asyncio.Semaphore | ModelAdmission | None = None, deadline: float = inf,
) -> Orchestrator:
    builtins = {"uppercase": uppercase, "length": length}
    agents: dict[str, Agent] = dict(builtins)
    models: dict[str, Model] = {}
    for name, settings in graph.get("models", {}).items():
        adapter_name = settings["adapter"]
        adapter: Callable[[tuple[str, ...]], Awaitable[str]]
        if adapter_name == "chat_completions":
            chat = ChatCompletions(
                base_url=settings["base_url"],
                model=settings["model"],
                api_key_env=settings.get("api_key_env"),
                timeout_seconds=settings.get("timeout_seconds", 30),
                max_tokens=settings.get("max_tokens", 256),
            )
            async def call_chat(
                inputs: tuple[str, ...], chat: ChatCompletions = chat,
            ) -> str:
                slots = model_slots.slot(deadline) if isinstance(model_slots, ModelAdmission) else model_slots
                async with slots if slots is not None else nullcontext():
                    return await chat(inputs)

            adapter = call_chat
        else:
            adapter = builtins[adapter_name]
        pattern = settings.get("acceptance_pattern")
        if pattern is not None and "confidence" in settings:
            raise ValueError(f"Model {name}: choose confidence or acceptance_pattern")
        acceptance = re.compile(pattern) if pattern is not None else None
        confidence = Answer("", settings["confidence"]).confidence if acceptance is None else 0.0

        async def invoke(
            inputs: tuple[str, ...],
            adapter: Callable[[tuple[str, ...]], Awaitable[str]] = adapter,
            confidence: float = confidence,
            acceptance: re.Pattern[str] | None = acceptance,
        ) -> Answer:
            text = await adapter(inputs)
            score = confidence if acceptance is None else float(bool(acceptance.fullmatch(text.strip())))
            return Answer(text, score)

        models[name] = Model(invoke, settings["cost_units"])
    budget = ScenarioBudget(graph["budget_units"]) if "budget_units" in graph else None
    for name, settings in graph.get("cascades", {}).items():
        if name in agents:
            raise ValueError(f"Cascade name conflicts with a built-in agent: {name}")
        agents[name] = Cascade(
            models[settings["small"]], models[settings["large"]],
            settings["threshold"], settings["budget_units"], budget,
        )
    transport = graph.get("transport", "direct")
    if transport == "grpc_stream" and session is not None:
        return Orchestrator(agents, transport=session)
    if transport == "grpc":
        return Orchestrator(agents, transport=GrpcTransport(
            graph["grpc_target"], graph.get("grpc_max_in_flight", 8),
        ))
    transports = {
        "direct": None, "messagepack": BinaryLoopback, "shared_memory": SharedMemoryTransport,
    }
    if not isinstance(transport, str) or transport not in transports:
        raise ValueError(f"Unknown transport: {transport}")
    factory = transports[transport]
    return Orchestrator(agents, transport=factory() if factory else None)


async def run_graph(
    graph: dict, tasks: list[Task], *,
    model_slots: asyncio.Semaphore | ModelAdmission | None = None, deadline: float = inf,
    checkpoint: Checkpoint | None = None, max_parallel: int | None = None,
) -> tuple[dict[str, str], CacheMetrics]:
    streaming = graph.get("transport") == "grpc_stream"
    context = stream_session(graph["grpc_target"]) if streaming else nullcontext()
    async with context as session:
        engine = configured_engine(graph, session=session, model_slots=model_slots, deadline=deadline)
        results = await engine.run(
            tasks, cache_scope=graph.get("cache_scope"), schedule=graph.get("schedule", "wave"),
            checkpoint=checkpoint, max_parallel=max_parallel,
        )
        return results, engine.cache_metrics


async def benchmark(engine: Orchestrator, runs: int) -> dict[str, int]:
    durations = []
    for _ in range(runs):
        started = perf_counter_ns()
        result = await engine.run(DEMO)
        if result != {"uppercase": "HELLO", "length": "5"}:
            raise ValueError("Unexpected benchmark result")
        durations.append(perf_counter_ns() - started)
    durations.sort()
    return {"runs": runs, "p50_ns": durations[(runs - 1) // 2]}


def parse_graph(source: str) -> tuple[dict, list[Task]]:
    graph = yaml.safe_load(source)
    if not isinstance(graph, dict):
        raise TypeError("Graph YAML must contain a mapping")
    tasks = [Task(
        node["id"], node["agent"], tuple(node.get("dependencies", ())),
        node.get("input", ""), node.get("timeout_seconds"),
        node.get("cache", False),
        cache_ttl_seconds=node.get("cache_ttl_seconds"),
    ) for node in graph["tasks"]]
    if "ontology" in graph:
        validate_ontology(graph["ontology"], tasks)
    return graph, tasks
