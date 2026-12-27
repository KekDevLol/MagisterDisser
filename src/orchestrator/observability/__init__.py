"""Observability layer for execution telemetry."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer

logger = logging.getLogger(__name__)


class NodeSpan:
    def __init__(self) -> None:
        self.outcome = "succeeded"


class ExecutionTelemetry:
    def __init__(self, tracer: Tracer | None = None) -> None:
        self.tracer = tracer
        self._nodes: Counter[str] = Counter()
        self._seconds = 0.0
        self._cache_hits = 0
        self._cache_misses = 0

    @contextmanager
    def node(self, run_id: str, task_id: str) -> Iterator[NodeSpan]:
        with self._span("dag.node", run_id, task_id=task_id) as span:
            yield span

    def run(self, run_id: str) -> AbstractContextManager[NodeSpan | None]:
        return self._span("dag.run", run_id) if self.tracer is not None else nullcontext()

    @contextmanager
    def _span(self, name: str, run_id: str, *, task_id: str | None = None) -> Iterator[NodeSpan]:
        attributes = {"orchestrator.run.id": run_id}
        if task_id is not None:
            attributes["orchestrator.task.id"] = task_id
        context = self.tracer.start_as_current_span(
            name, attributes=attributes, record_exception=False, set_status_on_exception=False,
        ) if self.tracer is not None else nullcontext()
        with context as trace_span:
            span = NodeSpan()
            try:
                with self._measure_node(run_id, task_id, span):
                    yield span
            finally:
                if trace_span is not None:
                    trace_span.set_attribute("orchestrator.outcome", span.outcome)
                    if span.outcome in {"failed", "timed_out"}:
                        from opentelemetry.trace import StatusCode

                        trace_span.set_status(StatusCode.ERROR)

    @contextmanager
    def _measure_node(self, run_id: str, task_id: str | None, span: NodeSpan) -> Iterator[None]:
        started = perf_counter()
        try:
            yield
        except asyncio.CancelledError:
            span.outcome = "cancelled"
            raise
        except TimeoutError:
            span.outcome = "timed_out"
            raise
        except Exception:
            span.outcome = "failed"
            raise
        finally:
            if task_id is not None:
                elapsed = perf_counter() - started
                self._nodes[span.outcome] += 1
                self._seconds += elapsed
                logger.info(json.dumps({
                    "event": "dag.node.finished", "run_id": run_id, "task_id": task_id,
                    "outcome": span.outcome, "duration_seconds": elapsed,
                }))

    def record_cache(self, hits: int, misses: int) -> None:
        self._cache_hits += hits
        self._cache_misses += misses

    async def prometheus(self) -> str:
        outcomes = ("succeeded", "restored", "failed", "timed_out", "cancelled")
        lines = ["# TYPE orchestrator_nodes_total counter"]
        lines.extend(f'orchestrator_nodes_total{{outcome="{key}"}} {self._nodes[key]}' for key in outcomes)
        lines.extend((
            "# TYPE orchestrator_node_duration_seconds summary",
            f"orchestrator_node_duration_seconds_count {sum(self._nodes.values())}",
            f"orchestrator_node_duration_seconds_sum {self._seconds}",
            "# TYPE orchestrator_cache_accesses_total counter",
            f'orchestrator_cache_accesses_total{{outcome="hit"}} {self._cache_hits}',
            f'orchestrator_cache_accesses_total{{outcome="miss"}} {self._cache_misses}',
        ))
        return "\n".join(lines) + "\n"


active_run: ContextVar[tuple[ExecutionTelemetry, str] | None] = ContextVar("active_run", default=None)
