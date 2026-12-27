"""Resolve claims from submitted source revisions and configured recovery DAGs."""

import asyncio
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import asdict
from functools import cache
from uuid import uuid4

from orchestrator.domain import Task
from orchestrator.domain.evidence import Evidence, parse_claims, parse_snapshot
from orchestrator.orchestration.evidence_risk import (
    choose_risk_round,
    parse_risk_probes,
)
from orchestrator.orchestration.evidence_selection import select_witnesses

_MAX_JOINT_STATES = 4096


async def resolve_evidence(
    policy: object, snapshot: object, tasks: Sequence[Task],
    execute: Callable[[list[Task], float], Awaitable[dict[str, str]]],
    *, deadline_seconds: float, preview: bool = False,
    source_revisions: dict[str, str] | None = None,
    strategy: object = None,
) -> dict:
    if type(deadline_seconds) not in (int, float) or not 0 < deadline_seconds <= 300:
        raise ValueError("Deadline must be between 0 and 300 seconds")
    if type(preview) is not bool:
        raise TypeError("Preview must be a boolean")
    if not isinstance(policy, dict):
        raise TypeError("Scenario has no evidence policy")
    mode = policy.get("strategy", "current") if strategy is None else strategy
    if mode not in ("current", "independent", "joint-static", "joint", "risk-aware"):
        raise ValueError("Evidence strategy must be current, independent, joint-static, joint or risk-aware")
    claims = parse_claims(policy.get("claims"))
    records = parse_snapshot(snapshot)
    invalidated = {}
    previous = {}
    if source_revisions is not None:
        if not isinstance(source_revisions, dict) or any(
            not isinstance(source, str) or not source.strip()
            or not isinstance(revision, str) or not revision.strip()
            for source, revision in source_revisions.items()
        ):
            raise ValueError("Source revisions must map source IDs to nonempty revisions")
        previous = {claim.id: claim.basis(records) for claim in claims} if preview else {}
        for source, revision in source_revisions.items():
            record = records.get(source)
            if record is not None and record.revision != revision:
                invalidated[source] = {"previous": record.revision, "observed": revision}
                del records[source]
    recovery = policy.get("recovery", {})
    by_id = {task.id: task for task in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("Duplicate task ID")
    if not isinstance(recovery, dict) or any(
        not isinstance(source, str) or not source.strip() or not isinstance(task, str) or task not in by_id
        for source, task in recovery.items()
    ):
        raise ValueError("Evidence recovery must map sources to existing task IDs")
    costs = policy.get("check_costs", {})
    if not isinstance(costs, dict) or any(
        task not in by_id or type(price) is not int or price < 1 for task, price in costs.items()
    ):
        raise ValueError("Evidence check costs must map task IDs to positive integers")
    probes = parse_risk_probes(policy.get("risk_probes", {}), recovery) if mode == "risk-aware" else {}

    initial = {claim.id: claim.basis(records) for claim in claims}
    selected: dict[str, None] = {}
    needed: set[str] = set()
    attempts = []
    revision = None
    status = "unneeded"
    loop = asyncio.get_running_loop()
    deadline = loop.time() + deadline_seconds

    @cache
    def closure(sources: tuple[str, ...]) -> frozenset[str]:
        branch: set[str] = set()
        pending = [recovery[source] for source in sources]
        while pending:
            task_id = pending.pop()
            if task_id not in by_id:
                raise ValueError(f"Unknown dependency: {task_id}")
            if task_id not in branch:
                branch.add(task_id)
                pending.extend(by_id[task_id].dependencies)
        return frozenset(branch)

    def rank(sources: tuple[str, ...]) -> int:
        return len(closure(sources))

    def cost(branch: Collection[str]) -> int:
        return sum(costs.get(task, 1) for task in branch)

    def independent(snapshot: dict[str, Evidence]) -> dict[str, tuple[str, ...]]:
        return {claim.id: claim.recovery(snapshot, recovery.keys(), lambda sources: cost(closure(sources)))
                for claim in claims}

    def plan_cost(plan: dict[str, tuple[str, ...]]) -> int:
        return cost(closure(tuple(dict.fromkeys(source for group in plan.values() for source in group))))

    def recovery_by_claim() -> tuple[dict[str, tuple[str, ...]], dict]:
        if mode == "current":
            return {claim.id: claim.recovery(records, recovery.keys(), rank) for claim in claims}, {}
        if mode == "risk-aware" and not attempts:
            candidates = {claim.id: claim.recovery_options(records, recovery.keys()) for claim in claims}
            selection, details = choose_risk_round(records, candidates, recovery, probes, independent, plan_cost)
            return {claim.id: selection.get(claim.id, ()) for claim in claims}, {
                "planner": {"strategy": mode, "cost": plan_cost(selection), "risk": details},
            }
        result = select_witnesses(
            {claim.id: claim.recovery_options(records, recovery.keys()) for claim in claims},
            recovery, closure, cost, joint=mode in ("joint-static", "joint"), staged=mode == "joint",
            max_states=_MAX_JOINT_STATES,
        )
        return {claim.id: result.sources.get(claim.id, ()) for claim in claims}, {
            "planner": {"strategy": mode, "cost": result.cost, "states": result.states,
                        "optimal": result.optimal, "compatible": result.compatible,
                        **({"probe": result.probe} if result.probe is not None else {})},
        }

    planned_sources, planner = recovery_by_claim()
    while sources := dict.fromkeys(source for group in planned_sources.values() for source in group):
        selected.update(sources)
        branch = closure(tuple(sources))
        needed.update(branch)
        planned = [task for task in tasks if task.id in branch]
        attempt = {"sources": list(sources), "tasks": [task.id for task in planned], **planner}
        attempts.append(attempt)
        if preview:
            status = attempt["status"] = "planned"
            break

        started = loop.time()
        try:
            async with asyncio.timeout_at(deadline):
                if started >= deadline:
                    raise TimeoutError
                results = await execute(planned, deadline)
        except TimeoutError:
            status = attempt["status"] = "deadline_exceeded"
            break
        else:
            revision = uuid4().hex
            for source in sources:
                records[source] = Evidence(revision, results[recovery[source]])
            status = attempt["status"] = "completed"
            attempt["revision"] = revision
        finally:
            attempt["elapsed_ms"] = (loop.time() - started) * 1000
        planned_sources, planner = recovery_by_claim()

    report = {}
    for claim in claims:
        basis = claim.basis(records)
        report[claim.id] = {
            "status": "retained" if initial[claim.id] else "restored" if basis else "unconfirmed",
            "basis": {atom.source: asdict(records[atom.source]) for atom in basis},
        }

    revision_impact = {}
    if preview and source_revisions is not None:
        revision_impact = {"revision_impact": {
            claim.id: {
                "previous_basis": [atom.source for atom in previous[claim.id]],
                "current_basis": [atom.source for atom in initial[claim.id]],
                "invalidated_basis": [atom.source for atom in previous[claim.id] if atom.source in invalidated],
                "recheck_sources": list(planned_sources[claim.id]),
            }
            for claim in claims
        }}

    return {
        "claims": report,
        "trace": {
            "attempts": attempts,
            **revision_impact,
            **({"invalidated": invalidated} if source_revisions is not None else {}),
            "claims": {
                claim.id: [
                    {atom.source: atom.status(records) for atom in rule}
                    for rule in claim.alternatives
                ]
                for claim in claims
            },
        },
        "recovery": {
            "status": status,
            "sources": list(selected),
            "tasks": [task.id for task in tasks if task.id in needed],
            "revision": revision,
        },
    }
