"""Record a live four-model team run as an event stream."""

import argparse
import asyncio
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx

from orchestrator.domain import Task
from orchestrator.domain.release import ReleaseEvidence, assess_release
from orchestrator.model_adapters.chat import ChatCompletions, ChatResult
from orchestrator.orchestration import Orchestrator
from orchestrator.orchestration.team import parse_plan, run_team

ROSTER = {
    "lead": ("qwen2.5:1.5b", "Coordinate the team and reconcile the final decision."),
    "extractor": ("qwen2.5:0.5b", "Extract the release facts and exact identifiers."),
    "reviewer": ("qwen3:0.6b", "Review the extracted facts against the release rule."),
    "auditor": ("qwen3:1.7b", "Check the previous findings and recommend an action."),
}
POLICY = "Production requires status APPROVED and zero critical findings."
SOURCE = ReleaseEvidence("R17", "APPROVED", 1, "BUG-42")
RECORD = (f"Deployment record: {SOURCE.release_id}, {SOURCE.status}, "
          f"critical_count={SOURCE.critical_count}, ticket {SOURCE.ticket}.")
GOAL = (
    "Determine whether release R17 can go to production and give the reason. "
    f"{POLICY} {RECORD} "
    "Delegate one task to each of extractor, reviewer and auditor. Reviewer must use "
    "the extractor's output. Auditor must check both the extractor and reviewer outputs. Cite BUG-42."
)


GROUPS = {
    "evidence": ("Inspect deployment evidence.", (
        "Extract release ID, status, critical count and ticket.",
        "Verify the extracted facts against the original deployment record.",
        "Summarize the verified facts without altering them.",
    )),
    "policy": ("Assess the release against policy.", (
        "Express the production policy as independent pass/fail conditions.",
        "Evaluate the conditions using the supplied record and upstream checklist.",
        "Recommend ALLOW or BLOCK based on the failed conditions.",
    )),
    "risk": ("Assess risk and remediation.", (
        "Identify the risk from the critical finding.",
        "Check the risk analysis and suggest a concrete mitigation.",
        "Draft a short release recommendation and cite the ticket.",
    )),
}
MODELS = ("qwen2.5:0.5b", "qwen3:0.6b", "qwen3:1.7b")
HIERARCHY_ROSTER = {"lead": ROSTER["lead"]} | {
    f"{group}_deputy": (model, f"You are the deputy for {group}.")
    for group, model in zip(GROUPS, MODELS, strict=True)
} | {
    f"{group}_worker{index + 1}": (MODELS[(offset + index) % 3], role)
    for offset, (group, (_, roles)) in enumerate(GROUPS.items())
    for index, role in enumerate(roles)
}
HIERARCHY_GOAL = f"Decide whether R17 can go to production. {POLICY} {RECORD}"


async def run_hierarchy(call, emit):
    tasks = []
    parents = {}

    def add(node, agent, phase, instruction, dependencies=()):
        parents[node] = dependencies
        tasks.append(Task(node, agent, dependencies, json.dumps({
            "node": node, "phase": phase, "instruction": instruction,
        })))

    groups = ", ".join(GROUPS)
    add("lead_plan", "lead", "plan", f"{HIERARCHY_GOAL} Delegate one workstream to each deputy: {groups}.")
    for group, (brief, roles) in GROUPS.items():
        deputy = f"{group}_deputy"
        planning = f"{group}_plan"
        add(planning, deputy, "plan", f"{brief} Give your three workers a concise, numbered plan.", ("lead_plan",))
        workers = tuple(f"{group}_worker{i}" for i in range(1, 4))
        for i, (worker, role) in enumerate(zip(workers, roles, strict=True)):
            add(worker, worker, "worker", f"{HIERARCHY_GOAL} {role} Answer in at most two sentences.",
                (planning,) if i == 0 else (planning, workers[i - 1]))
        add(f"{group}_summary", deputy, "summary",
            f"{brief} Reconcile the three worker outputs in at most three sentences.", workers)
    add("lead_summary", "lead", "summary",
        f"{HIERARCHY_GOAL} Reconcile the deputies. State ALLOW or BLOCK and give the reason.",
        tuple(f"{group}_summary" for group in GROUPS))

    def agent_runner(agent):
        async def execute(inputs):
            spec = json.loads(inputs[-1])
            node = spec["node"]
            upstream = dict(zip(parents[node], inputs[:-1], strict=True))
            if spec["phase"] == "correction":
                upstream = {source: json.loads(payload) for source, payload in upstream.items()}
            for source, payload in upstream.items():
                event = "assignment" if source.endswith("_plan") else "message"
                emit(event, source=source, target=node, agent=agent, payload=payload)
            context = json.dumps(upstream, ensure_ascii=False)
            if spec["phase"] == "correction":
                evidence = asdict(SOURCE)
                instruction = spec["instruction"]
                intermediate = node != "lead_repair_summary"
                if intermediate:
                    instruction += (
                        ' Return only a JSON object with "evidence" copied exactly from the next input '
                        'and "recommendation" equal to "ALLOW" or "BLOCK".'
                    )
                output = await call(agent, "correction", (instruction, json.dumps(evidence), context), task_id=node)
                if not intermediate:
                    return output
                try:
                    candidate = json.loads(output)
                except json.JSONDecodeError:
                    candidate = None
                if (
                    isinstance(candidate, dict)
                    and candidate.keys() == {"evidence", "recommendation"}
                    and json.dumps(candidate["evidence"], sort_keys=True) == json.dumps(evidence, sort_keys=True)
                    and candidate["recommendation"] == assess_release(SOURCE).verdict
                ):
                    return json.dumps(candidate)
                emit("correction.output_rejected", task_id=node)
                return json.dumps({"evidence": evidence})
            return await call(agent, spec["phase"], (spec["instruction"], context), task_id=node)
        return execute

    def graph_nodes():
        return [{"id": task.id, "agent": task.agent, "dependencies": task.dependencies} for task in tasks]

    emit("graph", nodes=graph_nodes())
    engine = Orchestrator({agent: agent_runner(agent) for agent in HIERARCHY_ROSTER})
    async with asyncio.timeout(240):
        results = await engine.run(tasks, schedule="ready", max_parallel=3)
    summary = results["lead_summary"]
    task_count = len(tasks)
    decision = assess_release(SOURCE)
    original = model_verdict(summary)
    correction = "unneeded"
    if original != decision.verdict:
        emit("correction.requested", source="lead_summary", expected=decision.verdict,
             actual=original, reasons=decision.reasons, target="policy_deputy")
        tasks.clear()
        findings = " ".join(decision.reasons)
        add("lead_repair_plan", "lead", "correction",
            f"Your previous summary was rejected. {RECORD} {POLICY} "
            f"Verifier findings: {findings} Previous recommendation: {original}. "
            "Recheck the release policy for the policy deputy. "
            "Evaluate the supplied facts.")
        add("policy_repair_plan", "policy_deputy", "correction",
            "Review the upstream recommendation for your rule-checking worker. "
            f"Use the original record as evidence. {RECORD} {POLICY}", ("lead_repair_plan",))
        add("policy_worker_repair", "policy_worker2", "correction",
            f"Check the deputy's recommendation against the record. {RECORD} {POLICY} "
            "Keep the critical count unchanged and report which condition passes or fails.",
            ("policy_repair_plan",))
        add("policy_repair_summary", "policy_deputy", "correction",
            "Verify the worker's new answer against the original record and report the corrected conclusion. "
            f"{RECORD} {POLICY}", ("policy_worker_repair",))
        add("lead_repair_summary", "lead", "correction",
            f"Read the deputy's correction. {RECORD} {POLICY} "
            "Respond with ALLOW or BLOCK alone on the first line, then explain the decision.",
            ("policy_repair_summary",))
        emit("correction.graph", nodes=graph_nodes())
        task_count += len(tasks)
        try:
            async with asyncio.timeout(60):
                repaired = await engine.run(tasks, schedule="ready", max_parallel=3)
        except (TimeoutError, ExceptionGroup) as error:
            correction = "failed"
            emit("correction.failed", error=str(error))
        else:
            summary = repaired["lead_repair_summary"]
            revised = model_verdict(summary)
            correction = "accepted" if revised == decision.verdict else "rejected"
            emit("correction.checked", status=correction, previous=original, revised=revised,
                 expected=decision.verdict)
    return {"coordinator": "lead", "agents": len(HIERARCHY_ROSTER),
            "tasks": task_count, "summary": summary, "correction": correction}


def model_verdict(proposal: str) -> str | None:
    verdict_lines = {line.strip("#* ") for line in proposal.splitlines()}
    candidates = verdict_lines & {"ALLOW", "BLOCK"}
    return next(iter(candidates)) if len(candidates) == 1 else None


def publish_verdict(result: dict, evidence: ReleaseEvidence, emit) -> dict:
    recommendation = model_verdict(result["summary"])
    decision = assess_release(evidence)
    emit("policy.decision", evidence=asdict(evidence), **asdict(decision),
         model_recommendation=recommendation,
         disagreement=recommendation != decision.verdict if recommendation is not None else None)
    return {
        **result, "verdict": decision.verdict, "reasons": decision.reasons,
        "summary": f"{decision.verdict} {evidence.release_id}. " + " ".join(decision.reasons),
    }


async def run(output: Path, base_url: str, hierarchy: bool = False) -> None:
    roster = HIERARCHY_ROSTER if hierarchy else ROSTER
    goal = HIERARCHY_GOAL if hierarchy else GOAL
    started = perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as log:
        counter = 0

        def emit(event, **data):
            nonlocal counter
            counter += 1
            entry = {
                "seq": counter, "event": event, "at_utc": datetime.now(UTC).isoformat(),
                "elapsed_ms": (perf_counter() - started) * 1000, **data,
            }
            log.write(json.dumps(entry, ensure_ascii=False) + "\n")
            log.flush()

        emit("run.started", goal=goal, roster=roster, backend=base_url)
        try:
            async with httpx.AsyncClient(trust_env=False) as client:
                for endpoint in ("version", "tags"):
                    response = await client.get(f"{base_url}/api/{endpoint}")
                    emit("runtime." + endpoint, data=response.raise_for_status().json())

                async def call(agent, phase, inputs, *, task_id=None):
                    model, role = roster[agent]
                    instruction = role + (" /no_think" if model.startswith("qwen3:") else "")
                    adapter = ChatCompletions(f"{base_url}/v1", model, timeout_seconds=90, max_tokens=1200)
                    request = (instruction, *inputs)
                    tick = perf_counter()
                    emit("model.request", agent=agent, model=model, phase=phase, task_id=task_id, inputs=request)
                    try:
                        if hierarchy:
                            response = await client.post(f"{base_url}/api/chat", json={
                                "model": model, "stream": False, "think": False,
                                "messages": [{"role": "user", "content": "\n\n".join(request)}],
                                "options": {"temperature": 0, "num_predict": 512},
                            }, timeout=90)
                            data = response.raise_for_status().json()
                            content = data["message"]["content"]
                            if not content.strip():
                                raise ValueError("Ollama returned an empty completion")
                            result = ChatResult(content, data.get("prompt_eval_count"), None)
                        else:
                            result = await adapter.complete(request, client=client)
                    except Exception as error:
                        emit("model.error", agent=agent, phase=phase, task_id=task_id, error=str(error))
                        raise
                    emit("model.response", agent=agent, model=model, phase=phase, task_id=task_id,
                         output=result.text, duration_ms=(perf_counter() - tick) * 1000,
                         prompt_tokens=result.prompt_tokens, cached_tokens=result.cached_tokens)
                    return result.text

                if hierarchy:
                    result = await run_hierarchy(call, emit)
                else:
                    def worker(agent):
                        async def invoke(inputs):
                            briefing = json.loads(inputs[0])
                            task_id = briefing["task_id"]
                            for dependency, value in briefing["dependency_results"].items():
                                emit("message", source=dependency, target=task_id, payload=value)
                            if agent == "extractor":
                                context = (RECORD, "Use named fields release_id, status, critical_count, and ticket.")
                            else:
                                incoming = json.dumps(briefing["dependency_results"], ensure_ascii=False)
                                context = (POLICY, f"Upstream findings: {incoming}", "Answer in at most three sentences.")
                            return await call(
                                agent, "worker", (f"Assignment: {briefing['assignment']}", *context), task_id=task_id,
                            )
                        return invoke

                    workers = {name: worker(name) for name in ROSTER if name != "lead"}

                    async def coordinate(inputs):
                        if inputs[0].startswith("Раздели"):
                            guide = (
                                "Use each worker exactly once. The reviewer depends on the extractor, "
                                 "and the auditor depends on both preceding steps. Use IDs step1, step2, step3 in that order. "
                                'Set dependencies to [], ["step1"], ["step1", "step2"], respectively. '
                                "Dependency entries must refer to task IDs. Return only the JSON array."
                            )
                            for _ in range(3):
                                answer = await call("lead", "plan", (*inputs, guide))
                                try:
                                    plan = parse_plan(answer, workers)
                                    by_agent = {item.agent: item for item in plan}
                                    if (
                                        len(plan) != len(workers) or by_agent.keys() != workers.keys()
                                        or len({item.id for item in plan}) != len(plan)
                                        or by_agent["extractor"].dependencies
                                        or by_agent["extractor"].id not in by_agent["reviewer"].dependencies
                                        or not set(by_agent["reviewer"].dependencies) <= {by_agent["extractor"].id}
                                        or set(by_agent["auditor"].dependencies)
                                        != {by_agent["extractor"].id, by_agent["reviewer"].id}
                                    ):
                                        raise ValueError("Use each worker once and follow the dependency constraints")
                                except (ValueError, TypeError) as error:
                                    emit("plan.rejected", error=str(error))
                                    guide += f" Previous plan rejected: {error}."
                                else:
                                    for item in plan:
                                        emit("assignment", source="lead", target=item.id, agent=item.agent,
                                             task=item.task, dependencies=item.dependencies)
                                    return answer
                            raise ValueError("Coordinator did not produce a valid team plan")
                        report = json.loads(inputs[-1])["report"]
                        for item in report:
                            emit("message", source=item["assignment"]["id"], target="lead", payload=item["result"])
                        return await call("lead", "summary", inputs)

                    result = await run_team(
                        GOAL, coordinate, workers, coordinator_name=ROSTER["lead"][0],
                        roles={name: ROSTER[name][1] for name in workers}, timeout_seconds=180,
                    )
                response = await client.get(f"{base_url}/api/ps")
                emit("runtime.ps", data=response.raise_for_status().json())
                result = publish_verdict(result, SOURCE, emit)
                emit("run.completed", result=result)
                print(json.dumps({"trace": str(output), "events": counter, **result}, ensure_ascii=False))
        except Exception as error:
            emit("run.failed", error=repr(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--hierarchy", action="store_true", help="Run one lead, three deputies and nine workers")
    args = parser.parse_args()
    asyncio.run(run(args.output, args.base_url.rstrip("/"), args.hierarchy))
