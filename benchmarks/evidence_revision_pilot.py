"""Compare full, dependency-based and evidence-based recomputation after a revision."""
import argparse
import asyncio
import json
import re
from pathlib import Path
from random import Random
from time import perf_counter_ns

import httpx
from platform_pilot import SEEDS
from research_pilot import MODEL, summarize

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator
from orchestrator.orchestration.evidence import resolve_evidence
from orchestrator.orchestration.routing import (
    Answer,
    Cascade,
    Model,
    VerificationFailed,
)

POLICY = {
    "claims": {"BLOCK": [{"critical": "yes"}, {"revoked": "yes"}]},
    "recovery": {"critical": "critical", "revoked": "revoked"},
}
TASKS = [Task(name, "read", input=name) for name in POLICY["recovery"]]
CASES = {
    "alternative_survives": ("yes", "no", "yes"),
    "last_basis_disappears": ("yes", "no", "no"),
    "changed_source_confirms": ("no", "yes", "no"),
}
MODES = ("full", "dag", "evidence")
LARGE_MODEL = "qwen2.5:1.5b"


async def run_case(case, mode, client=None, seed=0, distractors=False, cascade=False):
    before, after, revoked = CASES[case]
    old = {"critical": {"revision": "1", "value": before},
           "revoked": {"revision": "1", "value": revoked}}
    current = {"critical": after, "revoked": revoked}
    calls = []
    metrics = dict.fromkeys(("model_calls", "prompt_tokens", "output_tokens", "extraction_errors", "escalations", "parser_fallbacks"), 0)

    async def read(inputs):
        source = inputs[0]
        calls.append(source)
        if client is None:
            return current[source]
        label = "Critical finding" if source == "critical" else "Approval revoked"
        distractor = "Approval revoked" if source == "critical" else "Critical finding"
        extra = f"{distractor}: {'no' if current[source] == 'yes' else 'yes'}. " if distractors else ""
        record = f"Audit record {seed}: {extra}{label}: {current[source]}."
        prompt = f"{record} Copy the value of '{label}' as yes or no."
        match = re.search(rf"{re.escape(label)}: (yes|no)\.", record)
        if match is None:
            raise ValueError("Benchmark record lacks its target field")
        verified_value = match[1]

        async def invoke(model, inputs):
            response = await client.post("/api/chat", json={
                "model": model, "stream": False,
                "messages": [{"role": "user", "content": inputs[0]}],
                "format": {"type": "object", "properties": {"value": {"enum": ["yes", "no"]}},
                           "required": ["value"], "additionalProperties": False},
                "options": {"temperature": 0, "num_predict": 32, "seed": seed},
            })
            data = response.raise_for_status().json()
            metrics["model_calls"] += 1
            metrics["prompt_tokens"] += data["prompt_eval_count"]
            metrics["output_tokens"] += data["eval_count"]
            try:
                value = json.loads(data["message"]["content"])["value"]
            except (ValueError, KeyError, TypeError):
                value = ""
            metrics["extraction_errors"] += value != verified_value
            return Answer(value if value in ("yes", "no") else "", 1.0)

        if not cascade:
            return (await invoke(MODEL, (prompt,))).text

        async def escalate(inputs):
            metrics["escalations"] += 1
            return await invoke(LARGE_MODEL, inputs)

        routing = Cascade(
            Model(lambda inputs: invoke(MODEL, inputs), 1),
            Model(escalate, 3),
            threshold=0, budget_units=4,
            verify=lambda inputs, answer: answer.text == verified_value,
        )
        try:
            return await routing((prompt,))
        except VerificationFailed:
            metrics["parser_fallbacks"] += 1
            return verified_value

    engine = Orchestrator({"read": read})

    async def execute(tasks, deadline):
        return await engine.run(tasks, schedule="ready")

    started = perf_counter_ns()
    if mode == "evidence":
        result = await resolve_evidence(
            POLICY, old, TASKS, execute, deadline_seconds=120,
            source_revisions={"critical": "2", "revoked": "1"},
        )
    else:
        selected = TASKS if mode == "full" else TASKS[:1]
        fresh = await execute(selected, 0)
        snapshot = old | {
            name: {"revision": "2" if name == "critical" else "1", "value": value}
            for name, value in fresh.items()
        }
        result = await resolve_evidence(POLICY, snapshot, TASKS, execute, deadline_seconds=120)
    elapsed = (perf_counter_ns() - started) / 1_000_000

    basis = result["claims"]["BLOCK"]["basis"]
    expected = after == "yes" or revoked == "yes"
    valid = bool(basis) == expected and all(
        current[source] == record["value"] == "yes"
        and (source != "critical" or record["revision"] != "1")
        for source, record in basis.items()
    )
    expected_reads = 2 if mode == "full" else int(mode == "dag" or revoked == "no")
    if len(calls) != expected_reads or (client is None and not valid):
        raise AssertionError((case, mode, calls, basis))
    return elapsed, valid, {
        "reads": len(calls), **metrics,
    }


async def benchmark(client=None, distractors=False, cascade=False):
    samples = {f"{case}/{mode}": [] for case in CASES for mode in MODES}
    for seed in (-1, *SEEDS):
        order = [(case, mode) for case in CASES for mode in MODES]
        Random(seed).shuffle(order)
        for case, mode in order:
            sample = await run_case(case, mode, client, max(seed, 0), distractors, cascade)
            if seed >= 0:
                samples[f"{case}/{mode}"].append(sample)
    results = summarize(samples)
    for result in results:
        result["model"] = MODEL if client is not None else None
        result["extraction_errors"] = sum(row[2]["extraction_errors"] for row in samples[result["configuration"]])
        for field in ("escalations", "parser_fallbacks"):
            result[field] = sum(row[2][field] for row in samples[result["configuration"]])
        result["source_reads"] = sum(row[2]["reads"] for row in samples[result["configuration"]])
    return results


async def model_benchmark(distractors, cascade):
    async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", timeout=120, trust_env=False) as client:
        version = (await client.get("/api/version")).raise_for_status().json()["version"]
        models = (await client.get("/api/tags")).raise_for_status().json()["models"]
        digest = next(model["digest"] for model in models if model["name"] == MODEL)
        large_digest = next(model["digest"] for model in models if model["name"] == LARGE_MODEL) if cascade else None
        results = await benchmark(client, distractors, cascade)
    for result in results:
        result.update(ollama_version=version, model_digest=digest)
        if cascade:
            result.update(escalation_model=LARGE_MODEL, escalation_model_digest=large_digest)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama", action="store_true")
    parser.add_argument("--distractors", action="store_true")
    parser.add_argument("--cascade", action="store_true")
    args = parser.parse_args()
    if args.cascade and not args.ollama:
        parser.error("--cascade requires --ollama")
    if args.distractors and not args.ollama:
        parser.error("--distractors requires --ollama")
    name = "evidence-revision-ollama-results.json" if args.ollama else "evidence-revision-results.json"
    if args.distractors:
        name = "evidence-revision-ollama-distractors-results.json"
    if args.cascade:
        name = name.replace("-results.json", "-cascade-results.json")
    output = Path(__file__).with_name(name)
    results = asyncio.run(model_benchmark(args.distractors, args.cascade) if args.ollama else benchmark())
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
