"""Live LLM audit of real benchmark aggregates from this repository."""

import json
from pathlib import Path
from random import Random
from time import perf_counter_ns

WORKERS = tuple(f"check_{i:02}" for i in range(11))
GROUPS = (WORKERS[:4], WORKERS[4:8], WORKERS[8:])
COORDINATORS = ("review_a", "review_b", "review_c")
NODES = {name: () for name in WORKERS} | dict(zip(COORDINATORS, GROUPS, strict=True)) | {
    "lead": COORDINATORS,
}
SMALL = "qwen2.5:0.5b"
LARGE = "qwen2.5:1.5b"
BASE_URL = "http://127.0.0.1:11434"


def packet(seed):
    directory = Path(__file__).parent
    sources = (
        "evidence-revision-ollama-results.json",
        "evidence-revision-ollama-distractors-cascade-results.json",
    )
    records = [
        {"file": file, "configuration": row["configuration"], "passed": row["exact_matches"], "runs": row["runs"]}
        for file in sources
        for row in json.loads((directory / file).read_text(encoding="utf-8"))
    ]
    rng = Random(seed)
    passing = [row for row in records if row["passed"] == row["runs"]]
    failing = [row for row in records if row["passed"] != row["runs"]]
    selected = rng.sample(passing, 11 if seed % 2 == 0 else 9)
    if seed % 2 == 1:
        selected.extend(rng.sample(failing, 2))
    rng.shuffle(selected)
    return dict(zip(WORKERS, selected, strict=True))


def expected_labels(records):
    labels = {name: "PASS" if row["passed"] == row["runs"] else "FAIL" for name, row in records.items()}
    for name, dependencies in NODES.items():
        if dependencies:
            labels[name] = "PASS" if all(labels[dep] == "PASS" for dep in dependencies) else "FAIL"
    return labels


def gate_result(name, row, values):
    """Carry the IDs of failed source checks through each join."""
    if row is not None:
        failed = [] if row["passed"] == row["runs"] else [name]
    else:
        failed = [item for value in values for item in json.loads(value)["failed"]]
    return {"gate": "FAIL" if failed else "PASS", "failed": failed}


async def model_step(root, name, values):
    import httpx

    evidence = json.loads((root / "evidence.json").read_text(encoding="utf-8"))
    verified = evidence.get("verified", False)
    row = evidence["records"].get(name)
    decision = gate_result(name, row, values) if verified else None
    if row is not None:
        prompt = (
            f"Benchmark {row['configuration']}: {row['passed']} correct out of {row['runs']} runs. "
            "Quality gate requires every run to be correct. "
            "Return PASS if the two counts are equal. Otherwise return FAIL."
        )
        model = SMALL
    else:
        if verified:
            values = [json.loads(value)["gate"] for value in values]
        prompt = (
            f"Review these subordinate quality-gate findings: {', '.join(values)}. "
            "Return PASS only if every finding is PASS. Any FAIL or UNKNOWN requires FAIL."
        )
        model = LARGE
    seed = evidence["seed"]
    started = perf_counter_ns()
    async with httpx.AsyncClient(base_url=BASE_URL, timeout=30, trust_env=False) as client:
        response = await client.post("/api/chat", json={
            "model": model, "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "format": {"type": "object", "properties": {"gate": {"type": "string", "enum": ["PASS", "FAIL"]}},
                       "required": ["gate"], "additionalProperties": False},
            "options": {"temperature": 0, "num_predict": 28, "seed": seed},
        })
        data = response.raise_for_status().json()
    finished = perf_counter_ns()
    try:
        label = json.loads(data["message"]["content"])["gate"]
    except (ValueError, KeyError, TypeError):
        label = "UNKNOWN"
    if label not in ("PASS", "FAIL"):
        label = "UNKNOWN"
    recommendation = label
    if decision is not None:
        label = decision["gate"]
    with (root / "llm.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps({
            "node": name, "model": model, "label": label, "recommendation": recommendation, "started_ns": started, "finished_ns": finished,
            "prompt_tokens": data["prompt_eval_count"], "output_tokens": data["eval_count"],
        }) + "\n")
    return json.dumps(decision) if decision is not None else label
