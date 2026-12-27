import asyncio
import json

import httpx

from benchmarks.temporal_llm_audit import model_step


def test_failed_check_survives_model_approval_and_two_levels_of_summary(tmp_path, monkeypatch):
    records = {
        "check_00": {"configuration": "passed", "passed": 30, "runs": 30},
        "check_01": {"configuration": "failed", "passed": 0, "runs": 30},
    }
    (tmp_path / "evidence.json").write_text(
        json.dumps({"records": records, "seed": 1, "verified": True}), encoding="utf-8",
    )
    original = httpx.AsyncClient

    def response(request):
        return httpx.Response(200, json={
            "message": {"content": '{"gate": "PASS"}'}, "prompt_eval_count": 1, "eval_count": 1,
        })

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(response), **kwargs))

    async def run():
        accepted = await model_step(tmp_path, "check_00", [])
        rejected = await model_step(tmp_path, "check_01", [])
        group = await model_step(tmp_path, "review_a", [accepted, rejected])
        return await model_step(tmp_path, "lead", [group])

    assert json.loads(asyncio.run(run())) == {"gate": "FAIL", "failed": ["check_01"]}
    events = [json.loads(line) for line in (tmp_path / "llm.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(event["recommendation"], event["label"]) for event in events] == [
        ("PASS", "PASS"), ("PASS", "FAIL"), ("PASS", "FAIL"), ("PASS", "FAIL"),
    ]
