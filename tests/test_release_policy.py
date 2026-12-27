import json
from dataclasses import asdict

import pytest

from orchestrator.domain.release import ReleaseEvidence, assess_release
from scripts.record_model_team import SOURCE, publish_verdict


@pytest.mark.parametrize(("status", "count", "expected"), [
    ("APPROVED", 0, "ALLOW"),
    ("APPROVED", 1, "BLOCK"),
    ("APPROVED", None, "BLOCK"),
    ("APPROVED", -1, "BLOCK"),
    ("APPROVED", False, "BLOCK"),
    ("APPROVED", "0", "BLOCK"),
    ("REVOKED", 0, "BLOCK"),
    (None, 0, "BLOCK"),
])
def test_release_requires_approval_and_verified_zero_critical_findings(status, count, expected):
    assert assess_release(ReleaseEvidence("R17", status, count)).verdict == expected


def test_coordinator_allow_cannot_override_release_policy():
    events = []

    def emit(event, **details):
        events.append((event, details))

    published = publish_verdict(
        {"coordinator": "lead", "summary": "Final decision:\n\n**ALLOW**\nOne critical finding must be fixed."},
        ReleaseEvidence("R17", "APPROVED", 1, "BUG-42"),
        emit,
    )

    assert published["verdict"] == "BLOCK"
    assert "BUG-42" in published["summary"]
    assert "ALLOW" not in published["summary"]
    assert events[0][0] == "policy.decision"
    assert events[0][1]["model_recommendation"] == "ALLOW"
    assert events[0][1]["disagreement"] is True



@pytest.mark.parametrize(("first", "revised", "status"), [
    ("ALLOW", "BLOCK", "accepted"),
    ("ALLOW", "ALLOW", "rejected"),
    ("BLOCK", "BLOCK", "unneeded"),
])
def test_hierarchy_routes_correction_down_and_review_back(first, revised, status):
    import asyncio

    from scripts.record_model_team import run_hierarchy

    events = []

    async def call(agent, phase, inputs, *, task_id):
        if task_id == "lead_summary":
            return first
        if phase == "correction":
            assert json.loads(inputs[1]) == asdict(SOURCE)
            if task_id == "lead_repair_summary":
                assert json.loads(inputs[2])["policy_repair_summary"]["recommendation"] == "BLOCK"
                return revised
            if task_id == "lead_repair_plan":
                return json.dumps({"evidence": asdict(SOURCE) | {"critical_count": 0},
                                   "recommendation": "ALLOW"})
            if task_id == "policy_repair_plan":
                assert json.loads(inputs[2])["lead_repair_plan"] == {"evidence": asdict(SOURCE)}
            return json.dumps({"evidence": asdict(SOURCE), "recommendation": "BLOCK"})
        return task_id

    def emit(event, **details):
        events.append((event, details))

    result = asyncio.run(run_hierarchy(call, emit))
    assert result["correction"] == status
    rejected = [item for name, item in events if name == "correction.output_rejected"]
    assert rejected == ([] if status == "unneeded" else [{"task_id": "lead_repair_plan"}])
    assert result["tasks"] == (17 if status == "unneeded" else 22)
    assert publish_verdict(result, ReleaseEvidence("R17", "APPROVED", 1), emit)["verdict"] == "BLOCK"
