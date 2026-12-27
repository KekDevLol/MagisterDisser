import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def benchmark(monkeypatch):
    pytest.importorskip("langgraph")
    pytest.importorskip("google.protobuf")
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import release_audit_25

    return release_audit_25


def test_release_packet_changes_one_record_and_balances_decisions(benchmark):
    rows, _ = benchmark.input_cases()
    assert len(benchmark.DAG) == 25
    for seed in range(30):
        before, after = benchmark.packet(rows, seed)
        assert len(after) == 20
        assert len({(row["source"], row["configuration"]) for row in after.values()}) == 20
        assert sum(before[name] != after[name] for name in after) == 1
        assert sum(bool(benchmark.violations(row)) for row in after.values()) == 1 - seed % 2


def test_paired_revision_controls_record_changes_and_reuses_only_equivalent_facts(benchmark):
    from paired_revision_audit import changed_packet, evidence_key

    rows, _ = benchmark.input_cases()
    before, _ = benchmark.packet(rows, 0)
    for seed in range(30):
        for count in (0, 1, 5, 10, 20):
            after = changed_packet(before, seed, count)
            assert sum(before[name] != after[name] for name in before) == count
            for name in before:
                assert (evidence_key(before[name]) == evidence_key(after[name])) == (
                    benchmark.violations(before[name]) == benchmark.violations(after[name])
                )

    name = next(iter(before))
    passed = {**before[name], "runs": 30, "exact": 30}
    failed = {**passed, "exact": 29}
    assert evidence_key(passed) == evidence_key({**passed, "runs": 31, "exact": 31})
    assert evidence_key(passed) != evidence_key(failed)
    assert evidence_key(failed) != evidence_key({**failed, "configuration": "other"})


def test_evidence_cache_preserves_group_results_and_uses_only_the_previous_revision(benchmark):
    from paired_revision_audit import RevisionSnapshot, evidence_key

    clear = json.dumps({"gate": "PASS", "reasons": []})
    a = json.dumps({"gate": "BLOCK", "reasons": ["a"]})
    b = json.dumps({"gate": "BLOCK", "reasons": ["b"]})
    key = evidence_key(None, (a, clear, b))
    assert key == evidence_key(None, (b, a, a))
    assert key != evidence_key(None, (b, clear, b))

    async def verify_snapshot():
        calls = 0
        values = {("lead_0", key): "previous"}
        previous = RevisionSnapshot(values)
        values.clear()

        async def compute():
            nonlocal calls
            calls += 1
            return "new result"

        assert await previous.get(("lead_0", key), compute) == "previous"
        assert await previous.get(("lead_1", key), compute) == "new result"
        assert await previous.get(("lead_1", key), compute) == "new result"
        assert calls == 2

    asyncio.run(verify_snapshot())


@pytest.mark.parametrize("engine", ["orchestrator", "langgraph"])
def test_audit_graph_conserves_all_20_reviewer_outputs(benchmark, engine):
    async def execute(name, parents):
        return ",".join(parents) if parents else name

    result = asyncio.run(benchmark.graph_run(engine, execute))
    assert set(result) == set(benchmark.DAG)
    assert result["release"].split(",") == list(benchmark.REVIEWERS)


def test_native_n8n_graph_schedules_agents_and_joins_every_dependency(benchmark):
    from audit25_n8n import build_workflow

    workflow = build_workflow(benchmark.DAG, "http://localhost:18765/agent")
    nodes = {item["name"]: item for item in workflow["nodes"]}
    assert {node["name"] for node in workflow["nodes"]
            if node["type"] == "n8n-nodes-base.httpRequest"} == set(benchmark.DAG)
    graph = workflow["connections"]

    def outgoing(name):
        return graph[name]["main"][0]

    for name, parents in benchmark.DAG.items():
        if not parents:
            assert {"node": name, "type": "main", "index": 0} in outgoing("Start")
            continue
        merge = "join_" + name
        assert nodes[merge]["parameters"]["numberInputs"] == len(parents)
        assert outgoing(merge) == [{"node": name, "type": "main", "index": 0}]
        assert all({"node": merge, "type": "main", "index": i} in outgoing(parent)
                   for i, parent in enumerate(parents))


@pytest.mark.skipif(not os.environ.get("RUN_LIVE_RELEASE_AUDIT"), reason="requires local Ollama and Rust ArtifactPeer")
def test_release_audit_live_cache_and_platform_parity(benchmark, tmp_path):
    target = tmp_path / "live"
    subprocess.run(
        [sys.executable, str(ROOT / "benchmarks/release_audit_25.py"), "--runs", "2", "--output", str(target)],
        check=True, timeout=180, cwd=ROOT,
    )
    results = json.loads((target / "results.json").read_text(encoding="utf-8"))
    assert all(row["exact_matches"] == 2 and row["passed"] == 1 for row in results)
    modes = {row["configuration"]: row for row in results}
    assert modes["orchestrator/revision-cache"]["cache_hits"] == 44
    assert modes["orchestrator/revision-cache"]["rust_reads"] == 2
    assert modes["orchestrator/projection"]["protobuf_bytes"] < modes["orchestrator/full"]["protobuf_bytes"]


@pytest.mark.skipif(not os.environ.get("RUN_CROSS_RELEASE_AUDIT"), reason="requires all four local platforms")
def test_release_audit_live_n8n_and_temporal(benchmark, tmp_path):
    target = tmp_path / "cross"
    subprocess.run(
        [sys.executable, str(ROOT / "benchmarks/release_audit_25.py"), "--runs", "2",
         "--output", str(target), "--config", "orchestrator/projection", "langgraph/projection",
         "n8n/projection", "temporal/projection"],
        check=True, timeout=180, cwd=ROOT,
    )
    results = json.loads((target / "results.json").read_text(encoding="utf-8"))
    assert len(results) == 4
    assert all(row["exact_matches"] == 2 and row["passed"] == 1 for row in results)
    history = json.loads((target / "temporal-history.json").read_text(encoding="utf-8"))
    assert sum("activityTaskCompletedEventAttributes" in row for row in history["events"]) == 25
