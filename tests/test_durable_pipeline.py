import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from orchestrator.domain import ArtifactPayload, ArtifactReference, LatentPayload, Task
from orchestrator.orchestration.checkpoint import (
    current_idempotency_key,
    open_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]


def test_effect_key_survives_checkpoint_reopen(tmp_path):
    path = tmp_path / "run.sqlite"
    tasks = [Task("task", "agent")]
    with open_checkpoint(path, tasks, namespace="v1") as state, state.effect_scope("task"):
        key = current_idempotency_key()
        assert key
    assert current_idempotency_key() is None
    with open_checkpoint(path, tasks, namespace="v1") as state, state.effect_scope("task"):
        assert current_idempotency_key() == key


@pytest.mark.parametrize("output", [
    ArtifactPayload((("verdict", "BLOCK"),)),
    ArtifactReference("registry", "report", "v2"),
    LatentPayload("model", b"\x00" * 4, "fallback"),
])
def test_checkpoint_restores_typed_output(tmp_path, output):
    path = tmp_path / "run.sqlite"
    tasks = [Task("task", "agent")]
    with open_checkpoint(path, tasks, namespace="v1") as state:
        state.save("task", output)
    with open_checkpoint(path, tasks, namespace="v1") as state:
        assert state.read("task") == output


def test_process_restart_recovers_repository_pipeline(tmp_path):
    workspace = tmp_path / "sample"
    command = [sys.executable, str(ROOT / "scripts/durable_repository_demo.py"), str(workspace)]
    first = subprocess.run([*command, "--interrupt"], capture_output=True, text=True, timeout=30, check=False)
    assert first.returncode == 75, first.stderr
    assert "return a + b - 1" in (workspace / "math_ops.py").read_text()
    second = subprocess.run([*command, "--resume"], capture_output=True, text=True, timeout=30, check=True)
    report = json.loads(second.stdout)
    assert report["restored"] == ["math_patch", "label_patch", "failed_test"]
    assert "+    return a + b\n" in report["verified_diff"]
    assert '+    return f"Hello, {name}"\n' in report["verified_diff"]
    assert "return a + b - 1" not in report["verified_diff"]
    with sqlite3.connect(workspace / "run.sqlite") as connection:
        attempts = connection.execute("SELECT task_id, status FROM attempts ORDER BY id").fetchall()
    interrupted = [task_id for task_id, status in attempts if status == "interrupted"]
    assert len(interrupted) == 1
    assert (interrupted[0], "succeeded") in attempts
    assert all(status in {"succeeded", "interrupted"} for _, status in attempts)


def test_checkpoint_rejects_concurrent_access_and_different_graph(tmp_path):
    path = tmp_path / "run.sqlite"
    tasks = [Task("task", "uppercase", input="hello")]
    with open_checkpoint(path, tasks, namespace="v1") as state:
        state.save("task", "")
        with pytest.raises(ValueError, match="already in use"), open_checkpoint(path, tasks, namespace="v1"):
            pytest.fail("checkpoint lock was not enforced")
    with open_checkpoint(path, tasks, namespace="v1") as state:
        assert state.read("task") == ""
    with pytest.raises(ValueError, match="different graph"), open_checkpoint(path, tasks, namespace="v2"):
        pytest.fail("changed executor namespace was accepted")


def test_yaml_cli_resumes_checkpoint(tmp_path):
    graph = tmp_path / "graph.yaml"
    graph.write_text("tasks: [{id: node, agent: uppercase, input: hello}]", encoding="utf-8")
    command = [sys.executable, "-m", "orchestrator", "run", str(graph),
               "--checkpoint", str(tmp_path / "run.sqlite"), "--max-parallel", "1", "--cache-stats"]
    for _ in range(2):
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
        assert json.loads(result.stdout) == {"node": "HELLO"}
    graph.write_text("tasks: [{id: node, agent: uppercase, input: changed}]", encoding="utf-8")
    result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 2
    assert "different graph" in result.stderr


@pytest.mark.parametrize("expression", ["a + 3", "a * b", "f(a)", "a + b\nprint(1)", "True + b"])
def test_model_repair_rejects_invalid_or_incorrect_expression(expression):
    from scripts.durable_repository_demo import repair_source

    with pytest.raises(ValueError):
        repair_source(expression)


def test_model_repair_accepts_equivalent_expression():
    from scripts.durable_repository_demo import repair_source

    assert repair_source("```python\ndef add(a, b):\n    return a + b\n```") == "def add(a, b):\n    return a + b\n"
    assert repair_source("return a + b") == "def add(a, b):\n    return a + b\n"
    assert repair_source("b + (a - 1) + 1") == "def add(a, b):\n    return b + (a - 1) + 1\n"
