import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("arguments", [["demo"], ["run", "benchmarks/demo.yaml"]])
def test_end_to_end(arguments):
    output = subprocess.check_output(
        [sys.executable, "-m", "orchestrator", *arguments], cwd=ROOT, text=True,
    )
    assert json.loads(output) == {"length": "5", "uppercase": "HELLO"}


def test_benchmark_runs():
    output = subprocess.check_output(
        [sys.executable, "-m", "orchestrator", "bench"], cwd=ROOT, text=True,
    )
    result = json.loads(output)
    assert result["runs"] == 30
    assert result["p50_ns"] > 0


def test_yaml_routing():
    output = subprocess.check_output(
        [sys.executable, "-m", "orchestrator", "run", "benchmarks/routing.yaml"],
        cwd=ROOT, text=True,
    )
    assert json.loads(output) == {"answer": "HELLO"}


def test_cli_reports_cache_metrics_without_changing_results(tmp_path):
    graph = tmp_path / "cache.yaml"
    graph.write_text(
        "tasks:\n  - {id: first, agent: uppercase, input: hello, cache: true}\n"
        "  - {id: second, agent: uppercase, input: hello, cache: true}\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "orchestrator", "run", str(graph), "--cache-stats"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert json.loads(result.stdout) == {"first": "HELLO", "second": "HELLO"}
    assert json.loads(result.stderr) == {"hits": 1, "misses": 1, "hit_rate": 0.5}


@pytest.mark.parametrize("transport", ["messagepack", "shared_memory"])
def test_yaml_binary_transport(tmp_path, transport):
    graph = yaml.safe_load((ROOT / "benchmarks/demo.yaml").read_text("utf-8"))
    graph["transport"] = transport
    config = tmp_path / "graph.yaml"
    config.write_text(yaml.safe_dump(graph), encoding="utf-8")
    output = subprocess.check_output(
        [sys.executable, "-m", "orchestrator", "run", str(config)], cwd=ROOT, text=True,
    )
    assert json.loads(output) == {"length": "5", "uppercase": "HELLO"}


@pytest.mark.parametrize(("pattern", "answer"), [("[0-9]+", "5"), ("[A-Z]+", "HELLO")])
def test_yaml_pattern_checks_model_output(tmp_path, pattern, answer):
    graph = yaml.safe_load((ROOT / "benchmarks/routing.yaml").read_text("utf-8"))
    small = graph["models"]["small"]
    del small["confidence"]
    small["acceptance_pattern"] = pattern
    config = tmp_path / "graph.yaml"
    config.write_text(yaml.safe_dump(graph), encoding="utf-8")
    output = subprocess.check_output(
        [sys.executable, "-m", "orchestrator", "run", str(config)], cwd=ROOT, text=True,
    )
    assert json.loads(output) == {"answer": answer}


def test_yaml_routing_calls_http_model(tmp_path, monkeypatch):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers["Authorization"], payload))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"remote answer"}}]}')

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            graph = yaml.safe_load((ROOT / "benchmarks/routing.yaml").read_text("utf-8"))
            graph["models"]["large"].update(
                adapter="chat_completions",
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                model="test-model",
                api_key_env="ORCHESTRATOR_TEST_KEY",
            )
            monkeypatch.setenv("ORCHESTRATOR_TEST_KEY", "test-value")
            monkeypatch.setenv("NO_PROXY", "127.0.0.1")
            config = tmp_path / "graph.yaml"
            config.write_text(yaml.safe_dump(graph), encoding="utf-8")
            output = subprocess.check_output(
                [sys.executable, "-m", "orchestrator", "run", str(config)], cwd=ROOT, text=True,
            )
        finally:
            server.shutdown()
            thread.join()

    assert json.loads(output) == {"answer": "remote answer"}
    route, authorization, payload = calls[0]
    assert route == "/v1/chat/completions"
    assert authorization == "Bearer test-value"
    assert payload["model"] == "test-model"
    assert payload["messages"] == [{"role": "user", "content": "hello"}]
