import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from orchestrator.observability import active_run
from orchestrator.observability.otlp import otlp_tracer
from orchestrator.orchestration.runs import Runs


def test_background_run_exports_parent_and_node_to_otlp(monkeypatch):
    protobuf = pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")
    requests = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/traces"
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(protobuf.ExportTraceServiceRequest.FromString(payload))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    async def run(tracer):
        runs = Runs()
        runs.telemetry.tracer = tracer

        async def execute():
            telemetry, run_id = active_run.get()
            with telemetry.node(run_id, "example"):
                await asyncio.sleep(0)
            return {}

        submitted = runs.start(execute)
        async with asyncio.timeout(2):
            while (await runs.status(submitted["id"]))["status"] == "running":
                await asyncio.sleep(0.01)
        return submitted["id"]

    with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as server:
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", f"http://127.0.0.1:{server.server_port}/v1/traces")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_TIMEOUT", "2")
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with otlp_tracer() as tracer:
                run_id = asyncio.run(run(tracer))
        finally:
            server.shutdown()
            thread.join()

    spans = {span.name: span for request in requests for resource in request.resource_spans
             for scope in resource.scope_spans for span in scope.spans}
    assert set(spans) == {"dag.run", "dag.node"}
    assert spans["dag.node"].parent_span_id == spans["dag.run"].span_id
    assert spans["dag.node"].trace_id == spans["dag.run"].trace_id
    attributes = {item.key: item.value.string_value for item in spans["dag.node"].attributes}
    assert attributes == {
        "orchestrator.run.id": run_id, "orchestrator.task.id": "example", "orchestrator.outcome": "succeeded",
    }
