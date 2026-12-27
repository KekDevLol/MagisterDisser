import asyncio
import functools
import json
import logging
from http.server import ThreadingHTTPServer
from threading import Thread

import httpx

from orchestrator.web import ROLES, ConsoleHandler, TeamConsole


def test_background_graph_http_lifecycle(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="orchestrator.observability")
    run_id = asyncio.run(_exercise_background_graph_http_lifecycle(monkeypatch))
    events = [json.loads(record.message) for record in caplog.records
              if record.name == "orchestrator.observability"]
    assert events
    assert all(event["run_id"] == run_id and event["outcome"] == "succeeded" for event in events)


async def _exercise_background_graph_http_lifecycle(monkeypatch):
    console = TeamConsole(ROLES, "http://localhost/v1", None, None)
    run_graph = console._run_scenario_graph
    started = asyncio.Event()

    async def execute(scenario):
        if started.is_set():
            return await run_graph(scenario)
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(console, "_run_scenario_graph", execute)
    handler = functools.partial(ConsoleHandler, console=console, loop=asyncio.get_running_loop())
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as client:
                response = await client.post("/api/runs", json={"scenario": "demo"})
                assert response.status_code == 202
                url = f'/api/runs/{response.json()["id"]}'
                await asyncio.wait_for(started.wait(), timeout=2)
                assert (await client.get(url)).json()["status"] == "running"
                assert (await client.delete(url)).json()["status"] in {"cancelling", "cancelled"}
                assert (await client.delete(url)).json()["status"] == "cancelled"
                assert (await client.get("/api/runs/" + "0" * 32)).status_code == 404

                response = await client.post("/api/runs", json={"scenario": "demo"})
                url = f'/api/runs/{response.json()["id"]}'
                async with asyncio.timeout(2):
                    while (result := (await client.get(url)).json())["status"] == "running":
                        await asyncio.sleep(0.01)
                assert result["status"] == "succeeded"
                assert result["result"]["results"]
                metrics = (await client.get("/metrics")).raise_for_status().text
                count = len(result["result"]["results"])
                assert f'orchestrator_nodes_total{{outcome="succeeded"}} {count}\n' in metrics
                assert f"orchestrator_node_duration_seconds_count {count}\n" in metrics
                return result["id"]
        finally:
            await asyncio.to_thread(server.shutdown)
            thread.join()


def test_registered_graph_runs_in_console_and_reports_cache(tmp_path):
    graph = tmp_path / "cache.yaml"
    graph.write_text(
        'evidence:\n  claims: {approved: [{review: "YES"}]}\n'
        "tasks:\n"
        "  - {id: first, agent: uppercase, input: hello, cache: true}\n"
        "  - {id: second, agent: uppercase, input: hello, cache: true}\n",
        encoding="utf-8",
    )
    console = TeamConsole(ROLES, "http://127.0.0.1:11434/v1", None, None, (graph,))
    handler = functools.partial(ConsoleHandler, console=console)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}", trust_env=False) as client:
                manifest = client.get("/api/team").raise_for_status().json()
                assert manifest["graphs"] == [{"id": "0", "name": "cache.yaml"}]
                result = client.post("/api/scenario", json={"scenario": "0"}).raise_for_status().json()
                assert result["results"] == {"first": "HELLO", "second": "HELLO"}
                assert result["graph"][0] == {
                    "id": "first", "agent": "uppercase", "dependencies": [], "output_type": None,
                }
                assert result["cache"] == {"hits": 1, "misses": 1, "hit_rate": 0.5}
                assert client.post("/api/scenario", json={"scenario": str(graph)}).status_code == 400
                evidence = client.post("/api/evidence", json={
                    "scenario": "0", "evidence": {"review": {"revision": "1", "value": "YES"}},
                }).raise_for_status().json()
                assert evidence["claims"]["approved"]["status"] == "retained"
                bench = client.post("/api/scenario", json={"scenario": "bench", "runs": 30})
                assert bench.raise_for_status().json()["runs"] == 30
        finally:
            server.shutdown()
            thread.join()
