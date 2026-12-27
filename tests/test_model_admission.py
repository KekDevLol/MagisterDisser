import asyncio
from pathlib import Path
from types import SimpleNamespace

from orchestrator.web import ROLES, TeamConsole

GRAPH = """
models:
  small: {adapter: chat_completions, model: fake, base_url: 'http://localhost/v1',
          confidence: 1, cost_units: 1}
cascades:
  route: {small: small, large: small, threshold: 0.5, budget_units: 2}
tasks:
  - {id: first, agent: route, input: hello}
  - {id: second, agent: route, input: hello}
"""


def test_shared_model_slots_cover_team_and_registered_graph(tmp_path: Path, monkeypatch):
    graph = tmp_path / "model.yaml"
    graph.write_text(GRAPH, encoding="utf-8")
    active = peak = calls = 0

    async def complete(self, inputs, **kwargs):
        nonlocal active, peak, calls
        active += 1
        calls += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.005)
            return SimpleNamespace(text="ok")
        finally:
            active -= 1

    monkeypatch.setattr("orchestrator.model_adapters.chat.ChatCompletions.complete", complete)
    console = TeamConsole(ROLES, "http://localhost/v1", "fake", None, (graph,), max_model_calls=2)

    async def run():
        worker = console.connect("analyst")
        results = await asyncio.gather(
            worker(("hello",)), worker(("hello",)),
            console.run_scenario({"scenario": "0"}), console.run_scenario({"scenario": "0"}),
        )
        assert results[:2] == ["ok", "ok"]
        assert all(result["results"] == {"first": "ok", "second": "ok"} for result in results[2:])

    asyncio.run(run())
    assert (peak, calls, active) == (2, 6, 0)
