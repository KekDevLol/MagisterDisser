import asyncio
import json

import pytest

from orchestrator.orchestration.team import run_team
from orchestrator.web import ROLES, TeamConsole


def test_team_dispatches_dependencies_and_reports_results():
    plan = [
        {"id": "draft", "agent": "writer", "task": "Напиши", "dependencies": []},
        {"id": "review", "agent": "editor", "task": "Проверь", "dependencies": ["draft"]},
    ]

    async def coordinator(inputs):
        if inputs[0].startswith("Раздели"):
            return json.dumps(plan)
        report = json.loads(inputs[1])["report"]
        assert [item["result"] for item in report] == ["черновик", "проверено"]
        return "итог"

    async def writer(inputs):
        item = json.loads(inputs[0])
        assert item["assignment"] == "Напиши"
        assert [entry["id"] for entry in item["plan"]] == ["draft", "review"]
        assert item["dependency_results"] == {}
        return "черновик"

    async def editor(inputs):
        assert json.loads(inputs[0])["dependency_results"] == {"draft": "черновик"}
        return "проверено"

    result = asyncio.run(run_team("Цель", coordinator, {"writer": writer, "editor": editor}))
    assert result["summary"] == "итог"


def test_bad_plan_never_dispatches():
    async def coordinator(inputs):
        plan = [{"id": "first", "agent": "worker", "task": "Работа", "dependencies": ["first"]}]
        return json.dumps(plan)

    async def worker(inputs):
        pytest.fail("The cyclic plan must not execute")

    with pytest.raises(ValueError, match="Cycle"):
        asyncio.run(run_team("Цель", coordinator, {"worker": worker}))


def test_console_changes_coordinator_and_worker_roster():
    console = TeamConsole(ROLES, "http://127.0.0.1:11434/v1", None, None)
    response = asyncio.run(console.dispatch({
        "goal": "Цель", "coordinator": "reviewer", "workers": ["analyst", "lead"],
    }))
    assert response["coordinator"] == "Ревьюер"
    assert [row["assignment"]["agent"] for row in response["tasks"]] == ["analyst", "lead", "lead"]
