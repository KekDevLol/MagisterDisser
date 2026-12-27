import asyncio

import pytest

from orchestrator.domain import Task
from orchestrator.orchestration import Orchestrator
from orchestrator.orchestration.kv_routing import KVRoutePolicy
from orchestrator.orchestration.routing import (
    Answer,
    BudgetExceeded,
    Cascade,
    Model,
    ScenarioBudget,
    VerificationFailed,
)


@pytest.mark.parametrize(
    ("confidence", "budget", "expected_calls"),
    [(0.9, 3, ["small"]), (0.2, 3, ["small", "large"])],
)
def test_cascade_escalates_only_below_threshold(confidence, budget, expected_calls):
    calls = []

    async def small(inputs):
        calls.append("small")
        return Answer("small answer", confidence)

    async def large(inputs):
        calls.append("large")
        return Answer("large answer", 1.0)

    cascade = Cascade(Model(small, 1), Model(large, 2), 0.8, budget)
    engine = Orchestrator({"cascade": cascade})
    result = asyncio.run(engine.run([Task("task", "cascade", input="task")]))
    assert result == {"task": f"{expected_calls[-1]} answer"}
    assert calls == expected_calls


def test_cascade_does_not_call_model_outside_budget():
    async def small(inputs):
        return Answer("uncertain", 0.2)

    async def large(inputs):
        pytest.fail("The large model exceeds the remaining budget")

    cascade = Cascade(Model(small, 1), Model(large, 2), 0.8, 2)
    with pytest.raises(BudgetExceeded):
        asyncio.run(cascade(("task",)))


def test_parallel_cascades_share_budget():
    async def run():
        started = []

        async def model(inputs):
            started.append(inputs)
            await asyncio.sleep(0)
            return Answer("answer", 1)

        budget = ScenarioBudget(1)
        agent = Cascade(Model(model, 1), Model(model, 2), 0.8, 3, budget)
        results = await asyncio.gather(agent(("a",)), agent(("b",)), return_exceptions=True)
        assert len(started) == 1
        assert results[0] == "answer"
        assert isinstance(results[1], BudgetExceeded)
        assert budget.remaining_units == 0

    asyncio.run(run())


@pytest.mark.parametrize("fallback", ["source", "also wrong"])
def test_cascade_verifies_candidates_against_inputs(fallback):
    async def small(inputs):
        return Answer("wrong", 1.0)

    async def large(inputs):
        return Answer(fallback, 1.0)

    cascade = Cascade(
        Model(small, 1), Model(large, 2), 0.8, 3,
        verify=lambda inputs, answer: answer.text == inputs[0],
    )
    if fallback == "source":
        assert asyncio.run(cascade(("source",))) == "source"
    else:
        with pytest.raises(VerificationFailed):
            asyncio.run(cascade(("source",)))


@pytest.mark.parametrize(("premium", "budget", "prefix", "expected"), [
    (2, 4, "context", ["large", "small"]),
    (0, 4, "context", ["small"]),
    (2, 3, "context", ["small"]),
    (2, 4, "different context", ["small"]),
])
def test_kv_route_requires_verified_answer_and_preserves_fallback(premium, budget, prefix, expected):
    policy = KVRoutePolicy(max_extra_cost=premium, min_samples=1)
    policy.observe("small", "old", seconds=0.08, prompt_tokens=10, cached_tokens=0)
    policy.observe("large", "context", seconds=0.02, prompt_tokens=10, cached_tokens=10)
    calls = []

    async def small(inputs):
        calls.append("small")
        return Answer("verified", 1)

    async def large(inputs):
        calls.append("large")
        return Answer("wrong", 1)

    cascade = Cascade(Model(small, 1), Model(large, 3), 1, budget, scenario_budget=ScenarioBudget(budget),
                      verify=lambda inputs, answer: answer.text == "verified", kv_policy=policy)
    assert asyncio.run(cascade((prefix, "question"))) == "verified"
    assert calls == expected


def test_kv_route_ignores_expired_prefix(monkeypatch):
    now = 0
    monkeypatch.setattr("orchestrator.orchestration.kv_routing.monotonic", lambda: now)
    policy = KVRoutePolicy(ttl_seconds=2, min_samples=1)
    policy.observe("small", "old", seconds=0.08, prompt_tokens=10, cached_tokens=0)
    policy.observe("large", "context", seconds=0.02, prompt_tokens=10, cached_tokens=10)
    assert policy.prefer_large(("context", "question"))
    now = 2
    assert not policy.prefer_large(("context", "question"))
