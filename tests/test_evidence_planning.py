import asyncio
from pathlib import Path

from orchestrator.orchestration.admission import ModelAdmission
from orchestrator.web import ROLES, TeamConsole


def test_audit_retains_alternative_or_recovers_only_required_branch():
    graph = Path(__file__).resolve().parents[1] / "config/evidence-audit.example.yaml"
    console = TeamConsole(ROLES, "http://localhost/v1", None, None, (graph,))

    async def run():
        records = {
            "signed_act": {"revision": "2", "value": "REVOKED"},
            "deployment_record": {"revision": "7", "value": "DEPLOYED"},
            "review": {"revision": "3", "value": "APPROVED"},
        }
        payload = {"scenario": "0", "evidence": records}
        retained = await console.assess_evidence(payload)
        claim = retained["claims"]["release_approved"]
        assert claim["status"] == "retained"
        assert set(claim["basis"]) == {"deployment_record", "review"}
        assert retained["recovery"]["tasks"] == []

        preview_inputs = {**payload, "preview": True}
        switched = await console.assess_evidence({
            **preview_inputs,
            "evidence": {**records, "signed_act": {"revision": "2", "value": "APPROVED"}},
            "source_revisions": {"signed_act": "3"},
        })
        assert switched["trace"]["revision_impact"]["release_approved"] == {
            "previous_basis": ["signed_act"],
            "current_basis": ["deployment_record", "review"],
            "invalidated_basis": ["signed_act"],
            "recheck_sources": [],
        }
        assert switched["recovery"]["tasks"] == []

        planned = await console.assess_evidence({**preview_inputs, "source_revisions": {"review": "4"}})
        assert planned["trace"]["revision_impact"]["release_approved"] == {
            "previous_basis": ["deployment_record", "review"],
            "current_basis": [],
            "invalidated_basis": ["review"],
            "recheck_sources": ["review"],
        }
        assert planned["claims"]["release_approved"]["status"] == "unconfirmed"
        assert planned["recovery"]["status"] == "planned"
        assert planned["recovery"]["tasks"] == ["load_review", "recover_review"]

        revised = await console.assess_evidence({**payload, "source_revisions": {"review": "4"}})
        assert revised["trace"]["invalidated"] == {"review": {"previous": "3", "observed": "4"}}
        assert revised["recovery"]["tasks"] == ["load_review", "recover_review"]
        assert records["review"]["revision"] == "3"

        del records["review"]
        restored = await console.assess_evidence(payload)
        assert restored["claims"]["release_approved"]["status"] == "restored"
        assert restored["recovery"]["tasks"] == ["load_review", "recover_review"]

        records["deployment_record"]["value"] = "ROLLED_BACK"
        unconfirmed = await console.assess_evidence(payload)
        assert unconfirmed["claims"]["release_approved"] == {"status": "unconfirmed", "basis": {}}
        assert unconfirmed["recovery"]["tasks"] == []

    asyncio.run(run())


def test_model_queue_prefers_earlier_deadline_and_releases_cancelled_waiter():
    async def run():
        admission = ModelAdmission(1)
        order = []

        async def call(label, deadline):
            async with admission.slot(deadline):
                order.append(label)

        async with admission.slot():
            normal = asyncio.create_task(call("normal", float("inf")))
            urgent = asyncio.create_task(call("urgent", 20))
            cancelled = asyncio.create_task(call("cancelled", 10))
            await asyncio.sleep(0)
            cancelled.cancel()
            await asyncio.gather(cancelled, return_exceptions=True)
        await asyncio.gather(normal, urgent)
        assert order == ["urgent", "normal"]

    asyncio.run(run())


def test_recovery_timeout_keeps_claim_unconfirmed():
    from orchestrator.domain import Task
    from orchestrator.orchestration.evidence import resolve_evidence

    async def execute(tasks, deadline):
        await asyncio.Event().wait()

    policy = {"claims": {"approved": [{"review": "YES"}]}, "recovery": {"review": "check"}}
    result = asyncio.run(resolve_evidence(
        policy, {}, [Task("check", "uppercase")], execute, deadline_seconds=0.001,
    ))
    assert result["recovery"]["status"] == "deadline_exceeded"
    assert result["claims"]["approved"] == {"status": "unconfirmed", "basis": {}}



def test_recovery_tries_another_basis_and_exposes_attempts():
    from orchestrator.domain import Task
    from orchestrator.orchestration.evidence import resolve_evidence

    policy = {
        "claims": {"approved": [{"review": "YES"}, {"audit": "YES"}]},
        "recovery": {"review": "review", "audit": "audit"},
    }
    tasks = [Task(name, "uppercase") for name in ("review", "audit")]
    calls = []

    async def execute(selected, deadline):
        calls.append(([task.id for task in selected], deadline))
        return {task.id: "NO" if task.id == "review" else "YES" for task in selected}

    preview = asyncio.run(resolve_evidence(policy, {}, tasks, execute, deadline_seconds=10, preview=True))
    assert preview["recovery"]["status"] == "planned"
    assert preview["recovery"]["tasks"] == ["review"]
    assert not calls

    result = asyncio.run(resolve_evidence(policy, {}, tasks, execute, deadline_seconds=10))
    assert [ids for ids, _ in calls] == [["review"], ["audit"]]
    assert calls[0][1] == calls[1][1]
    assert result["claims"]["approved"]["status"] == "restored"
    assert set(result["claims"]["approved"]["basis"]) == {"audit"}
    assert result["trace"]["claims"]["approved"] == [
        {"review": "contradicted"}, {"audit": "matched"},
    ]
    assert [step["status"] for step in result["trace"]["attempts"]] == ["completed", "completed"]


def test_preview_prefers_smaller_transitive_dag_even_with_more_sources():
    from orchestrator.domain import Task
    from orchestrator.orchestration.evidence import resolve_evidence

    async def execute(selected, deadline):
        raise AssertionError("Preview must not schedule agents")

    policy = {
        "claims": {"approved": [{"review": "YES"}, {"act": "YES", "audit": "YES"}]},
        "recovery": {"review": "review", "act": "act", "audit": "audit"},
    }
    tasks = [Task("load", "uppercase"), Task("parse", "uppercase", ("load",)),
             Task("review", "uppercase", ("parse",)), Task("act", "uppercase"), Task("audit", "uppercase")]
    result = asyncio.run(resolve_evidence(policy, {}, tasks, execute, deadline_seconds=10, preview=True))
    assert result["recovery"]["tasks"] == ["act", "audit"]


def test_joint_recovery_shares_checks_with_higher_individual_cost():
    graph = Path(__file__).resolve().parents[1] / "config/evidence-joint.example.yaml"
    console = TeamConsole(ROLES, "http://localhost/v1", None, None, (graph,))

    async def run():
        request = {"scenario": "0", "evidence": {}}
        joint = await console.assess_evidence(request)
        independent = await console.assess_evidence({**request, "strategy": "independent"})
        assert joint["recovery"]["tasks"] == ["common"]
        assert independent["recovery"]["tasks"] == ["left", "right"]
        assert all(claim["status"] == "restored" for claim in joint["claims"].values())
        assert joint["trace"]["attempts"][0]["planner"]["cost"] == 3

    asyncio.run(run())


def test_joint_replans_after_contradiction_and_does_not_choose_incompatible_witnesses():
    from orchestrator.domain import Task
    from orchestrator.orchestration.evidence import resolve_evidence

    names = ("shared", "fallback", "left", "right")
    tasks = [Task(name, "uppercase") for name in names]
    policy = {
        "strategy": "joint", "recovery": {name: name for name in names},
        "claims": {"a": [{"shared": "YES"}, {"fallback": "YES"}, {"left": "YES"}],
                   "b": [{"shared": "YES"}, {"fallback": "YES"}, {"right": "YES"}]},
        "check_costs": {"shared": 1, "fallback": 3, "left": 2, "right": 2},
    }

    async def execute(selected, deadline):
        return {task.id: "NO" if task.id == "shared" else "YES" for task in selected}

    result = asyncio.run(resolve_evidence(policy, {}, tasks, execute, deadline_seconds=10))
    assert [attempt["sources"] for attempt in result["trace"]["attempts"]] == [["shared"], ["fallback"]]
    assert all(claim["status"] == "restored" for claim in result["claims"].values())

    policy["claims"]["b"] = [{"shared": "NO"}, {"right": "YES"}]
    static = asyncio.run(resolve_evidence(policy, {}, tasks, execute, deadline_seconds=10, preview=True,
                                          strategy="joint-static"))
    assert len(static["recovery"]["sources"]) == 2
    assert static["trace"]["attempts"][0]["planner"]["cost"] == 3
    staged = asyncio.run(resolve_evidence(policy, {}, tasks, execute, deadline_seconds=10))
    step = staged["trace"]["attempts"][0]
    assert step["planner"]["probe"] == "shared"
    assert step["sources"] == ["shared"]
    assert staged["claims"]["b"]["basis"].keys() == {"shared"}
    assert staged["claims"]["a"]["basis"].keys() == {"left"}


def test_joint_search_limit_keeps_the_weighted_independent_plan(monkeypatch):
    from orchestrator.domain import Task
    from orchestrator.orchestration import evidence

    monkeypatch.setattr(evidence, "_MAX_JOINT_STATES", 1)
    names = ("shared", "left", "right")
    policy = {
        "strategy": "joint", "recovery": {name: name for name in names},
        "claims": {"a": [{"left": "YES"}, {"shared": "YES"}],
                   "b": [{"right": "YES"}, {"shared": "YES"}]},
        "check_costs": {"shared": 3, "left": 2, "right": 2},
    }

    async def execute(tasks, deadline):
        raise AssertionError("Preview must not execute")

    result = asyncio.run(evidence.resolve_evidence(
        policy, {}, [Task(name, "uppercase") for name in names], execute, deadline_seconds=10, preview=True,
    ))
    assert result["recovery"]["tasks"] == ["left", "right"]
    assert result["trace"]["attempts"][0]["planner"]["optimal"] is False


def test_joint_optimum_matches_exhaustive_enumeration_with_shared_dependencies():
    from itertools import product
    from random import Random

    from orchestrator.domain.evidence import Requirement
    from orchestrator.orchestration.evidence_selection import select_witnesses

    names = ("a", "b", "c", "d", "e")
    for seed in range(30):
        rng = Random(seed)
        weights = {name: rng.randint(1, 4) for name in (*names, "prepare")}
        candidates = {
            str(i): tuple(tuple(Requirement(name, rng.choice(("YES", "NO"))) for name in rng.sample(names, count))
                          for count in (1, 2, 1))
            for i in range(4)
        }

        def closure(sources):
            return frozenset(sources) | ({"prepare"} if set(sources).intersection({"a", "b", "c"}) else set())

        def cost(tasks, weights=weights):
            return sum(weights[task] for task in tasks)

        expected = []
        for choices in product(*candidates.values()):
            requirements = {atom for option in choices for atom in option}
            if len(requirements) == len({atom.source for atom in requirements}):
                expected.append(cost(closure(tuple(atom.source for atom in requirements))))
        selection = select_witnesses(candidates, {name: name for name in names}, closure, cost,
                                     joint=True, staged=False, max_states=4096)
        assert selection.compatible == bool(expected)
        if expected:
            assert selection.optimal and selection.cost == min(expected)


def test_risk_aware_uses_worst_probability_bound_and_replans_on_actual_result():
    from orchestrator.domain import Task
    from orchestrator.orchestration.evidence import resolve_evidence

    policy = {
        "strategy": "risk-aware", "recovery": {name: name for name in ("gate", "a", "b")},
        "claims": {"a": [{"a": "YES"}, {"gate": "YES"}], "b": [{"b": "YES"}, {"gate": "YES"}]},
        "check_costs": {"gate": 4, "a": 3, "b": 3},
        "risk_probes": {"gate": {"pass_value": "YES", "fail_value": "NO", "low_bps": 7000, "high_bps": 9000}},
    }
    tasks = [Task(name, "uppercase") for name in ("gate", "a", "b")]

    async def execute(selected, deadline):
        return {task.id: "NO" if task.id == "gate" else "YES" for task in selected}

    result = asyncio.run(resolve_evidence(policy, {}, tasks, execute, deadline_seconds=10))
    assert [attempt["sources"] for attempt in result["trace"]["attempts"]] == [["gate"], ["a", "b"]]
    risk = result["trace"]["attempts"][0]["planner"]["risk"]
    assert risk["worst_cost_scaled"] == 58000 and risk["independent_cost"] == 6
    assert all(claim["status"] == "restored" for claim in result["claims"].values())

    policy["risk_probes"]["gate"]["low_bps"] = 6000
    preview = asyncio.run(resolve_evidence(policy, {}, tasks, execute, deadline_seconds=10, preview=True))
    assert preview["recovery"]["sources"] == ["a", "b"]

    policy["check_costs"]["gate"] = 3
    policy["risk_probes"]["gate"]["low_bps"] = 5000
    tied = asyncio.run(resolve_evidence(policy, {}, tasks, execute, deadline_seconds=10, preview=True))
    assert tied["recovery"]["sources"] == ["a", "b"]
    assert tied["trace"]["attempts"][0]["planner"]["risk"]["worst_cost_scaled"] == 60000


def test_risk_aware_observes_probe_aliases_without_repeating_the_task():
    from orchestrator.domain import Task
    from orchestrator.orchestration.evidence import resolve_evidence

    policy = {
        "strategy": "risk-aware", "recovery": {"pa": "gate", "pb": "gate", "a": "a", "b": "b"},
        "claims": {"a": [{"a": "YES"}, {"pa": "YES"}], "b": [{"b": "YES"}, {"pb": "YES"}]},
        "check_costs": {"gate": 4, "a": 3, "b": 3},
        "risk_probes": {"pa": {"pass_value": "YES", "fail_value": "NO", "low_bps": 8000, "high_bps": 9000}},
    }

    async def execute(selected, deadline):
        return {task.id: "YES" for task in selected}

    result = asyncio.run(resolve_evidence(
        policy, {}, [Task(name, "uppercase") for name in ("gate", "a", "b")], execute, deadline_seconds=10,
    ))
    assert result["recovery"]["tasks"] == ["gate"]
    assert result["claims"]["b"]["basis"].keys() == {"pb"}
