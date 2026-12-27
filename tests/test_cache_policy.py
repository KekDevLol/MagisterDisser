import asyncio
import json

import pytest

from orchestrator.domain import ArtifactPayload, ArtifactReference, Task
from orchestrator.orchestration import Orchestrator, cache


def test_cache_expiry_and_scope(monkeypatch):
    now = 10.0
    calls = 0
    monkeypatch.setattr(cache, "monotonic", lambda: now)

    async def lookup(inputs):
        nonlocal calls
        calls += 1
        value = str(calls)
        await asyncio.sleep(0)
        return value

    async def scenario():
        nonlocal now
        engine = Orchestrator({"lookup": lookup})
        tasks = [Task("lookup", "lookup", input="order-42", cache=True, cache_ttl_seconds=5)]
        first, duplicate, other = await asyncio.gather(
            engine.run(tasks, cache_scope="a"),
            engine.run(tasks, cache_scope="a"),
            engine.run(tasks, cache_scope="b"),
        )
        assert first == duplicate
        assert first != other
        assert calls == 2
        now = 14.99
        assert await engine.run(tasks, cache_scope="a") == first
        now = 15.0
        assert await engine.run(tasks, cache_scope="a") != first
        assert calls == 3

    asyncio.run(scenario())


@pytest.mark.parametrize("ttl", [0, -1, float("inf"), float("nan"), True, "5"])
def test_cache_rejects_invalid_ttl(ttl):
    with pytest.raises(ValueError, match="Cache TTL"):
        Task("lookup", "lookup", cache=True, cache_ttl_seconds=ttl)


def test_revision_cache_rechecks_only_changed_source():
    reads = []
    reviews = []

    async def source(inputs):
        name, revision = inputs[0].split(":")
        return ArtifactReference("source", name, revision)

    async def read(reference, fields):
        reads.append((reference.artifact_id, reference.revision))
        return ArtifactPayload((("body", f"{reference.artifact_id}/{reference.revision}"),))

    async def review(inputs):
        verdict = json.loads(inputs[0])["body"]
        reviews.append(verdict)
        return verdict

    async def scenario():
        engine = Orchestrator({"source": source, "review": review}, artifact_readers={"source": read})
        for revision in ("1", "2", "2"):
            tasks = [
                Task("a", "source", input=f"a:{revision}"),
                Task("b", "source", input="b:1"),
                Task("ra", "review", ("a",), cache=True,
                     artifact_fields=(("a", ("body",)),), cache_by_revision=True),
                Task("rb", "review", ("b",), cache=True,
                     artifact_fields=(("b", ("body",)),), cache_by_revision=True),
            ]
            result = await engine.run(tasks, cache_scope="project")
            assert (result["ra"], result["rb"]) == (f"a/{revision}", "b/1")
        await engine.run(tasks, cache_scope="another-project")
        assert sorted(reads) == [("a", "1"), ("a", "2"), ("a", "2"), ("b", "1"), ("b", "1")]
        assert sorted(reviews) == ["a/1", "a/2", "a/2", "b/1", "b/1"]

    asyncio.run(scenario())
