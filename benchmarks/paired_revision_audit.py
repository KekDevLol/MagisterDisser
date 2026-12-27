"""Compare three recalculation policies on paired revisions of the 25-agent audit."""

import argparse
import asyncio
import json
import platform
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from pathlib import Path
from random import Random
from statistics import mean

import httpx
from artifact_peer_load import PeerPool
from release_audit_25 import (
    DAG,
    LARGE,
    SMALL,
    audit,
    input_cases,
    packet,
    summarize,
    trace_write,
    violations,
)
from rust_artifact_peer_pilot import interval, metered_peer

from orchestrator.orchestration.admission import ModelAdmission

COUNTS = (0, 1, 5, 10, 20)
MODES = ("full", "record", "evidence")
CONFIG = "orchestrator/projection"
RULE = "release-policy-v1"

type Record = dict[str, str | int]
type Key = tuple[str, tuple[str, ...]]


def changed_packet(original: dict[str, Record], seed: int, count: int) -> dict[str, Record]:
    revised = original.copy()
    selected = Random(seed + 1000).sample(list(original), count)
    for index, name in enumerate(selected):
        row = original[name]
        runs = int(row["runs"]) + 31
        was_blocked = bool(violations(row))
        is_blocked = was_blocked != ((seed + index) % 3 == 0)
        revised[name] = {**row, "runs": runs, "exact": runs - is_blocked}
    return revised


def evidence_key(row: Record | None, parents: Sequence[str] = ()) -> tuple[str, ...]:
    if row is not None:
        return (RULE, *violations(row))
    reasons = {reason for value in parents for reason in json.loads(value)["reasons"]}
    return (RULE, *sorted(reasons))


class RevisionSnapshot:
    """The immediately preceding revision, frozen across all paired measurements."""

    def __init__(self, values: dict[Key, str]) -> None:
        self._values = values.copy()

    async def get(self, lookup: Key, compute: Callable[[], Awaitable[str]]) -> str:
        if lookup in self._values:
            return self._values[lookup]
        return await compute()


def snapshots(original: dict[str, Record], outputs: dict[str, str]) -> dict[str, RevisionSnapshot]:
    record_cache = {}
    evidence_cache = {}
    for name, dependencies in DAG.items():
        parents = tuple(outputs[parent] for parent in dependencies)
        row = original.get(name)
        record = (json.dumps(row, sort_keys=True),) if row is not None else parents
        record_cache[name, record] = outputs[name]
        evidence_cache[name, evidence_key(row, parents)] = outputs[name]
    return {"record": RevisionSnapshot(record_cache), "evidence": RevisionSnapshot(evidence_cache)}


def verify(output: Path) -> None:
    samples = json.loads((output / "samples.json").read_text(encoding="utf-8"))
    aggregates = json.loads((output / "results.json").read_text(encoding="utf-8"))
    raw: dict[tuple[int, str], list[dict]] = defaultdict(list)
    with (output / "events.jsonl").open(encoding="utf-8") as trace:
        for line in trace:
            event = json.loads(line)
            raw[event["seed"], event["stage"]].append(event)

    rows, _ = input_cases()
    audited = 0
    for aggregate in aggregates:
        key = aggregate["configuration"]
        count, mode = key.split("/")
        base = {item["seed"]: item for item in samples[f"{count}/full"]}
        measured = samples[key]
        assert [item["seed"] for item in measured] == aggregate["seeds"] == list(range(aggregate["runs"]))
        for sample in measured:
            seed = sample["seed"]
            original, _ = packet(rows, seed)
            revised = changed_packet(original, seed, int(count))
            expected = {}
            for name, parents in DAG.items():
                reasons = violations(revised[name]) if name in revised else sorted({
                    reason for parent in parents for reason in expected[parent]["reasons"]
                })
                expected[name] = {"gate": "BLOCK" if reasons else "PASS", "reasons": reasons}

            initial = {event["node"]: {"gate": event["gate"], "reasons": event["reasons"]}
                       for event in raw[seed, "prime"] if event["event"] == "validated"}
            events = raw[seed, f"measure/{key}"]
            execution = Counter(event["node"] for event in events
                                if event["event"] in {"validated", "task_cache_hit"})
            assert execution == Counter(DAG.keys())
            hits = {event["node"] for event in events if event["event"] == "task_cache_hit"}
            assert len(hits) == sample["cache_hits"]
            if mode == "full":
                assert not hits
            actual = {name: initial[name] for name in hits}
            actual.update({event["node"]: {"gate": event["gate"], "reasons": event["reasons"]}
                           for event in events if event["event"] == "validated"})
            assert actual == expected and sample["exact"] and sample["verdict"] == base[seed]["verdict"]
            totals = Counter(event["event"] for event in events)
            assert totals["model"] == sample["model_calls"]
            assert totals["rust_read"] == sample["rust_reads"] == len(revised.keys() - hits)
            assert totals["verdict"] == totals["rust_publish"] == totals["rust_release"] == 1
            audited += 1
        for field in ("cache_hits", "model_calls", "rust_reads", "protobuf_bytes", "prompt_tokens"):
            assert aggregate[field] == sum(sample[field] for sample in measured)
        assert aggregate["exact_matches"] == len(measured)
    print(f"Verified trace, totals and 25 outputs for each of {audited} measured runs")


async def run(args: argparse.Namespace) -> None:
    rows, reports = input_cases()
    samples = {f"{count}/{mode}": [] for count in COUNTS for mode in MODES}
    args.output.mkdir(parents=True, exist_ok=True)
    counts = tuple(args.changes)

    async with AsyncExitStack() as stack:
        pool = PeerPool([await stack.enter_async_context(metered_peer(args.target)) for _ in range(4)])
        client = None
        metadata = {"host": platform.platform(), "python": platform.python_version(),
                    "advisory": not args.rule_only, "model_slots": 0 if args.rule_only else 4}
        if not args.rule_only:
            client = await stack.enter_async_context(
                httpx.AsyncClient(base_url=args.ollama, timeout=120, trust_env=False),
            )
            server = (await client.get("/api/version")).raise_for_status().json()
            models = (await client.get("/api/tags")).raise_for_status().json()
            digests = {model["name"]: model["digest"] for model in models["models"]
                       if model["name"] in {SMALL, LARGE}}
            if set(digests) != {SMALL, LARGE}:
                raise RuntimeError("Both audit models must be available locally")
            metadata.update(ollama=server["version"], model_digests=digests)
        trace = stack.enter_context((args.output / "events.jsonl").open("x", encoding="utf-8", buffering=1))
        write = trace_write(trace)
        slots = ModelAdmission(4)
        primes = []
        for seed in (-1, *range(args.runs)):
            original, _ = packet(rows, seed)
            outputs = {}
            prime = await audit(pool, client, slots, original, reports, CONFIG, seed, "prime", write,
                                capture=outputs.__setitem__, advisory=not args.rule_only)
            if not prime["exact"]:
                raise RuntimeError(f"Initial revision differs from the reference for seed {seed}")
            if seed >= 0:
                primes.append(prime)
            caches = snapshots(original, outputs)
            revisions = {count: changed_packet(original, seed, count) for count in counts}
            order = [(count, mode) for count in counts for mode in MODES]
            Random(seed + 2026).shuffle(order)
            for count, mode in order:
                revised = revisions[count]
                key = f"{count}/{mode}"
                sample = await audit(pool, client, slots, revised, reports, CONFIG, seed, f"measure/{key}",
                                     write, caches.get(mode), cache_source=evidence_key if mode == "evidence" else None,
                                     advisory=not args.rule_only)
                if not sample["exact"]:
                    raise RuntimeError(f"Revised inputs differ from the reference for seed {seed}, {key}")
                sample["configuration"] = key
                sample["changed_evidence"] = sum(evidence_key(row) != evidence_key(original[name])
                                                 for name, row in revised.items())
                if seed >= 0:
                    samples[key].append(sample)
            print(f"seed {seed:2}: {len(order)} measurements, every node matched", flush=True)

    active = {key: items for key, items in samples.items() if items}
    results = summarize(active, metadata)
    for result in results:
        count, mode = result["configuration"].split("/")
        measured = active[result["configuration"]]
        paired = [base["ms"] - revised["ms"] for base, revised in
                  zip(active[f"{count}/full"], measured, strict=True)]
        paired_record = [base["ms"] - revised["ms"] for base, revised in
                         zip(active[f"{count}/record"], measured, strict=True)]
        result.update(changed_records=int(count), policy=mode, changed_evidence_total=sum(
            row["changed_evidence"] for row in measured), mean_saved_vs_full_ms=mean(paired),
            paired_ci95_vs_full_ms=interval(paired), mean_saved_vs_record_ms=mean(paired_record),
            paired_ci95_vs_record_ms=interval(paired_record))
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (args.output / "prime.json").write_text(json.dumps(summarize({"prime": primes}, metadata), indent=2) + "\n",
                                          encoding="utf-8")
    (args.output / "samples.json").write_text(json.dumps(active, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="127.0.0.1:50061")
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--changes", type=int, choices=COUNTS, nargs="+", default=COUNTS)
    parser.add_argument("--verify", action="store_true", help="validate a completed run against its event trace")
    parser.add_argument("--rule-only", action="store_true", help="run the deterministic rule without LLM advice")
    arguments = parser.parse_args()
    if arguments.runs < 1:
        parser.error("--runs must be positive")
    if len(set(arguments.changes)) != len(arguments.changes):
        parser.error("--changes must not contain duplicates")
    if arguments.verify:
        verify(arguments.output)
    else:
        asyncio.run(run(arguments))
