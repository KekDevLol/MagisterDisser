"""Verify the interleaved platform series and compute paired latency intervals."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from rust_artifact_peer_pilot import interval

BASELINE = "orchestrator/projection"
PLATFORMS = (BASELINE, "langgraph/projection", "n8n/projection", "temporal/projection")
REPLAY = "orchestrator/revision-cache"


def verify(directory):
    results = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    traced = defaultdict(dict)
    proofs = defaultdict(int)
    with (directory / "events.jsonl").open(encoding="utf-8") as events:
        for line in events:
            event = json.loads(line)
            if event["stage"] != "measure" or event["seed"] < 0:
                continue
            config, seed = event["configuration"], event["seed"]
            if event["event"] == "verdict":
                if seed in traced[config]:
                    raise ValueError(f"{config}: duplicate seed {seed}")
                traced[config][seed] = event["result"]
            if event["event"] == "validated":
                proofs[config, seed] += 1
    expected_modes = set(PLATFORMS) | {REPLAY}
    if set(traced) != expected_modes or {row["configuration"] for row in results} != expected_modes:
        raise ValueError("Incomplete platform comparison")
    seeds = set(range(30))
    for row in results:
        name = row["configuration"]
        rows = traced[name]
        if set(rows) != seeds or row["exact_matches"] != 30 or row["passed"] != 15:
            raise ValueError(f"{name}: wrong seed coverage or verdicts")
        for seed, sample in rows.items():
            expected = traced[BASELINE][seed]
            if not sample["exact"] or sample["nodes"] != 25 or sample["verdict"] != expected["verdict"]:
                raise ValueError(f"{name}/{seed}: unexpected verdict or evidence")
            if proofs[name, seed] + sample["cache_hits"] != 25:
                raise ValueError(f"{name}/{seed}: missing node execution evidence")
            if name in PLATFORMS and any(sample[metric] != expected[metric]
                                         for metric in ("model_calls", "prompt_tokens", "rust_reads")):
                raise ValueError(f"{name}/{seed}: incomparable model or Rust workload")
            if name == REPLAY and (sample["cache_hits"], sample["rust_reads"]) != (22, 1):
                raise ValueError(f"{name}/{seed}: invalid selective replay")
        if name != BASELINE:
            deltas = [traced[BASELINE][seed]["ms"] - rows[seed]["ms"] for seed in range(30)]
            row.update(paired_baseline=BASELINE, paired_savings_mean_ms=mean(deltas),
                       paired_savings_ci95_ms=interval(deltas))
    history = json.loads((directory / "temporal-history.json").read_text(encoding="utf-8"))
    actual = [event for event in history["events"] if "activityTaskCompletedEventAttributes" in event]
    if len(actual) != 25:
        raise ValueError("Temporal history must contain 25 completed Activities")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(verify(args.directory), indent=2) + "\n", encoding="utf-8")
