"""Compare local cascaded routing with fixed-model baselines on sums."""

import asyncio
import copy
import json
import platform
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter

import yaml

from orchestrator.domain import Task
from orchestrator.scenarios import configured_engine

CASES = tuple(range(30))
CONFIGURATIONS = ("small", "large", "cascade")


async def run() -> None:
    template = yaml.safe_load(Path(__file__).with_name("routing-local.yaml").read_text("utf-8"))
    samples: dict[str, list[tuple[float, bool]]] = {name: [] for name in CONFIGURATIONS}
    for seed in (-1, *CASES):
        random = Random(seed)
        left, right = (random.randint(2, 60) for _ in range(2))
        task = Task("answer", "routed", input=f"What is {left} + {right}? Reply with the number only.")
        order = list(CONFIGURATIONS)
        random.shuffle(order)
        for name in order:
            graph = copy.deepcopy(template)
            cascade = graph["cascades"]["routed"]
            if name == "cascade":
                del graph["models"]["small"]["confidence"]
                graph["models"]["small"]["acceptance_pattern"] = r"[0-9]+"
            else:
                cascade.update(small=name, large=name, threshold=0)
            engine = configured_engine(graph)
            started = perf_counter()
            result = await engine.run([task])
            if seed >= 0:
                samples[name].append(
                    ((perf_counter() - started) * 1000, result["answer"].strip() == str(left + right))
                )

    aggregates = []
    for name, rows in samples.items():
        durations = [duration for duration, _ in rows]
        percentiles = quantiles(durations, n=100, method="inclusive")
        random = Random(2026)
        bootstrap_means = [
            mean(random.choices(durations, k=len(durations))) for _ in range(2000)
        ]
        boundaries = quantiles(bootstrap_means, n=40, method="inclusive")
        aggregates.append({
            "configuration": name,
            "models": {key: model["model"] for key, model in template["models"].items()},
            "runs": len(rows),
            "seeds": CASES,
            "p50": percentiles[49],
            "p95": percentiles[94],
            "p99": percentiles[98],
            "ci95": [boundaries[0], boundaries[-1]],
            "exact_match": sum(passed for _, passed in rows) / len(rows),
            "latency_unit": "ms",
            "ci_method": "percentile bootstrap of mean latency, 2000 resamples, seed 2026",
            "platform": platform.platform(),
        })
    print(json.dumps(aggregates, indent=2))


if __name__ == "__main__":
    asyncio.run(run())
