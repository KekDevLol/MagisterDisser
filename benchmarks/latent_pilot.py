"""Compare next-token text and a Qwen final hidden state over the DAG."""

import argparse
import asyncio
import json
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from orchestrator.domain import LatentPayload, Message, Task
from orchestrator.orchestration import Orchestrator
from orchestrator.transport import BinaryLoopback, encode_batch
from orchestrator.transport.quantization import dequantize_int8, quantize_int8

SEEDS = tuple(range(30))


def completion_prompt(number: str) -> str:
    return f"Input: 123456\nOutput: 123456\nInput: 805317\nOutput: 805317\nInput: {number}\nOutput:"


def fit_bridge(model, receiver, tokenizer) -> torch.Tensor:
    source_rows, target_rows = [], []
    with torch.inference_mode():
        for seed in range(200, 224):
            random = Random(seed)
            digits = "".join(str(random.randrange(10)) for _ in range(6))
            ids = tokenizer(completion_prompt(digits) + " " + digits, return_tensors="pt")
            source_rows.append(model.model(**ids, use_cache=False).last_hidden_state[0, -7:].float())
            target_rows.append(receiver.model(**ids, use_cache=False).last_hidden_state[0, -7:].float())
        source = torch.cat(source_rows)
        target = torch.cat(target_rows)
        gram = source @ source.T
        regularization = gram.diagonal().mean() * 0.01
        return source.T @ torch.linalg.solve(
            gram + torch.eye(len(source)) * regularization, target - source,
        )


async def run(
    snapshot: Path, max_tokens: int, *, few_shot: bool = False, receiver_snapshot: Path | None = None,
) -> None:
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True).eval()
    space = f"qwen2:{snapshot.name}:last"
    receiver = None
    bridge = None
    if receiver_snapshot is not None:
        recipient_tokenizer = AutoTokenizer.from_pretrained(receiver_snapshot, local_files_only=True)
        if recipient_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise ValueError("Cross-checkpoint pilot requires identical token-to-ID maps")
        receiver = AutoModelForCausalLM.from_pretrained(receiver_snapshot, local_files_only=True).eval()
        if receiver.config.hidden_size != model.config.hidden_size:
            raise ValueError("Cross-checkpoint pilot requires equal hidden dimensions")
        bridge = fit_bridge(model, receiver, tokenizer)
    modes = ("text", "latent", "int8", "fallback")
    if max_tokens > 1:
        modes += ("int8_sequential",)
    if receiver is not None:
        modes += ("cross_raw", "cross_bridge")
    samples = {mode: [] for mode in modes}

    def text_from_tokens(tokens: list[int]) -> str:
        return tokenizer.decode(tokens, skip_special_tokens=max_tokens > 1)

    async def reader(payload: LatentPayload) -> str | None:
        sequential = payload.space == space + ":sequential"
        cross_raw = receiver is not None and payload.space == space + ":cross-raw"
        cross_bridge = receiver is not None and payload.space == space + ":cross-bridge"
        if payload.space != space and not (sequential or cross_raw or cross_bridge):
            return None
        dimensions = model.config.hidden_size
        count = len(payload.vector) - 4 if payload.encoding == "int8" else len(payload.vector) // 4
        if count < dimensions or count % dimensions or count > dimensions * max_tokens:
            return None
        try:
            data = dequantize_int8(payload.vector, count) if payload.encoding == "int8" else payload.vector
        except ValueError:
            return None
        with torch.inference_mode():
            vector = torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(-1, dimensions)
            if not torch.isfinite(vector).all():
                return None
            projection_model = receiver if cross_raw or cross_bridge else model
            if cross_bridge:
                vector = vector + vector @ bridge
            output_head = projection_model.get_output_embeddings()
            vector = vector.to(projection_model.dtype)
            if sequential:
                tokens = [int(output_head(row).argmax()) for row in vector]
            else:
                tokens = output_head(vector).argmax(dim=-1).tolist()
            return text_from_tokens(tokens)

    async def sink(inputs: tuple[str, ...]) -> str:
        return inputs[0]

    async def measure(payload: str | LatentPayload) -> tuple[float, str]:
        async def source(inputs: tuple[str, ...]) -> str | LatentPayload:
            return payload

        engine = Orchestrator(
            {"source": source, "sink": sink}, transport=BinaryLoopback(),
            latent_readers={"sink": reader},
        )
        tasks = [Task("source", "source"), Task("sink", "sink", ("source",))]
        start = perf_counter()
        result = await engine.run(tasks)
        return (perf_counter() - start) * 1000, result["sink"]

    seeds = tuple(range(100, 130)) if few_shot else SEEDS
    for seed in (-1, *seeds):
        random = Random(seed)
        expected = str(random.randrange(10))
        if max_tokens > 1:
            expected += "".join(str(random.randrange(10)) for _ in range(5))
        item = "digit" if max_tokens == 1 else "six-digit number"
        if few_shot:
            prompt = completion_prompt(expected)
        else:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Output the {item} {expected} only."}],
                tokenize=False, add_generation_prompt=True,
            )
        encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        states = []
        tokens = []
        with torch.inference_mode():
            for _ in range(max_tokens):
                hidden = model.model(**encoded, use_cache=False).last_hidden_state[0, -1]
                next_id = int(model.get_output_embeddings()(hidden).argmax())
                states.append(hidden.float().numpy().astype("<f4", copy=False).tobytes())
                tokens.append(next_id)
                if next_id == tokenizer.eos_token_id:
                    break
                if few_shot and len(text_from_tokens(tokens).strip()) >= 6:
                    break
                encoded = {"input_ids": torch.cat(
                    (encoded["input_ids"], torch.tensor([[next_id]])), dim=1,
                )}
        text = text_from_tokens(tokens)
        vector = b"".join(states)
        payloads = {
            "text": text,
            "latent": LatentPayload(space, vector, text),
            "int8": LatentPayload(space, quantize_int8(vector), text, "int8"),
            "fallback": LatentPayload(space + ":incompatible", vector, text),
        }
        if max_tokens > 1:
            payloads["int8_sequential"] = LatentPayload(
                space + ":sequential", payloads["int8"].vector, text, "int8",
            )
        if receiver is not None:
            payloads["cross_raw"] = LatentPayload(space + ":cross-raw", vector, text)
            payloads["cross_bridge"] = LatentPayload(space + ":cross-bridge", vector, text)
        order = list(payloads)
        random.shuffle(order)
        for mode in order:
            payload = payloads[mode]
            duration, output = await measure(payload)
            version = payload.wire_version if isinstance(payload, LatentPayload) else 1
            size = len(encode_batch((Message("source", payload, version),)))
            if seed >= 0:
                samples[mode].append((duration, output == text, output.strip() == expected, size, len(tokens)))

    aggregates = []
    for mode, rows in samples.items():
        durations = [row[0] for row in rows]
        random = Random(2026)
        bootstrap = [mean(random.choices(durations, k=len(durations))) for _ in range(2000)]
        limits = quantiles(bootstrap, n=40, method="inclusive")
        latency = quantiles(durations, n=100, method="inclusive")
        aggregates.append({
            "configuration": mode, "runs": len(rows), "seeds": seeds,
            "p50": latency[49], "p95": latency[94], "p99": latency[98],
            "ci95": [limits[0], limits[-1]],
            "ci_method": "mean percentile bootstrap, 2000 resamples, seed 2026",
            "latency_unit": "ms per DAG with precomputed producer output",
            "baseline_token_matches": sum(row[1] for row in rows),
            "exact_matches": sum(row[2] for row in rows),
            "mean_encoded_bytes": mean(row[3] for row in rows),
            "mean_hidden_states": mean(row[4] for row in rows),
            "max_tokens": max_tokens,
            "prompt_style": "few-shot completion" if few_shot else "chat",
            **({"receiver_revision": receiver_snapshot.name, "bridge_training_seeds": list(range(200, 224))}
               if receiver_snapshot is not None else {}),
            "model_revision": snapshot.name,
        })
    print(json.dumps(aggregates, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--max-tokens", type=int, choices=(1, 8), default=1)
    parser.add_argument("--few-shot", action="store_true")
    parser.add_argument("--receiver-snapshot", type=Path)
    args = parser.parse_args()
    if args.few_shot and args.max_tokens != 8:
        parser.error("--few-shot requires --max-tokens 8")
    if args.receiver_snapshot and not args.few_shot:
        parser.error("--receiver-snapshot requires --few-shot")
    asyncio.run(run(
        args.snapshot, args.max_tokens, few_shot=args.few_shot,
        receiver_snapshot=args.receiver_snapshot,
    ))
