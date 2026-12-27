"""Run and resume a controlled two-patch repository workflow."""

import argparse
import ast
import asyncio
import difflib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from orchestrator.domain import Task
from orchestrator.model_adapters.chat import ChatCompletions
from orchestrator.orchestration import Orchestrator
from orchestrator.orchestration.checkpoint import open_checkpoint

BASE = {"math_ops.py": "def add(a, b):\n    return a - b\n",
        "labels.py": "def label(name):\n    return name\n"}
BROKEN = "def add(a, b):\n    return a + b - 1\n"
FIXED = "def add(a, b):\n    return a + b\n"
LABEL = 'def label(name):\n    return f"Hello, {name}"\n'
TESTS = """import unittest
from labels import label
from math_ops import add

class Acceptance(unittest.TestCase):
    def test_sum(self):
        self.assertEqual(add(2, 3), 5)

    def test_label(self):
        self.assertEqual(label("Ada"), "Hello, Ada")
"""


def patch(name: str, before: str, after: str) -> str:
    return "".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True), f"a/{name}", f"b/{name}",
    ))


def repair_source(answer: str) -> str:
    expression = answer.strip()
    if fence := re.fullmatch(r"```(?:python)?\s*\n(.+?)\n```", expression, re.DOTALL):
        expression = fence[1].strip()
    if function := re.fullmatch(r"def add\(a, *b\):\s+return ([^\r\n]+)", expression):
        expression = function[1]
    expression = expression.removeprefix("return ").strip()
    if not expression or len(expression) > 160:
        raise ValueError("Expected a short arithmetic expression")
    try:
        tree = ast.parse(expression, mode="eval").body
    except SyntaxError as error:
        raise ValueError("Expected a Python expression") from error

    def coefficients(node: ast.expr) -> tuple[int, int, int]:
        match node:
            case ast.Name(id="a"):
                return 1, 0, 0
            case ast.Name(id="b"):
                return 0, 1, 0
            case ast.Constant(value=value) if type(value) is int and abs(value) <= 100:
                return 0, 0, value
            case ast.BinOp(left=left, op=ast.Add() | ast.Sub(), right=right):
                a1, b1, c1 = coefficients(left)
                a2, b2, c2 = coefficients(right)
                sign = 1 if isinstance(node.op, ast.Add) else -1
                return a1 + sign * a2, b1 + sign * b2, c1 + sign * c2
            case _:
                raise ValueError("Only a, b, small integers, addition and subtraction are allowed")

    if coefficients(tree) != (1, 1, 0):
        raise ValueError("Repair must compute the sum of a and b")
    return f"def add(a, b):\n    return {ast.unparse(tree)}\n"


def workflow(workspace: Path, interrupt: bool, model: ChatCompletions | None = None):
    def command(*args: str, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            args, cwd=workspace, input=input_text.encode("utf-8") if input_text is not None else None,
            capture_output=True, timeout=20, check=False,
        )
        return subprocess.CompletedProcess(
            result.args, result.returncode, result.stdout.decode("utf-8", errors="replace"),
            result.stderr.decode("utf-8", errors="replace"),
        )

    def apply_patch(diff: str) -> None:
        if command("git", "apply", "--reverse", "--check", "-", input_text=diff).returncode == 0:
            return
        result = command("git", "apply", "-", input_text=diff)
        if result.returncode:
            raise ValueError(result.stderr)

    async def math_patch(inputs):
        return patch("math_ops.py", BASE["math_ops.py"], BROKEN)

    async def label_patch(inputs):
        return patch("labels.py", BASE["labels.py"], LABEL)

    async def check(inputs):
        await asyncio.to_thread(apply_patch, "".join(inputs))
        result = await asyncio.to_thread(command, sys.executable, "-B", "-m", "unittest", "-v", "test_app")
        if result.returncode != 1 or "AssertionError: 4 != 5" not in result.stderr:
            raise ValueError("Expected the deliberate arithmetic failure")
        return result.stderr

    async def repair(inputs):
        if interrupt:
            os._exit(75)
        if "AssertionError: 4 != 5" not in inputs[0]:
            raise ValueError("Unexpected failure signature")
        if model is None:
            return patch("math_ops.py", BROKEN, FIXED)
        source = (workspace / "math_ops.py").read_text(encoding="utf-8")
        prompt = (
            ("Fix add(a,b) so it returns the exact sum for every pair of integers. "
             "Output only the expression that should come after return, without explanation."),
            f"Current source:\n{source}", f"Failed acceptance test:\n{inputs[0]}",
        )
        answer = await model(prompt)
        try:
            fixed = repair_source(answer)
        except ValueError as error:
            revised = await model((*prompt, f"Your previous answer was rejected: {error}."))
            fixed = repair_source(revised)
        return patch("math_ops.py", source, fixed)

    async def accept(inputs):
        await asyncio.to_thread(apply_patch, inputs[0])
        result = await asyncio.to_thread(command, sys.executable, "-B", "-m", "unittest", "-v", "test_app")
        if result.returncode:
            raise ValueError(result.stderr)
        return "".join(patch(name, original, (workspace / name).read_text(encoding="utf-8"))
                       for name, original in BASE.items())

    tasks = [
        Task("math_patch", "math_patch"), Task("label_patch", "label_patch"),
        Task("failed_test", "check", ("math_patch", "label_patch")),
        Task("repair", "repair", ("failed_test",)), Task("verified_diff", "accept", ("repair",)),
    ]
    return tasks, Orchestrator({
        "math_patch": math_patch, "label_patch": label_patch, "check": check, "repair": repair, "accept": accept,
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--interrupt", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", help="Enable model-assisted arithmetic repair")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if not args.resume:
        workspace.mkdir()
        subprocess.run(["git", "init", "--quiet"], cwd=workspace, timeout=20, check=True)
        for name, contents in {**BASE, "test_app.py": TESTS}.items():
            (workspace / name).write_text(contents, encoding="utf-8", newline="\n")
    elif not (workspace / "run.sqlite").is_file():
        parser.error("No checkpoint in the requested workspace")
    model = ChatCompletions(
        args.base_url, args.model, timeout_seconds=60, max_tokens=64, trust_env=False,
    ) if args.model else None
    tasks, engine = workflow(workspace, args.interrupt, model)
    namespace = f"repository-demo/v1/{workspace}"
    if model is not None:
        namespace += json.dumps(["model-repair/v1", model.base_url, model.model])
    with open_checkpoint(workspace / "run.sqlite", tasks, namespace=namespace) as state:
        restored = [task.id for task in tasks if state.read(task.id) is not None]
        results = asyncio.run(engine.run(tasks, schedule="ready", checkpoint=state, max_parallel=2))
    print(json.dumps({
        "restored": restored, "verified_diff": results["verified_diff"],
        "repair_mode": "model" if model is not None else "deterministic",
    }))


if __name__ == "__main__":
    main()
