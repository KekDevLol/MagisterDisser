"""Run the 25-agent release audit and produce an offline trace viewer."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
RUST_TARGET = ROOT / "rust/artifact-peer/target/release"
LOCAL_RUST_TARGET = ROOT / "thesis/out/rust-toolchain/target/release"
LOCAL_OLLAMA = "http://127.0.0.1:11434"


def installed_models(address):
    try:
        with urlopen(address.rstrip("/") + "/api/tags", timeout=2) as response:
            return {model["name"] for model in json.load(response)["models"]}
    except (URLError, TimeoutError):
        return None


def verify_models(installed):
    missing = {"qwen2.5:0.5b", "qwen2.5:1.5b"} - installed
    if missing:
        raise SystemExit("Install the missing models: " + ", ".join(f"ollama pull {name}" for name in sorted(missing)))


def stop_started_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def ready_ollama(address, output):
    installed = installed_models(address)
    if installed is not None:
        verify_models(installed)
        yield
        return
    if address != LOCAL_OLLAMA:
        raise SystemExit(f"Ollama is unavailable at {address}. Start the server and try again.")
    executable = shutil.which("ollama")
    if executable is None and sys.platform == "win32":
        local = Path.home() / "AppData/Local/Programs/Ollama/ollama.exe"
        executable = str(local) if local.is_file() else None
    if executable is None:
        raise SystemExit("Ollama is not installed. See the audit setup in README.md.")
    log_path = output / "ollama.log"
    env = os.environ | {"OLLAMA_HOST": "127.0.0.1:11434"}
    print(f"Starting local Ollama. Log: {log_path}", flush=True)
    with log_path.open("wb") as log, subprocess.Popen(
        [executable, "serve"], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as service:
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                installed = installed_models(address)
                if installed is not None:
                    verify_models(installed)
                    yield
                    return
                if service.poll() is not None:
                    break
                time.sleep(0.25)
            raise SystemExit(f"Ollama failed to start. See {log_path}")
        finally:
            stop_started_process(service)


def run_audit(args, output):
    binary = args.peer_binary.resolve()
    if not binary.is_file():
        raise SystemExit(f"Rust executable not found: {binary}. Build it with the command in README.md.")
    with (
        ready_ollama(args.ollama, output),
        subprocess.Popen([str(binary), "0"], stdout=subprocess.PIPE, text=True, cwd=ROOT) as peer,
    ):
        try:
            target = peer.stdout.readline().strip()
            if not re.fullmatch(r"127\.0\.0\.1:[1-9]\d*", target):
                raise SystemExit(f"Rust ArtifactPeer did not report a listen address: {target!r}")
            print(f"Rust ArtifactPeer: {target}\nOllama: {args.ollama}\nRunning the 25-agent audit...", flush=True)
            subprocess.run([
                sys.executable, "benchmarks/release_audit_25.py", "--target", target,
                "--ollama", args.ollama, "--runs", str(args.runs), "--output", str(output),
                "--config", "orchestrator/projection", "orchestrator/revision-cache",
            ], cwd=ROOT, check=True)
        finally:
            stop_started_process(peer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    binary_name = "orchestrator-artifact-peer.exe" if sys.platform == "win32" else "orchestrator-artifact-peer"
    default_binary = next(
        (folder / binary_name for folder in (RUST_TARGET, LOCAL_RUST_TARGET) if (folder / binary_name).is_file()),
        RUST_TARGET / binary_name,
    )
    parser.add_argument("--peer-binary", type=Path, default=default_binary)
    parser.add_argument("--ollama", default=LOCAL_OLLAMA)
    parser.add_argument("--runs", type=int, default=1, help="Number of measured scenarios after warm-up")
    parser.add_argument("--trace", type=Path, help="Render an existing events.jsonl without running services")
    browser = parser.add_mutually_exclusive_group()
    browser.add_argument("--open", dest="open_browser", action="store_true", help="Open the finished viewer")
    browser.add_argument("--no-open", dest="open_browser", action="store_false", help="Print the viewer path only")
    parser.set_defaults(open_browser=True)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least one")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = ROOT / "thesis/out/defense/audit25-live" / stamp
    output.mkdir(parents=True)
    trace = args.trace.resolve() if args.trace else output / "events.jsonl"
    if args.trace is None:
        run_audit(args, output)
    render = [
        "node", "figures/audit25-visuals.cjs", str(trace), str(output), "audit25-demo", "--local-diagram",
    ]
    if args.trace is not None:
        render.append("--replay")
    subprocess.run(render, cwd=ROOT, check=True)
    viewer = (output / "trace.html").as_uri()
    print(f"Trace: {trace}\nOpen in browser: {viewer}")
    if args.open_browser:
        webbrowser.open(viewer)


if __name__ == "__main__":
    main()
