import argparse
import asyncio
import json
import re
import sys
from importlib.metadata import version
from pathlib import Path

import yaml

from orchestrator.model_adapters import length, uppercase
from orchestrator.orchestration import Orchestrator
from orchestrator.orchestration.checkpoint import open_checkpoint
from orchestrator.scenarios import DEMO, benchmark, parse_graph, run_graph
from orchestrator.transport.rpc import batch_server


async def serve_batches(host: str, port: int) -> None:
    async with batch_server(f"{host}:{port}") as (server, actual_port):
        print(f"{host}:{actual_port}", flush=True)
        await server.wait_for_termination()


def main() -> None:
    parser = argparse.ArgumentParser(prog="orchestrator")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("graph", type=Path)
    run.add_argument("--checkpoint", type=Path, help="SQLite file for a resumable run")
    run.add_argument("--max-parallel", type=int, help="Maximum number of executing DAG nodes")
    run.add_argument("--cache-stats", action="store_true", help="Report task cache metrics on stderr")
    commands.add_parser("demo")
    commands.add_parser("doctor")
    web = commands.add_parser("web")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    web.add_argument("--model")
    web.add_argument("--max-model-calls", type=int, help="Shared limit for concurrent model calls")
    web.add_argument("--api-key-env")
    web.add_argument("--team-config", type=Path)
    web.add_argument("--graph-file", action="append", type=Path, default=[])
    serve = commands.add_parser("transport-server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=50051)
    bench = commands.add_parser("bench")
    bench.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    engine = Orchestrator({"uppercase": uppercase, "length": length})
    try:
        if args.command == "web":
            from orchestrator.web import serve as serve_web

            serve_web(
                args.port, args.base_url, args.model, args.api_key_env, args.team_config, args.graph_file,
                max_model_calls=args.max_model_calls,
            )
            return
        if args.command == "transport-server":
            asyncio.run(serve_batches(args.host, args.port))
            return
        if args.command == "doctor":
            result = {"status": "ok", "agents": ["uppercase", "length"]}
        elif args.command == "bench":
            if args.runs < 30:
                parser.error("--runs must be at least 30")
            result = asyncio.run(benchmark(engine, args.runs))
        elif args.command == "run":
            source = args.graph.read_text(encoding="utf-8")
            graph, tasks = parse_graph(source)
            if args.checkpoint is None:
                result, metrics = asyncio.run(run_graph(graph, tasks, max_parallel=args.max_parallel))
            else:
                namespace = version("thesis-agent-orchestrator") + "\n" + source
                with open_checkpoint(args.checkpoint, tasks, namespace=namespace) as checkpoint:
                    result, metrics = asyncio.run(run_graph(
                        graph, tasks, checkpoint=checkpoint, max_parallel=args.max_parallel,
                    ))
            if args.cache_stats:
                print(json.dumps({
                    "hits": metrics.hits, "misses": metrics.misses, "hit_rate": metrics.hit_rate,
                }), file=sys.stderr)
        else:
            result = asyncio.run(engine.run(DEMO))
    except KeyboardInterrupt:
        return
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, re.error, yaml.YAMLError) as error:
        parser.error(str(error))
    except ExceptionGroup as error:
        cause = error.exceptions[0]
        parser.error(f"Agent execution failed: {str(cause) or type(cause).__name__}")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
