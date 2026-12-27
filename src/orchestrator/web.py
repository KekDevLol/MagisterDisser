"""Loopback web console for coordinated team runs."""

import asyncio
import json
import logging
import re
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import yaml

from orchestrator.model_adapters.chat import ChatCompletions
from orchestrator.model_adapters.resilience import CircuitBreaker
from orchestrator.observability import active_run
from orchestrator.observability.otlp import otlp_tracer
from orchestrator.orchestration import Agent
from orchestrator.orchestration.admission import ModelAdmission
from orchestrator.orchestration.evidence import resolve_evidence
from orchestrator.orchestration.runs import RunCapacityError, Runs
from orchestrator.orchestration.team import IDENTIFIER, run_team
from orchestrator.scenarios import (
    DEMO,
    benchmark,
    configured_engine,
    parse_graph,
    run_graph,
)

ROLES = {
    "lead": {"title": "Руководитель", "instruction": "Согласуй план и сформулируй итог."},
    "analyst": {"title": "Аналитик", "instruction": "Разбери цель, ограничения и критерии результата."},
    "specialist": {"title": "Исполнитель", "instruction": "Подготовь практическое решение по поручению."},
    "reviewer": {"title": "Ревьюер", "instruction": "Проверь результаты и укажи конкретные пробелы."},
}
MAX_REQUEST_BYTES = 32768
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}


def load_team(path: Path | None) -> dict:
    if path is None:
        return ROLES
    roster = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(roster, dict) or not 2 <= len(roster) <= 12:
        raise ValueError("Конфигурация команды должна содержать от 2 до 12 агентов.")
    for name, profile in roster.items():
        if (
            not isinstance(name, str) or not IDENTIFIER.fullmatch(name)
            or not isinstance(profile, dict)
            or any(not isinstance(profile.get(key), str) or not profile[key].strip()
                   for key in ("title", "instruction"))
        ):
            raise ValueError("Для агента нужны ASCII ID, title и instruction.")
        if "model" in profile and (not isinstance(profile["model"], str) or not profile["model"].strip()):
            raise ValueError(f"Неверная модель профиля {name}.")
    return roster


class TeamConsole:
    def __init__(
        self, roster: dict, base_url: str, model: str | None, api_key_env: str | None,
        graph_files: tuple[Path, ...] = (), *, max_model_calls: int | None = None,
    ) -> None:
        self.model_slots = ModelAdmission(max_model_calls) if max_model_calls is not None else None
        self.runs = Runs()
        self.provider_breaker = CircuitBreaker()
        self.roster = roster
        self.graph_files = {str(index): path for index, path in enumerate(graph_files)}
        self.trust_env = urlsplit(base_url).hostname not in {"localhost", "127.0.0.1", "::1"}
        self.base_url = base_url
        self.model = model
        self.api_key_env = api_key_env
        self.live = bool(model or any(profile.get("model") for profile in roster.values()))
        if self.live and any(not (profile.get("model") or model) for profile in roster.values()):
            raise ValueError("Задайте модель каждому профилю или общую модель через --model.")

    def manifest(self) -> dict:
        return {
            "graphs": [{"id": key, "name": path.name} for key, path in self.graph_files.items()],
            "mode": "model" if self.live else "demo",
            "agents": [{"id": name, "title": profile["title"], "instruction": profile["instruction"]}
                       for name, profile in self.roster.items()],
        }

    async def run_scenario(self, payload: object) -> dict:
        if not isinstance(payload, dict) or not isinstance(payload.get("scenario"), str):
            raise TypeError("Выберите сценарий.")
        scenario = payload["scenario"]
        if scenario == "bench":
            runs = payload.get("runs", 30)
            if type(runs) is not int or not 30 <= runs <= 1000:
                raise ValueError("Введите число прогонов от 30 до 1000.")
            return await benchmark(configured_engine({}), runs)
        return await self._run_scenario_graph(scenario)

    async def start_run(self, payload: object) -> dict:
        if not isinstance(payload, dict) or not isinstance(payload.get("scenario"), str):
            raise TypeError("Выберите сценарий.")
        scenario = payload["scenario"]
        if scenario != "demo" and scenario not in self.graph_files:
            raise ValueError("Сценарий недоступен.")
        return self.runs.start(partial(self._run_scenario_graph, scenario))

    async def _run_scenario_graph(self, scenario: str) -> dict:
        if scenario == "demo":
            graph, tasks = {}, list(DEMO)
        elif scenario in self.graph_files:
            graph, tasks = parse_graph(self.graph_files[scenario].read_text(encoding="utf-8"))
        else:
            raise ValueError("Сценарий недоступен.")
        results, metrics = await run_graph(graph, tasks, model_slots=self.model_slots)
        telemetry_context = active_run.get()
        if telemetry_context is not None:
            telemetry_context[0].record_cache(metrics.hits, metrics.misses)
        contracts = graph.get("ontology", {}).get("tasks", {})
        return {
            "results": results,
            "cache": {**asdict(metrics), "hit_rate": metrics.hit_rate},
            "graph": [
                {"id": task.id, "agent": task.agent, "dependencies": task.dependencies,
                 "output_type": contracts.get(task.id, {}).get("output")}
                for task in tasks
            ],
        }

    async def assess_evidence(self, payload: object) -> dict:
        if not isinstance(payload, dict) or not isinstance(payload.get("scenario"), str):
            raise TypeError("Select a registered scenario")
        path = self.graph_files.get(payload["scenario"])
        if path is None:
            raise ValueError("Scenario is unavailable")
        graph, tasks = parse_graph(path.read_text(encoding="utf-8"))

        async def execute(selected, deadline):
            results, _ = await run_graph(graph, selected, model_slots=self.model_slots, deadline=deadline)
            return results

        return await resolve_evidence(
            graph.get("evidence"), payload.get("evidence", {}), tasks, execute,
            deadline_seconds=payload.get("deadline_seconds", 30), preview=payload.get("preview", False),
            source_revisions=payload.get("source_revisions"), strategy=payload.get("strategy"),
        )

    def connect(self, name: str, client: httpx.AsyncClient | None = None) -> Agent:
        profile = self.roster[name]
        if self.live:
            adapter = ChatCompletions(
                self.base_url, profile.get("model") or self.model,
                self.api_key_env, timeout_seconds=40, max_tokens=1400,
                trust_env=self.trust_env,
                breaker=self.provider_breaker,
            )

            async def invoke(inputs: tuple[str, ...]) -> str:
                async with self.model_slots.slot() if self.model_slots is not None else nullcontext():
                    return (await adapter.complete((profile["instruction"], *inputs), client=client)).text

            return invoke

        async def demo_worker(inputs: tuple[str, ...]) -> str:
            item = json.loads(inputs[0])
            previous = ", ".join(item["dependency_results"])
            suffix = f" Получены результаты: {previous}." if previous else ""
            return f"{profile['title']}: {item['assignment']}.{suffix}"

        return demo_worker

    async def dispatch(self, payload: object) -> dict:
        if self.live:
            async with httpx.AsyncClient(trust_env=self.trust_env) as client:
                return await self._run_team(payload, client)
        return await self._run_team(payload)

    async def _run_team(self, payload: object, client: httpx.AsyncClient | None = None) -> dict:
        if not isinstance(payload, dict):
            raise TypeError("Ожидается объект с целью и командой.")
        goal, lead, selected = (payload.get(key) for key in ("goal", "coordinator", "workers"))
        if (
            not isinstance(goal, str) or not isinstance(lead, str) or lead not in self.roster
            or not isinstance(selected, list) or not selected
            or not all(isinstance(name, str) and name in self.roster and name != lead for name in selected)
            or len(set(selected)) != len(selected)
        ):
            raise ValueError("Выберите координатора и хотя бы одного отдельного исполнителя.")
        workers = {name: self.connect(name, client) for name in selected}
        if self.live:
            coordinator = self.connect(lead, client)
        else:
            async def coordinator(inputs: tuple[str, ...]) -> str:
                instruction, context = inputs
                if instruction.startswith("Раздели"):
                    return json.dumps([
                        {"id": "analysis", "agent": selected[0],
                         "task": "Сформулировать критерии результата", "dependencies": []},
                        {"id": "proposal", "agent": selected[min(1, len(selected) - 1)],
                         "task": "Подготовить план работ и ресурсы", "dependencies": []},
                        {"id": "review", "agent": selected[-1],
                         "task": "Свести план и проверить критерии",
                         "dependencies": ["analysis", "proposal"]},
                    ], ensure_ascii=False)
                report = json.loads(context)["report"]
                return "Демонстрационный прогон завершён.\n" + "\n".join(
                    "• " + item["result"] for item in report
                )
        roles = {name: self.roster[name]["instruction"] for name in workers}
        return await run_team(
            goal, coordinator, workers, coordinator_name=self.roster[lead]["title"], roles=roles,
        )


class ConsoleHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, console: TeamConsole, loop: asyncio.AbstractEventLoop | None = None, **kwargs):
        self.console = console
        self.loop = loop
        super().__init__(*args, **kwargs)

    def _reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, body: dict) -> None:
        self._reply(status, json.dumps(body, ensure_ascii=False).encode(), "application/json")

    def _same_site(self) -> bool:
        host = self.headers.get("Host", "")
        if not re.fullmatch(r"(localhost|127\.0\.0\.1)(:\d+)?", host, re.IGNORECASE):
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == "http://" + host

    def do_GET(self) -> None:
        if not self._same_site():
            self._json(403, {"error": "Откройте интерфейс через loopback."})
        elif self.path == "/api/team":
            self._json(200, self.console.manifest())
        elif self.path.startswith("/api/runs/"):
            self._run_status()
        elif self.path == "/metrics" and self.loop is not None:
            metrics = asyncio.run_coroutine_threadsafe(self.console.runs.telemetry.prometheus(), self.loop)
            self._reply(200, metrics.result().encode(), "text/plain; version=0.0.4")
        elif self.path in STATIC:
            name, kind = STATIC[self.path]
            self._reply(200, files("orchestrator.web_assets").joinpath(name).read_bytes(), kind)
        else:
            self._json(404, {"error": "Страница не найдена."})

    def do_DELETE(self) -> None:
        if not self._same_site():
            self._json(403, {"error": "Откройте интерфейс через loopback."})
            return
        self._run_status(cancel=True)

    def _run_status(self, *, cancel: bool = False) -> None:
        match = re.fullmatch(r"/api/runs/([0-9a-f]{32})", self.path)
        if match is None or self.loop is None:
            self._json(404, {"error": "Запуск не найден."})
            return
        try:
            status = self.console.runs.status(match[1], cancel=cancel)
            result = asyncio.run_coroutine_threadsafe(status, self.loop).result()
        except KeyError:
            self._json(404, {"error": "Запуск не найден."})
        else:
            self._json(200, result)

    def do_POST(self) -> None:
        if not self._same_site():
            self._json(403, {"error": "Откройте интерфейс через loopback."})
            return
        routes = {"/api/run": self.console.dispatch, "/api/scenario": self.console.run_scenario,
                  "/api/evidence": self.console.assess_evidence}
        if self.loop is not None:
            routes["/api/runs"] = self.console.start_run
        dispatch = routes.get(self.path)
        if dispatch is None:
            self._json(404, {"error": "Маршрут не найден."})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Используйте application/json."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                raise ValueError("Недопустимый размер запроса.")
            self.connection.settimeout(10)
            payload = json.loads(self.rfile.read(length))
            if self.loop is None:
                result = asyncio.run(dispatch(payload))
            else:
                result = asyncio.run_coroutine_threadsafe(dispatch(payload), self.loop).result()
            self._json(202 if self.path == "/api/runs" else 200, result)
        except (TypeError, ValueError, RecursionError, KeyError, re.error, yaml.YAMLError) as error:
            self._json(400, {"error": str(error)})
        except TimeoutError:
            self._json(504, {"error": "Превышено время выполнения команды."})
        except RunCapacityError as error:
            self._json(503, {"error": str(error)})
        except (OSError, RuntimeError) as error:
            self._json(502, {"error": str(error)})
        except ExceptionGroup as error:
            cause = error.exceptions[0]
            message = str(cause) if isinstance(cause, ValueError) else type(cause).__name__
            self._json(502, {"error": "Ошибка исполнителя. " + message})


def serve(
    port: int, base_url: str, model: str | None, api_key_env: str | None,
    config: Path | None, graph_files: list[Path] | None = None,
    *, max_model_calls: int | None = None,
) -> None:
    logging.getLogger("orchestrator.observability").setLevel(logging.INFO)
    logging.basicConfig(format="%(message)s")
    console = TeamConsole(
        load_team(config), base_url, model, api_key_env, tuple(graph_files or ()),
        max_model_calls=max_model_calls,
    )

    async def run_server() -> None:
        handler = partial(ConsoleHandler, console=console, loop=asyncio.get_running_loop())
        with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
            print(f"http://127.0.0.1:{server.server_port}", flush=True)
            try:
                await asyncio.to_thread(server.serve_forever)
            finally:
                await asyncio.to_thread(server.shutdown)

    with otlp_tracer() as tracer:
        console.runs.telemetry.tracer = tracer
        asyncio.run(run_server())
