"""Generate a native n8n audit DAG and bridge only its agent calls."""

import asyncio
import json
from argparse import ArgumentParser
from contextlib import asynccontextmanager
from hmac import compare_digest
from pathlib import Path
from secrets import token_urlsafe
from uuid import NAMESPACE_URL, uuid4, uuid5


def build_workflow(graph, callback):
    nodes, connections = [], {}

    def node(name, kind, version, position, parameters, **options):
        nodes.append({
            "id": str(uuid5(NAMESPACE_URL, f"release-audit-25/{name}")),
            "name": name, "type": f"n8n-nodes-base.{kind}", "typeVersion": version,
            "position": list(position), "parameters": parameters, **options,
        })

    def connect(source, target, index=0):
        lane = connections.setdefault(source, {"main": [[]]})["main"][0]
        lane.append({"node": target, "type": "main", "index": index})

    def result_of(name):
        return f"$('{name}').first().json.output"

    node("Start", "webhook", 2, (0, 0), {
        "httpMethod": "POST", "path": "release-audit-25", "responseMode": "responseNode",
    }, webhookId=str(uuid5(NAMESPACE_URL, "release-audit-25/webhook")))
    for i, (name, parents) in enumerate(graph.items()):
        x = 440 if not parents else 920 if name != "release" else 1400
        y = i * 120 if not parents else (i - 20) * 600 + 240 if name != "release" else 960
        if parents:
            merge = "join_" + name
            node(merge, "merge", 3.2, (x - 240, y), {"mode": "append", "numberInputs": len(parents)})
            for index, parent in enumerate(parents):
                connect(parent, merge, index)
            connect(merge, name)
        else:
            connect("Start", name)
        inputs = "[" + ", ".join(map(result_of, parents)) + "]"
        body = f"={{{{ {{run: $('Start').first().json.body.run, node: '{name}', inputs: {inputs}}} }}}}"
        node(name, "httpRequest", 4.2, (x, y), {
            "method": "POST", "url": callback, "sendHeaders": True, "headerParameters": {"parameters": [
                {"name": "Authorization", "value": "={{ 'Bearer ' + $('Start').first().json.body.token }}"},
                {"name": "Connection", "value": "close"},
            ]},
            "sendBody": True, "specifyBody": "json", "jsonBody": body, "options": {"timeout": 3000},
        }, executeOnce=True, retryOnFail=True, maxTries=3, waitBetweenTries=250)

    result = ", ".join(f"{name}: {result_of(name)}" for name in graph)
    node("Return audit", "respondToWebhook", 1.4, (1650, 960), {
        "respondWith": "json", "responseBody": f"={{{{ {{{result}}} }}}}", "options": {},
    })
    connect("release", "Return audit")
    return {
        "id": "Audit25PlatformLocal", "name": "Release evidence audit · 25 agents",
        "versionId": str(uuid5(NAMESPACE_URL, "release-audit-25/version")),
        "active": False, "nodes": nodes, "connections": connections,
        "settings": {"executionOrder": "v1", "saveDataSuccessExecution": "none",
                     "saveDataErrorExecution": "none", "saveManualExecutions": False},
    }


@asynccontextmanager
async def n8n_runner(graph, client, webhook, address, port):
    token = token_urlsafe(32)
    callbacks = {}
    pending = {}
    reader, writer = await asyncio.open_connection(address, port, limit=1 << 20)

    async def dispatch(request):
        status, body = await respond(request)
        writer.write((json.dumps({"id": request["id"], "status": status, "body": body}) + "\n").encode())
        await writer.drain()

    async def respond(request):
        if not compare_digest(request.get("authorization", ""), "Bearer " + token):
            return 404, {"error": "unknown audit run"}
        try:
            data = json.loads(request["payload"])
            name, inputs, run_id = data["node"], data["inputs"], data["run"]
            if (run_id not in callbacks or name not in graph or not isinstance(inputs, list)
                    or len(inputs) != len(graph[name]) or any(not isinstance(value, str) for value in inputs)):
                raise ValueError("Invalid node or input list")
        except (ValueError, KeyError, TypeError):
            return 400, {"error": "invalid audit node or inputs"}
        key = (run_id, name)
        expected_inputs = tuple(inputs)
        if key not in pending:
            pending[key] = expected_inputs, asyncio.create_task(callbacks[run_id](name, expected_inputs))
        first_inputs, task = pending[key]
        if first_inputs != expected_inputs:
            return 409, {"error": "retry changed audit inputs"}
        try:
            return 200, {"node": name, "output": await asyncio.shield(task)}
        except Exception:  # noqa: BLE001 - return a bounded error to the workflow engine.
            return 502, {"error": "audit agent failed"}

    async def listen():
        async with asyncio.TaskGroup() as group:
            while line := await reader.readline():
                group.create_task(dispatch(json.loads(line)))

    async def run(execute):
        run_id = uuid4().hex
        callbacks[run_id] = execute
        try:
            response = await client.post(webhook, json={"run": run_id, "token": token},
                                         headers={"Connection": "close"})
            response.raise_for_status()
            if not response.content:
                raise RuntimeError(f"n8n returned {response.status_code} without an audit JSON response")
            return response.json()
        finally:
            callbacks.pop(run_id)
            for name in graph:
                item = pending.pop((run_id, name), None)
                if item and not item[1].done():
                    item[1].cancel()

    listener = asyncio.create_task(listen())
    try:
        yield run
    finally:
        writer.close()
        await writer.wait_closed()
        await listener


if __name__ == "__main__":
    from release_audit_25 import DAG

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--callback", default="http://127.0.0.1:18765/agent")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(build_workflow(DAG, args.callback), indent=2) + "\n", encoding="utf-8")
