// Relay local n8n HTTP calls over one connection initiated by the Windows benchmark.
const { createServer: httpServer } = require("node:http");
const { createServer: tcpServer } = require("node:net");
const { createInterface } = require("node:readline");

const pending = new Map();
let active;
let sequence = 0;

tcpServer((socket) => {
  if (active) {
    socket.end();
    return;
  }
  active = socket;
  socket.setNoDelay(true);
  const lines = createInterface({ input: socket, crlfDelay: Infinity });
  lines.on("line", (line) => {
    const reply = JSON.parse(line);
    pending.get(reply.id)?.(reply.status, reply.body);
  });
  socket.on("error", () => socket.destroy());
  socket.on("close", () => {
    active = undefined;
    for (const complete of pending.values()) complete(503, { error: "audit driver disconnected" });
  });
}).listen(18766, "0.0.0.0");

httpServer((request, response) => {
  const finish = (status, body) => {
    response.writeHead(status, { "Content-Type": "application/json", "Connection": "close" });
    response.end(JSON.stringify(body));
  };
  if (request.method !== "POST" || request.url !== "/agent") return finish(404, { error: "unknown endpoint" });
  if (!active) return finish(503, { error: "audit driver unavailable" });
  let bytes = 0;
  const chunks = [];
  request.on("data", (chunk) => {
    bytes += chunk.length;
    if (bytes > 65536) request.destroy();
    else chunks.push(chunk);
  });
  request.on("end", () => {
    const id = ++sequence;
    const complete = (status, body) => {
      pending.delete(id);
      clearTimeout(timer);
      if (!response.destroyed) finish(status, body);
    };
    const timer = setTimeout(() => complete(504, { error: "agent timeout" }), 2500);
    pending.set(id, complete);
    if (!active) return complete(503, { error: "audit driver unavailable" });
    active.write(JSON.stringify({
      id, authorization: request.headers.authorization,
      payload: Buffer.concat(chunks).toString("utf8"),
    }) + "\n");
  });
}).listen(18765, "127.0.0.1");
