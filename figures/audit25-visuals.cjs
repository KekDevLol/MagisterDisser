const fs = require("node:fs");
const path = require("node:path");

const [tracePath, output, diagramName = "defense-audit25-trace", ...options] = process.argv.slice(2);
if (!tracePath || !output) throw new Error("Usage: node figures/audit25-visuals.cjs EVENTS_JSONL OUTPUT_DIRECTORY");
if (!/^[\w-]+$/.test(diagramName)) throw new Error("Invalid diagram name");
const events = fs.readFileSync(tracePath, "utf8").trim().split(/\r?\n/).map((line) => JSON.parse(line));
const selected = events.filter((event) => event.seed === 0 && event.stage === "measure");
const cacheTrace = selected.filter((event) => event.configuration === "orchestrator/revision-cache");
const totals = cacheTrace.find((event) => event.event === "verdict")?.result;
if (!totals) throw new Error("Measured trace for seed 0 is incomplete");
const altered = cacheTrace.find((event) => event.event === "rust_read").node;
const peers = cacheTrace.filter((event) => event.event === "validated").map((event) => event.node);
const hits = cacheTrace.filter((event) => event.event === "task_cache_hit").map((event) => event.node);
if (new Set([...hits, ...peers]).size !== 25 || hits.length !== totals.cache_hits
    || hits.length + peers.length !== 25) throw new Error("Incomplete node trace for the cached run");
const prime = events.find((event) => event.seed === 0 && event.stage === "prime"
  && event.configuration === "orchestrator/revision-cache" && event.event === "verdict")?.result;
const full = selected.find((event) => event.configuration === "orchestrator/projection"
  && event.event === "verdict")?.result;
const format = (value) => Number(value).toLocaleString("ru-RU", { maximumFractionDigits: 1 });
const escape = (value) => String(value).replace(/[&<>"]/g, (char) => (
  { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[char]
));
const traceData = JSON.stringify(selected).replaceAll("<", "\\u003c");

const html = `<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Локальный аудит релиза · трассировка 25 агентов</title>
<style>
body{font:16px/1.45 system-ui,sans-serif;max-width:1180px;margin:2.5rem auto;padding:0 1.25rem;color:#153245;background:#f5f9fb}
h1{font-size:clamp(1.7rem,4vw,2.7rem);line-height:1.13}button,select{font:inherit;padding:.45rem;background:#fff;color:inherit}
table{width:100%;border-collapse:collapse;table-layout:fixed;margin:1.2rem 0}th,td{text-align:left;padding:.45rem;border-bottom:1px solid #c5d6df}
th:nth-child(1){width:9rem}th:nth-child(2){width:11rem}th:nth-child(4){width:13rem}
.track{background:#e2ebef;height:1rem;position:relative}.bar{position:absolute;height:100%;min-width:2px;background:#1f6772}
.bar.model{background:#2452a4}.bar.task_cache_hit{background:#00836f}.bar.rust_read,.bar.rust_publish,.bar.rust_release{background:#b95823}
.summary{padding:1rem;background:#e0efed}.small{color:#426074}@media(max-width:750px){th:nth-child(4){width:6rem}th:nth-child(1),th:nth-child(2){width:6.5rem}}
.nodes{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.5rem;padding:0;list-style:none}
.nodes li{padding:.35rem .55rem;border-left:4px solid #bd651a;background:#fff2df}
.nodes .hit{border-color:#00836f;background:#e0efed}
</style>
<h1>Аудит допуска конфигураций к релизу</h1>
<p>${options.includes("--replay") ? "Воспроизведение сохранённой трассы." : "Трасса измеренного прогона."} 20 проверяющих, 4 руководителя групп и координатор сверяют записи отчётов. Для допуска требуется не менее 30 измерений и точный результат в каждом.</p>
<p>${prime ? `Вердикт до замены записи — ${escape(prime.verdict.gate)}. После замены — ${escape(totals.verdict.gate)}.` : ""}
Изменённый вход читает <code>${escape(altered)}</code>.
${totals.verdict.reasons.length ? `Причина блокировки — <code>${escape(totals.verdict.reasons.join(", "))}</code>.` : ""}</p>
<h2>25 узлов после замены записи</h2>
<p><strong>${hits.length} из кэша · ${peers.length} пересчитано</strong>
${full ? ` · Полный проход по той же версии — ${format(full.ms)} мс, повтор с кэшем — ${format(totals.ms)} мс.` : ""}</p>
<ul class="nodes">${[...hits, ...peers].sort((a,b) => {
  const rank = (name) => name.startsWith("review_") ? 0 : name.startsWith("lead_") ? 1 : 2;
  return rank(a) - rank(b) || a.localeCompare(b);
}).map((node) => `<li class="${hits.includes(node) ? "hit" : "rerun"}"><code>${escape(node)}</code> · ${hits.includes(node) ? "из кэша" : "пересчитан"}</li>`).join("")}</ul>
<h2>Трасса операций</h2>
<label for="config">Конфигурация</label> <select id="config"></select>
<label for="kind">Операции</label> <select id="kind"></select>
<div class="summary" id="summary" aria-live="polite"></div>
<table><thead><tr><th>Узел</th><th>Событие</th><th>Шкала прогона, мс</th><th>Начало → конец</th></tr></thead><tbody id="rows"></tbody></table>
<p class="small">Трасса начинается с публикации пакета. В измеряемую задержку входит публикация, а освобождение ссылки происходит после вердикта. Модельный KV-кэш и TaskCache учитываются раздельно.</p>
<script>
const data = ${traceData};
const kinds={model:"Вызов модели",rust_read:"Чтение Rust",rust_publish:"Публикация Rust",rust_release:"Освобождение Rust",
  task_cache_hit:"Попадание TaskCache",validated:"Проверка результата",verdict:"Вердикт"};
const cfg=document.querySelector("#config"), kind=document.querySelector("#kind"), body=document.querySelector("#rows");
const number=(n)=>Number(n).toLocaleString("ru-RU",{maximumFractionDigits:2});
function option(select,key,label){ const item=document.createElement("option");item.value=key;item.textContent=label;select.append(item); }
for(const name of new Set(data.map(row=>row.configuration))) option(cfg,name,name);
cfg.value="orchestrator/revision-cache";
option(kind,"all","Все");
for(const [key,label] of Object.entries(kinds)) option(kind,key,label);
function render(){
  const rows=data.filter(row=>row.configuration===cfg.value);
  const maximum=Math.max(...rows.map(row=>row.end_ms));
  const result=rows.find(row=>row.event==="verdict").result;
  document.querySelector("#summary").textContent=result.verdict.gate+" · "+number(result.ms)+
    " мс · "+result.cache_hits+" попаданий TaskCache · "+result.rust_reads+" чтений Rust · "+
    result.model_calls+" вызовов LLM · "+(result.kv_cached_tokens ?? "нет измерения")+" токенов KV-кэша";
  body.replaceChildren();
  for(const entry of rows.filter(row=>kind.value==="all"||row.event===kind.value).sort((a,b)=>a.start_ms-b.start_ms)){
    const row=body.insertRow();
    row.insertCell().textContent=entry.node;
    row.insertCell().textContent=kinds[entry.event];
    const track=document.createElement("div");track.className="track";
    const bar=document.createElement("div");bar.className="bar "+entry.event;
    bar.style.left=(100*entry.start_ms/maximum)+"%";
    bar.style.width=(100*(entry.end_ms-entry.start_ms)/maximum)+"%";
    bar.title=JSON.stringify(entry);track.append(bar);row.insertCell().append(track);
    row.insertCell().textContent=number(entry.start_ms)+" → "+number(entry.end_ms);
  }
}
cfg.onchange=render;kind.onchange=render;render();
</script></html>`;
fs.mkdirSync(output, { recursive: true });
fs.writeFileSync(path.join(output, "trace.html"), html);

const vertices = [
  ["publish", "Публикация пакета\nRust ArtifactPeer", 380, 0, 360, 65, "rounded=0"],
  ["cache", "Есть результат\nдля этих входов?", 415, 105, 290, 143, "rhombus"],
  ["hit", `${totals.cache_hits} готовых выходов\nиз TaskCache`, 15, 308, 308, 88, "rounded=0"],
  ["miss", `${totals.rust_reads} чтение поля ${altered}\nRust / gRPC + Protobuf`, 741, 283, 369, 86, "rounded=0"],
  ["llm", `Пересчёт: ${peers.join(", ")}\nOllama: ${totals.model_calls} вызовов\nKV-кэш: ${totals.kv_cached_tokens} токенов`, 741, 421, 369, 117, "rounded=0"],
  ["verdict", `Вердикт ${totals.verdict.gate}\n${format(totals.ms)} мс`, 380, 588, 360, 90, "shape=parallelogram;perimeter=parallelogramPerimeter"],
];
const nodes = vertices.map(([id,text,x,y,w,h,style]) => `<mxCell id="${id}" value="${escape(text.replaceAll("\n","<br>"))}" vertex="1" parent="1" style="html=1;whiteSpace=wrap;fontFamily=Arial;fontSize=23;strokeColor=#164452;strokeWidth=2;fillColor=#F0F7F9;${style};"><mxGeometry x="${x}" y="${y}" width="${w}" height="${h}" as="geometry"/></mxCell>`);
const edges = [
  ["publish", "cache", ""], ["cache", "hit", "совпадение"], ["cache", "miss", "изменился вход"],
  ["miss", "llm", ""], ["hit", "verdict", "результаты зависимостей"], ["llm", "verdict", "новые результаты"],
].map(([a,b,label],i)=>`<mxCell id="e${i}" value="${label}" source="${a}" target="${b}" edge="1" parent="1" style="edgeStyle=orthogonalEdgeStyle;endArrow=block;endFill=1;html=1;fontFamily=Arial;fontSize=19;labelBackgroundColor=#FFFFFF;strokeColor=#164452;"><mxGeometry relative="1" as="geometry"/></mxCell>`);
const diagram = `<mxfile host="app.diagrams.net"><diagram id="audit25" name="Аудит 25 агентов"><mxGraphModel page="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>${nodes.join("\n")}${edges.join("\n")}</root></mxGraphModel></diagram></mxfile>\n`;
fs.writeFileSync(path.join(options.includes("--local-diagram") ? output : __dirname, diagramName + ".drawio"), diagram);
