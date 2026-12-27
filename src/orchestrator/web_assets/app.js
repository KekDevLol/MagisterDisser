const form = document.querySelector("#run");
const lead = document.querySelector("#coordinator");
const workers = document.querySelector("#workers");
const submit = document.querySelector("#submit");
const errorBox = document.querySelector("#error");
const output = document.querySelector("#output");
const status = document.querySelector("#status");
const empty = document.querySelector("#empty");
const results = document.querySelector("#results");
const taskList = document.querySelector("#tasks");
let agents = [];
const enabled = new Map();

function el(tag, text, className) {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function refreshWorkers() {
  workers.replaceChildren();
  for (const agent of agents.filter((agent) => agent.id !== lead.value)) {
    const label = el("label", "", "worker");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = agent.id;
    checkbox.checked = enabled.get(agent.id) ?? true;
    checkbox.addEventListener("change", () => {
      enabled.set(agent.id, checkbox.checked);
      submit.disabled = !workers.querySelector("input:checked");
    });
    const info = el("div");
    info.append(el("strong", agent.title), el("span", agent.instruction));
    label.append(checkbox, info);
    workers.append(label);
  }
  submit.disabled = !workers.querySelector("input:checked");
}

lead.addEventListener("change", refreshWorkers);

async function loadTeam() {
  try {
    const response = await fetch("/api/team");
    if (!response.ok) throw new Error("Не удалось загрузить команду.");
    const data = await response.json();
    agents = data.agents;
    document.querySelector("#mode").textContent = data.mode === "model" ? "Модели подключены" : "Демо · локально";
    for (const agent of agents) {
      const option = el("option", agent.title);
      option.value = agent.id;
      lead.append(option);
    }
    refreshWorkers();
    for (const graph of data.graphs) {
      const option = el("option", graph.name);
      option.value = graph.id;
      scenario.append(option);
    }
    scenario.disabled = false;
    scenarioSubmit.disabled = false;
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const selection = Array.from(workers.querySelectorAll("input:checked"), (item) => item.value);
  if (!selection.length) return;
  const inputs = [...form.querySelectorAll("textarea, select, input, button")];
  inputs.forEach((item) => { item.disabled = true; });
  errorBox.hidden = true;
  output.setAttribute("aria-busy", "true");
  status.textContent = "Команда работает";
  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        goal: document.querySelector("#goal").value,
        coordinator: lead.value,
        workers: selection,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Запуск завершился ошибкой.");
    taskList.replaceChildren();
    for (const { assignment, result } of data.tasks) {
      const item = el("li", "", "task");
      const details = el("details");
      const agent = agents.find((entry) => entry.id === assignment.agent);
      details.open = true;
      details.append(
        el("summary", assignment.task),
        el("p", (agent?.title ?? assignment.agent) + " · " + assignment.id, "meta"),
        el("p", assignment.dependencies.length
          ? "Входы: " + assignment.dependencies.join(", ")
          : "Независимая задача"),
        el("div", result, "response"),
      );
      item.append(details);
      taskList.append(item);
    }
    document.querySelector("#summary").textContent = data.summary;
    empty.hidden = true;
    results.hidden = false;
    status.textContent = data.coordinator + " · завершено";
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
    status.textContent = "Ошибка запуска";
  } finally {
    inputs.forEach((item) => { item.disabled = false; });
    output.setAttribute("aria-busy", "false");
  }
});

const scenarioForm = document.querySelector("#scenario-form");
const scenario = document.querySelector("#scenario");
const scenarioSubmit = document.querySelector("#scenario-submit");
const scenarioRuns = document.querySelector("#scenario-runs");
const scenarioStatus = document.querySelector("#scenario-status");
const scenarioResult = document.querySelector("#scenario-result");
const runs = document.querySelector("#runs");

scenario.addEventListener("change", () => {
  scenarioRuns.hidden = scenario.value !== "bench";
  runs.disabled = scenarioRuns.hidden;
});
runs.disabled = true;

scenarioForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const payload = { scenario: scenario.value, runs: runs.valueAsNumber };
  const controls = [scenario, scenarioSubmit, runs];
  controls.forEach((item) => { item.disabled = true; });
  scenarioResult.hidden = true;
  scenarioStatus.textContent = "Сценарий выполняется";
  try {
    const response = await fetch("/api/scenario", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    scenarioResult.textContent = payload.scenario === "bench"
      ? "Прогонов: " + data.runs + " · p50: " + (data.p50_ns / 1e6).toFixed(3) + " мс"
      : data.graph.map(({ id, dependencies, output_type }) => {
          const edge = dependencies.length ? dependencies.join(", ") + " → " : "";
          const type = output_type ? " [" + output_type + "]" : "";
          return edge + id + type + ": " + data.results[id];
        }).join("\n")
        + "\n\nКэш: " + data.cache.hits + " попаданий, " + data.cache.misses + " промахов";
    scenarioResult.hidden = false;
    scenarioStatus.textContent = "Сценарий завершён";
  } catch (error) {
    scenarioStatus.textContent = error.message;
  } finally {
    controls.forEach((item) => { item.disabled = false; });
    runs.disabled = scenarioRuns.hidden;
  }
});

loadTeam();
