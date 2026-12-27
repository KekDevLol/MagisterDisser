const fs = require("node:fs");
const path = require("node:path");
const agents = [];
for (let section = 0; section < 3; section++) {
  const dependencies = [];
  for (let slot = 0; slot < 4; slot++) {
    const id = `Read${section + 1}${slot + 1}`;
    dependencies.push(id);
    agents.push({ id, model: "qwen3:0.6b", dependencies: [], section, slot, limit: 16 });
  }
  agents.push({ id: `Review${section + 1}`, model: "qwen3:1.7b", dependencies, section, limit: 40 });
}
agents.push({ id: "Coordinator", model: "qwen3:1.7b", dependencies: ["Review1","Review2","Review3"], limit: 72 });
const node = (name, type, typeVersion, position, parameters) => ({
  id: name, name, type: "n8n-nodes-base." + type, typeVersion, position, parameters,
});
const nodes = [node("Input", "webhook", 2, [0,0], {
  httpMethod: "POST", path: "large-team", responseMode: "lastNode", responseData: "firstEntryJson",
})];
nodes[0].webhookId = "f46f8285-ec64-4b88-a227-a34d9a4eb910";
const connections = {};
function connect(from, to, index = 0) {
  (connections[from] ??= {main: [[]]}).main[0].push({node:to, type:"main", index});
}
for (const agent of agents) {
  const {id,dependencies,section,slot,model,limit} = agent;
  const y = section === undefined ? 420 : section * 340 + (slot ?? 1) * 80;
  const x = slot !== undefined ? 240 : section !== undefined ? 750 : 1260;
  if (dependencies.length) {
    const merge = "Join" + id;
    nodes.push(node(merge, "merge", 3.2, [x - 240,y], {mode:"append",numberInputs:dependencies.length}));
    dependencies.forEach((parent, index) => connect(parent, merge, index));
    connect(merge,id);
  } else connect("Input",id);
  const read = (name) => "$('" + name + "').first().json.message.content.trim()";
  const input = dependencies.length
    ? "[" + dependencies.map(read).join(",") + "].join('\\n')"
    : "$('Input').first().json.body.documents." + id;
  const request = "={{ JSON.stringify({model:" + JSON.stringify(model)
    + ",stream:false,think:false,options:{temperature:0,num_ctx:2048,num_predict:" + limit
    + ",seed:$('Input').first().json.body.seed},messages:[{role:'user',content:$('Input').first().json.body.prompts."
    + id + "+'\\n'+(" + input + ")}]}) }}";
  nodes.push(node(id,"httpRequest",4.2,[x,y],{
    method:"POST",url:"http://host.docker.internal:11434/api/chat",sendBody:true,
    specifyBody:"json",jsonBody:request,options:{timeout:120000},
  }));
}
nodes.push(node("Collect","code",2,[1500,420],{
  jsCode:"const result = {};\n"
  + agents.map(({id}) => "result." + id + " = $('" + id + "').first().json;").join("\n")
  + "\nreturn [{json:result}];",
}));
connect("Coordinator","Collect");
const workflow = {
  id:"LargeTeamV10Local",name:"Large team benchmark",
  versionId:"9e5d89eb-5749-45a5-bf92-78062ebe3a8c",active:false,nodes,connections,
  settings:{executionOrder:"v1",saveDataSuccessExecution:"none"},
};
const revision = {
  ...workflow,
  id: "LargeTeamRevLocal",
  name: "Large team revision benchmark",
  versionId: "452134a5-c8b5-44af-91cc-e7070386c248",
  nodes: [
    {...nodes[0], webhookId: "902cc8f7-ab30-4364-bb20-335e9b73f93a",
      parameters: {...nodes[0].parameters, path: "large-team-revision"}},
    node("Select", "code", 2, [240, 0], {
      jsCode: `const {requests, previous = {}} = $input.first().json.body;
return Object.entries(requests)
  .filter(([name, request]) => previous[name]?.key !== JSON.stringify(request))
  .map(([name, request]) => ({json: {name, request}}));`,
    }),
    node("Extract", "httpRequest", 4.2, [480, 0], {
      method: "POST", url: "http://host.docker.internal:11434/api/chat", sendBody: true,
      specifyBody: "json", jsonBody: "={{ JSON.stringify($json.request) }}", options: {timeout: 120000},
    }),
    node("Assemble", "code", 2, [720, 0], {
      jsCode: `const previous = $('Input').first().json.body.previous ?? {};
const results = {...previous};
const selected = $('Select').all();
const executed = [];
let inputTokens = 0;
let outputTokens = 0;
for (const [index, {json: response}] of $input.all().entries()) {
  const {name, request} = selected[index].json;
  const codes = response.message.content.match(/(?<!\\d)\\d{3}(?!\\d)/g) ?? [];
  if (codes.length !== 1) throw new Error('Expected one code from ' + name);
  results[name] = {key: JSON.stringify(request), value: codes[0]};
  executed.push(name);
  inputTokens += response.prompt_eval_count;
  outputTokens += response.eval_count;
}
for (const {id, dependencies} of ${JSON.stringify(agents.filter(a => a.dependencies.length))}) {
  const values = dependencies.map(name => results[name].value);
  const key = JSON.stringify(values);
  if (previous[id]?.key === key) continue;
  results[id] = {key, value: values.join(' ')};
  executed.push(id);
}
return [{json: {results, executed, calls: selected.length, inputTokens, outputTokens}}];`,
    }),
  ],
  connections: Object.fromEntries([["Input","Select"],["Select","Extract"],["Extract","Assemble"]]
    .map(([from,to]) => [from, {main: [[{node: to, type: "main", index: 0}]]}])),
};
for(const [name,data] of [["large-team-agents.json",agents],["n8n-large-team.json",workflow],
  ["n8n-large-team-revision.json",revision]]) {
  fs.writeFileSync(path.join(__dirname,name),JSON.stringify(data,null,2)+"\n");
}
