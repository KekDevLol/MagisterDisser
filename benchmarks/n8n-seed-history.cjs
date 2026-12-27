// n8n 1.123.0 imports the workflow row without the history required by activation.
const { DatabaseSync } = require('node:sqlite');
const { homedir } = require('node:os');
const { join } = require('node:path');
const { id } = require(process.argv[2] ?? '/benchmark/workflow.json');

const database = new DatabaseSync(join(homedir(), '.n8n', 'database.sqlite'));
try {
    database.prepare(`
        INSERT INTO workflow_history (versionId, workflowId, authors, nodes, connections)
        SELECT versionId, id, 'Benchmark fixture', nodes, connections
        FROM workflow_entity WHERE id = ?
        ON CONFLICT (versionId) DO NOTHING
    `).run(id);
} finally {
    database.close();
}
