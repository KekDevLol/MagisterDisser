import pytest

from orchestrator.scenarios import parse_graph

SOURCE = """
ontology:
  types: {document: null, audit_record: document, number: null}
  tasks:
    load: {output: audit_record}
    summarize: {inputs: {load: document}, output: document}
tasks:
  - {id: load, agent: uppercase, input: hello}
  - {id: summarize, agent: length, dependencies: [load]}
"""


def test_graph_ontology_accepts_subtypes_and_legacy_graphs():
    config, tasks = parse_graph(SOURCE)
    assert config["ontology"]["tasks"]["load"]["output"] == "audit_record"
    assert tasks[1].dependencies == ("load",)
    parse_graph(SOURCE[SOURCE.index("\ntasks:"):])


@pytest.mark.parametrize(("source", "message"), [
    (SOURCE.replace("load: document", "load: number"), "Incompatible"),
    (SOURCE.replace("audit_record: document", "audit_record: audit_record"), "Cycle"),
    (SOURCE.replace("load: document", "other: document"), "dependencies"),
    (SOURCE.replace("output: audit_record", "output: unknown"), "Unknown type"),
])
def test_graph_ontology_rejects_invalid_contracts(source, message):
    with pytest.raises(ValueError, match=message):
        parse_graph(source)
