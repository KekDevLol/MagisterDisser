from collections.abc import Mapping, Sequence
from graphlib import CycleError, TopologicalSorter

from orchestrator.domain import Task


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str) or not key.strip() for key in value
    ):
        raise ValueError(f"{label} must be a mapping with non-empty string keys")
    return value


def validate_ontology(source: object, tasks: Sequence[Task]) -> None:
    ontology = _mapping(source, "Ontology")
    types = _mapping(ontology.get("types"), "Ontology types")
    contracts = _mapping(ontology.get("tasks"), "Ontology tasks")
    if set(contracts) != {task.id for task in tasks}:
        raise ValueError("Ontology requires a contract for every graph task")

    hierarchy = TopologicalSorter[str]()
    for name, parent in types.items():
        if parent is None:
            hierarchy.add(name)
        elif isinstance(parent, str) and parent in types:
            hierarchy.add(name, parent)
        else:
            raise ValueError(f"Unknown type parent for {name}: {parent}")
    ancestors: dict[str, frozenset[str]] = {}
    try:
        for name in hierarchy.static_order():
            parent = types[name]
            inherited = ancestors[parent] if isinstance(parent, str) else frozenset()
            ancestors[name] = inherited | {name}
    except CycleError as error:
        raise ValueError("Cycle in ontology type hierarchy") from error

    def declared_type(value: object) -> str:
        if not isinstance(value, str) or value not in ancestors:
            raise ValueError(f"Unknown type: {value}")
        return value

    outputs = {}
    inputs = {}
    for task in tasks:
        contract = _mapping(contracts[task.id], f"Contract for {task.id}")
        outputs[task.id] = declared_type(contract.get("output"))
        incoming = _mapping(contract.get("inputs", {}), f"Inputs for {task.id}")
        if incoming.keys() != set(task.dependencies) or not incoming.keys() <= contracts.keys():
            raise ValueError(f"Ontology inputs must match graph dependencies for {task.id}")
        inputs[task.id] = {parent: declared_type(expected) for parent, expected in incoming.items()}

    for target, incoming in inputs.items():
        for parent, expected in incoming.items():
            actual = outputs[parent]
            if expected not in ancestors[actual]:
                raise ValueError(f"Incompatible edge {parent} -> {target}: {actual} cannot supply {expected}")
