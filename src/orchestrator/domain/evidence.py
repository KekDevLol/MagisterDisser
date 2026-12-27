"""Evaluate registered evidence rules and identify recovery tasks."""

from collections.abc import Callable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Evidence:
    revision: str
    value: str


@dataclass(frozen=True, slots=True)
class Requirement:
    source: str
    equals: str

    def status(self, snapshot: dict[str, Evidence]) -> str:
        if self.source not in snapshot:
            return "missing"
        return "matched" if self.satisfied(snapshot) else "contradicted"

    def satisfied(self, snapshot: dict[str, Evidence]) -> bool:
        record = snapshot.get(self.source)
        return record is not None and record.value == self.equals


@dataclass(frozen=True, slots=True)
class Claim:
    id: str
    alternatives: tuple[tuple[Requirement, ...], ...]

    def basis(self, snapshot: dict[str, Evidence]) -> tuple[Requirement, ...]:
        return next((rule for rule in self.alternatives if all(
            requirement.satisfied(snapshot) for requirement in rule
        )), ())

    def recovery(
        self, snapshot: dict[str, Evidence], available: AbstractSet[str],
        rank: Callable[[tuple[str, ...]], int],
    ) -> tuple[str, ...]:
        return min((tuple(atom.source for atom in option) for option in self.recovery_options(snapshot, available)),
                   key=rank, default=())

    def recovery_options(
        self, snapshot: dict[str, Evidence], available: AbstractSet[str],
    ) -> tuple[tuple[Requirement, ...], ...]:
        if self.basis(snapshot):
            return ()
        return tuple(
            tuple(requirement for requirement in rule if requirement.source not in snapshot)
            for rule in self.alternatives
            if all(requirement.source in available if requirement.source not in snapshot
                   else requirement.satisfied(snapshot) for requirement in rule)
        )


def parse_claims(raw: object) -> tuple[Claim, ...]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Evidence policy requires claims")
    claims = []
    for name, alternatives in raw.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(alternatives, list) or not alternatives:
            raise ValueError("Each claim requires an ID and alternatives")
        rules = []
        for rule in alternatives:
            if not isinstance(rule, dict) or not rule or any(
                not isinstance(source, str) or not source.strip() or not isinstance(value, str)
                for source, value in rule.items()
            ):
                raise ValueError("A claim alternative must map evidence sources to expected text")
            rules.append(tuple(Requirement(source, value) for source, value in rule.items()))
        claims.append(Claim(name, tuple(rules)))
    return tuple(claims)


def parse_snapshot(raw: object) -> dict[str, Evidence]:
    if not isinstance(raw, dict):
        raise TypeError("Evidence snapshot must be an object")
    records = {}
    for source, record in raw.items():
        if (
            not isinstance(source, str) or not source.strip() or not isinstance(record, dict)
            or not isinstance(record.get("revision"), str) or not record["revision"].strip()
            or not isinstance(record.get("value"), str)
        ):
            raise ValueError("Each evidence record requires a source, revision and text value")
        records[source] = Evidence(record["revision"], record["value"])
    return records
