import json
from dataclasses import dataclass
from math import isfinite
from typing import Protocol


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    agent: str
    dependencies: tuple[str, ...] = ()
    input: str = ""
    timeout_seconds: float | None = None
    cache: bool = False
    artifact_fields: tuple[tuple[str, tuple[str, ...]], ...] = ()
    cache_ttl_seconds: float | None = None
    cache_by_revision: bool = False

    def __post_init__(self) -> None:
        if type(self.cache) is not bool:
            raise ValueError("Task cache must be a boolean")
        if type(self.cache_by_revision) is not bool or (
            self.cache_by_revision and (not self.cache or not self.artifact_fields)
        ):
            raise ValueError("Revision caching requires cache=True and artifact projections")
        ttl = self.cache_ttl_seconds
        if ttl is not None and (
            not self.cache or type(ttl) not in (int, float) or not isfinite(ttl) or ttl <= 0
        ):
            raise ValueError("Cache TTL requires cache=True and a finite positive duration")
        timeout = self.timeout_seconds
        if timeout is not None and (not isfinite(timeout) or timeout <= 0):
            raise ValueError("Task timeout must be finite and positive")
        parents = [parent for parent, _ in self.artifact_fields]
        if len(set(parents)) != len(parents) or not set(parents).issubset(self.dependencies):
            raise ValueError("Artifact projections must target distinct dependencies")
        for _, fields in self.artifact_fields:
            if not fields or len(set(fields)) != len(fields):
                raise ValueError("Artifact projection requires distinct fields")


@dataclass(frozen=True, slots=True)
class ArtifactPayload:
    """Immutable named text fields with a stable JSON representation."""

    fields: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if any(not name or not isinstance(value, str) for name, value in self.fields):
            raise ValueError("Artifact fields require names and text values")
        if len(dict(self.fields)) != len(self.fields):
            raise ValueError("Duplicate artifact field")

    def encode(self, selection: tuple[str, ...] | None = None) -> str:
        fields = dict(self.fields)
        if selection is not None:
            try:
                fields = {name: fields[name] for name in selection}
            except KeyError as error:
                raise ValueError(f"Unknown artifact field: {error.args[0]}") from error
        return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class ArtifactReference:
    """An immutable revision addressed by an explicitly registered adapter."""

    adapter: str
    artifact_id: str
    revision: str

    def __post_init__(self) -> None:
        if any(not isinstance(part, str) or not part.strip()
               for part in (self.adapter, self.artifact_id, self.revision)):
            raise ValueError("Artifact reference requires an adapter, ID and revision")

    def encode(self) -> str:
        return json.dumps({
            "adapter": self.adapter, "artifact_id": self.artifact_id, "revision": self.revision,
        }, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class LatentPayload:
    """An encoded hidden state and its textual fallback."""

    space: str
    vector: bytes
    fallback: str
    encoding: str = "float32"

    def __post_init__(self) -> None:
        if self.encoding == "int8":
            if not self.space or len(self.vector) <= 4:
                raise ValueError("Latent payload requires a space and a scaled int8 vector")
        elif self.encoding != "float32" or not self.space or not self.vector or len(self.vector) % 4:
            raise ValueError("Latent payload requires a space and a non-empty float32 vector")

    @property
    def wire_version(self) -> int:
        return 3 if self.encoding == "int8" else 2


@dataclass(frozen=True, slots=True)
class Message:
    task_id: str
    payload: str | LatentPayload
    version: int = 1


type AgentOutput = str | LatentPayload | ArtifactPayload | ArtifactReference


class MessageTransport(Protocol):
    async def exchange(self, messages: tuple[Message, ...]) -> tuple[Message, ...]:
        """Return the same messages in their original order."""
