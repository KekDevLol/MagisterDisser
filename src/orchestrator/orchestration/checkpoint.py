"""Durable storage for one explicitly versioned DAG execution."""

import hashlib
import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import msgspec

from orchestrator.domain import (
    AgentOutput,
    ArtifactPayload,
    ArtifactReference,
    LatentPayload,
    Task,
)

_OUTPUT_TYPES = {b"A1": ArtifactPayload, b"R1": ArtifactReference, b"L1": LatentPayload}
_OUTPUT_TAGS = {kind: tag for tag, kind in _OUTPUT_TYPES.items()}
_effect_key: ContextVar[str | None] = ContextVar("effect_key", default=None)


def current_idempotency_key() -> str | None:
    """Return the stable key for the current checkpointed node, if any."""
    return _effect_key.get()


class Checkpoint:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection

    @contextmanager
    def effect_scope(self, task_id: str) -> Iterator[None]:
        with self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO effect_keys VALUES (?, ?)", (task_id, uuid4().hex),
            )
            key = self._connection.execute(
                "SELECT effect_key FROM effect_keys WHERE task_id = ?", (task_id,),
            ).fetchone()[0]
        token = _effect_key.set(key)
        try:
            yield
        finally:
            _effect_key.reset(token)

    def start_attempt(self, task_id: str) -> int:
        with self._connection:
            self._connection.execute(
                "UPDATE attempts SET status = 'interrupted' WHERE task_id = ? AND status = 'running'",
                (task_id,),
            )
            cursor = self._connection.execute(
                "INSERT INTO attempts (task_id, status) VALUES (?, 'running') RETURNING id", (task_id,),
            )
            return cursor.fetchone()[0]

    def finish_attempt(self, attempt: int, status: str) -> None:
        with self._connection:
            self._set_status(attempt, status)

    def _set_status(self, attempt: int, status: str) -> None:
        self._connection.execute("UPDATE attempts SET status = ? WHERE id = ?", (status, attempt))

    def read(self, task_id: str) -> AgentOutput | None:
        row = self._connection.execute(
            "SELECT output FROM results WHERE task_id = ?", (task_id,),
        ).fetchone()
        if row is None or isinstance(row[0], str):
            return row[0] if row else None
        encoded = row[0]
        kind = _OUTPUT_TYPES.get(encoded[:2])
        if kind is None:
            raise ValueError(f"Unsupported checkpoint output format for task {task_id}")
        return msgspec.msgpack.decode(encoded[2:], type=kind)

    def save(self, task_id: str, output: AgentOutput, *, attempt: int | None = None) -> None:
        encoded = output if isinstance(output, str) else (
            _OUTPUT_TAGS[type(output)] + msgspec.msgpack.encode(output)
        )
        with self._connection:
            self._connection.execute("INSERT INTO results VALUES (?, ?)", (task_id, encoded))
            if attempt is not None:
                self._set_status(attempt, "succeeded")


@contextmanager
def open_checkpoint(
    path: Path, tasks: Sequence[Task], *, namespace: str,
) -> Iterator[Checkpoint]:
    identity = hashlib.sha256(json.dumps(
        [namespace, [asdict(task) for task in tasks]], sort_keys=True,
    ).encode()).hexdigest()
    # The sidecar holds an independent writer lock while results commit in the main database.
    lock_path = path.with_name(path.name + ".lock")
    with closing(sqlite3.connect(lock_path, timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                raise ValueError("Checkpoint is already in use") from error
            raise
        with closing(sqlite3.connect(path)) as connection:
            with connection:
                connection.execute("CREATE TABLE IF NOT EXISTS metadata (identity TEXT NOT NULL)")
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS effect_keys "
                    "(task_id TEXT PRIMARY KEY, effect_key TEXT NOT NULL)",
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS attempts "
                    "(id INTEGER PRIMARY KEY, task_id TEXT NOT NULL, status TEXT NOT NULL)",
                )
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS results (task_id TEXT PRIMARY KEY, output TEXT NOT NULL)",
                )
                stored = connection.execute("SELECT identity FROM metadata").fetchone()
                if stored is None:
                    connection.execute("INSERT INTO metadata VALUES (?)", (identity,))
                elif stored[0] != identity:
                    raise ValueError("Checkpoint belongs to a different graph or executor version")
            yield Checkpoint(connection)
