"""SQLite-backed, fenced graph superstep checkpoints."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .exceptions import CheckpointBusyError, CheckpointError


@dataclass(frozen=True, repr=False)
class Checkpoint:
    execution_id: str
    graph_version: str
    sequence: int
    status: Literal["running", "interrupted", "completed"]
    state: dict[str, Any]
    ready_nodes: tuple[str, ...]
    completed_nodes: tuple[str, ...]


@dataclass(frozen=True)
class _Stored:
    checkpoint: Checkpoint
    cursor: dict[str, Any]
    fingerprint: str
    epoch: int


def _id(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise CheckpointError("", "identifier")


def _json(value: Any, execution_id: str) -> str:
    try:
        encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
        parsed = json.loads(encoded)
        if not _same(value, parsed):
            raise ValueError("Lossy JSON round trip.")
        return encoded
    except (TypeError, ValueError, OverflowError) as error:
        raise CheckpointError(execution_id, "serialization") from error


def _same(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return bool(left == right)


class SQLiteCheckpointer:
    """One row per execution; updates are compare-and-swap by owner generation."""

    def __init__(self, path: str | Path) -> None:
        if not isinstance(path, (str, Path)) or not str(path):
            raise CheckpointError("", "path")
        self.path = str(path)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=5)
        try:
            with connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS legion_checkpoints "
                    "(execution_id TEXT PRIMARY KEY, version TEXT NOT NULL, "
                    "fingerprint TEXT NOT NULL, "
                    "sequence INTEGER NOT NULL, status TEXT NOT NULL, state TEXT NOT NULL, "
                    "cursor TEXT NOT NULL, epoch INTEGER NOT NULL)"
                )
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _decode(row: tuple[Any, ...]) -> _Stored:
        execution_id, version, fingerprint, sequence, status, state, cursor, epoch = row
        parsed_state = json.loads(state)
        parsed_cursor = json.loads(cursor)
        if (
            not isinstance(parsed_state, dict)
            or not isinstance(parsed_cursor, dict)
            or status not in ("running", "interrupted", "completed")
            or type(sequence) is not int
            or sequence < 0
        ):
            raise ValueError("Invalid checkpoint.")
        return _Stored(
            Checkpoint(
                execution_id,
                version,
                sequence,
                status,
                parsed_state,
                tuple(parsed_cursor["ready"]),
                tuple(parsed_cursor["completed"]),
            ),
            parsed_cursor,
            fingerprint,
            epoch,
        )

    def _read(self, connection: sqlite3.Connection, execution_id: str) -> _Stored | None:
        row = connection.execute(
            "SELECT execution_id,version,fingerprint,sequence,status,state,cursor,epoch "
            "FROM legion_checkpoints WHERE execution_id=?",
            (execution_id,),
        ).fetchone()
        return self._decode(row) if row is not None else None

    def get(self, execution_id: str) -> Checkpoint | None:
        _id(execution_id)
        try:
            with self._connect() as connection:
                stored = self._read(connection, execution_id)
            return deepcopy(stored.checkpoint) if stored is not None else None
        except (sqlite3.Error, ValueError, KeyError, TypeError, IndexError) as error:
            raise CheckpointError(execution_id, "read") from error

    def _load(self, execution_id: str) -> _Stored:
        _id(execution_id)
        try:
            with self._connect() as connection:
                stored = self._read(connection, execution_id)
            if stored is None:
                raise CheckpointError(execution_id, "missing")
            return stored
        except (sqlite3.Error, ValueError, KeyError, TypeError, IndexError) as error:
            raise CheckpointError(execution_id, "read") from error

    def _create(
        self,
        execution_id: str,
        version: str,
        fingerprint: str,
        state: dict[str, Any],
        cursor: dict[str, Any],
    ) -> int:
        _id(execution_id)
        state_json = _json(state, execution_id)
        cursor_json = _json(cursor, execution_id)
        try:
            with self._connect() as connection:
                connection.execute(
                    "INSERT INTO legion_checkpoints VALUES (?,?,?,?,?,?,?,?)",
                    (
                        execution_id,
                        version,
                        fingerprint,
                        0,
                        "running",
                        state_json,
                        cursor_json,
                        1,
                    ),
                )
            return 1
        except sqlite3.IntegrityError as error:
            raise CheckpointBusyError(execution_id, "existing", self.get(execution_id)) from error
        except sqlite3.Error as error:
            raise CheckpointError(execution_id, "write") from error

    def _claim(self, execution_id: str) -> _Stored:
        stored = self._load(execution_id)
        if stored.checkpoint.status == "completed":
            return stored
        if stored.checkpoint.status == "running":
            raise CheckpointBusyError(execution_id, "busy", stored.checkpoint)
        try:
            with self._connect() as connection:
                changed = connection.execute(
                    "UPDATE legion_checkpoints SET status='running',epoch=epoch+1 "
                    "WHERE execution_id=? AND status='interrupted' AND epoch=?",
                    (execution_id, stored.epoch),
                ).rowcount
            if changed != 1:
                raise CheckpointBusyError(execution_id, "busy", self.get(execution_id))
            return _Stored(stored.checkpoint, stored.cursor, stored.fingerprint, stored.epoch + 1)
        except sqlite3.Error as error:
            raise CheckpointError(execution_id, "claim", stored.checkpoint) from error

    def _save(
        self,
        execution_id: str,
        epoch: int,
        sequence: int,
        state: dict[str, Any],
        cursor: dict[str, Any],
        *,
        completed: bool,
    ) -> None:
        previous = self.get(execution_id)
        try:
            state_json = _json(state, execution_id)
            cursor_json = _json(cursor, execution_id)
        except CheckpointError as error:
            raise CheckpointError(execution_id, "serialization", previous) from error
        try:
            with self._connect() as connection:
                changed = connection.execute(
                    "UPDATE legion_checkpoints SET sequence=?,state=?,cursor=?,status=? "
                    "WHERE execution_id=? AND epoch=? AND status='running' AND sequence=?",
                    (
                        sequence,
                        state_json,
                        cursor_json,
                        "completed" if completed else "running",
                        execution_id,
                        epoch,
                        sequence - 1,
                    ),
                ).rowcount
                if changed != 1:
                    raise CheckpointBusyError(execution_id, "ownership", previous)
        except sqlite3.Error as error:
            raise CheckpointError(execution_id, "write", previous) from error

    def _release(self, execution_id: str, epoch: int) -> None:
        try:
            with self._connect() as connection:
                connection.execute(
                    "UPDATE legion_checkpoints SET status='interrupted' "
                    "WHERE execution_id=? AND epoch=? AND status='running'",
                    (execution_id, epoch),
                )
        except sqlite3.Error:
            # Preserve the primary failure. A crashed run is recovered explicitly.
            pass

    def recover(self, execution_id: str, *, force: bool = False) -> Checkpoint:
        stored = self._load(execution_id)
        if stored.checkpoint.status == "running":
            if not force:
                raise CheckpointBusyError(execution_id, "busy", stored.checkpoint)
            try:
                with self._connect() as connection:
                    changed = connection.execute(
                        "UPDATE legion_checkpoints SET status='interrupted',epoch=epoch+1 "
                        "WHERE execution_id=? AND status='running' AND epoch=?",
                        (execution_id, stored.epoch),
                    ).rowcount
                if changed != 1:
                    raise CheckpointBusyError(execution_id, "busy", self.get(execution_id))
            except sqlite3.Error as error:
                raise CheckpointError(execution_id, "recover", stored.checkpoint) from error
        checkpoint = self.get(execution_id)
        assert checkpoint is not None
        return checkpoint

    def delete(self, execution_id: str) -> None:
        stored = self._load(execution_id)
        if stored.checkpoint.status == "running":
            raise CheckpointBusyError(execution_id, "busy", stored.checkpoint)
        try:
            with self._connect() as connection:
                changed = connection.execute(
                    "DELETE FROM legion_checkpoints WHERE execution_id=? AND status!='running'",
                    (execution_id,),
                ).rowcount
            if changed != 1:
                raise CheckpointBusyError(execution_id, "busy", self.get(execution_id))
        except sqlite3.Error as error:
            raise CheckpointError(execution_id, "delete", stored.checkpoint) from error
