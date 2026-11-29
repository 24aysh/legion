"""Explicit, namespaced SQLite memory and OpenAI embedding transport."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import sqlite3
import struct
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeVar, cast

import openai

from .context import Conversation
from .exceptions import (
    AgentConfigurationError,
    AgentError,
    ConfigurationError,
    EmbeddingMismatchError,
    InvalidMemoryError,
    LLMError,
    MemoryStoreError,
)
from .llm import LLM, Usage
from .llm._openai import translate_error

if TYPE_CHECKING:
    from .agent import AgentResult

SearchMode = Literal["cosine", "hybrid"]
WriteStatus = Literal["added", "duplicate", "similar", "updated", "kept_both", "skipped"]
Resolution = Literal["auto", "skip", "replace", "keep_both"]
_LOG = logging.getLogger("legion")
_TOKEN = re.compile(r"\w+", re.UNICODE)
_P = ParamSpec("_P")
_R = TypeVar("_R")


async def _offload(function: Callable[_P, _R], *args: _P.args, **kwargs: _P.kwargs) -> _R:
    """Wait for an owned SQLite thread to finish before propagating cancellation."""
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        try:
            await asyncio.shield(task)
        except Exception:
            pass
        raise


def _positive(value: int, name: str, *, maximum: int | None = None) -> int:
    if type(value) is not int or value < 1 or (maximum is not None and value > maximum):
        raise InvalidMemoryError(f"{name} must be a positive integer within its limit.")
    return value


def _nonblank(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidMemoryError(f"{name} must be nonblank text.")
    return value


def _metadata(value: Mapping[str, Any] | None) -> dict[str, str | int | float | bool]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise InvalidMemoryError("metadata must be a flat mapping.")
    result: dict[str, str | int | float | bool] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip() or type(item) not in (str, int, float, bool):
            raise InvalidMemoryError("metadata must contain flat string keys and scalar values.")
        if type(item) is float and not math.isfinite(item):
            raise InvalidMemoryError("metadata numbers must be finite.")
        result[key] = item
    return result


@dataclass(frozen=True)
class EmbeddingUsage:
    calls: int = 0
    input_tokens: int | None = 0

    def plus(self, other: EmbeddingUsage) -> EmbeddingUsage:
        tokens = (
            self.input_tokens + other.input_tokens
            if self.input_tokens is not None and other.input_tokens is not None
            else None
        )
        return EmbeddingUsage(self.calls + other.calls, tokens)


@dataclass(frozen=True, repr=False)
class MemoryRecord:
    id: str
    namespace: str
    text: str
    metadata: dict[str, str | int | float | bool]
    created_at: datetime
    updated_at: datetime
    embedding_model: str

    def __repr__(self) -> str:
        return "MemoryRecord()"


@dataclass(frozen=True, repr=False)
class MemoryHit:
    record: MemoryRecord
    score: float
    cosine: float
    bm25_rank: int | None = None

    def __repr__(self) -> str:
        return "MemoryHit()"


@dataclass(frozen=True, repr=False)
class MemoryWrite:
    status: WriteStatus
    record: MemoryRecord | None
    similar: list[MemoryHit] = field(default_factory=list)

    def __repr__(self) -> str:
        return f"MemoryWrite(status={self.status!r})"


@dataclass(frozen=True, repr=False)
class MemoryUpdateResult:
    writes: list[MemoryWrite]
    summary_calls: int
    extraction_result: AgentResult
    usage: Usage
    embedding_usage: EmbeddingUsage

    def __repr__(self) -> str:
        return "MemoryUpdateResult()"


class OpenAIEmbedder:
    """OpenAI embeddings with the same zero-retry and client-ownership rules as LLM."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        dimensions: int | None = None,
        client: Any | None = None,
        async_client: Any | None = None,
    ) -> None:
        _nonblank(model, "model")
        if dimensions is not None:
            _positive(dimensions, "dimensions")
        if timeout is not None and (
            type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
        ):
            raise InvalidMemoryError("timeout must be positive and finite.")
        self._key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")
        if self._key is not None and not self._key.strip():
            raise ConfigurationError("API key must be nonblank.")
        if not self._key and client is None and async_client is None:
            raise ConfigurationError("An API key or injected client is required.")
        self._model = model
        self._base_url = base_url
        self._timeout = timeout
        self._dimensions = dimensions
        self._client = client
        self._async_client = async_client

    def __repr__(self) -> str:
        return "OpenAIEmbedder()"

    @property
    def name(self) -> str:
        return self._model if self._dimensions is None else f"{self._model}:{self._dimensions}"

    def _options(self) -> dict[str, Any]:
        if not self._key:
            raise ConfigurationError("An API key is required for this embedding path.")
        options: dict[str, Any] = {"api_key": self._key, "max_retries": 0}
        if self._base_url is not None:
            options["base_url"] = self._base_url
        if self._timeout is not None:
            options["timeout"] = self._timeout
        return options

    def _request(self, texts: Sequence[str]) -> dict[str, Any]:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence) or not texts:
            raise InvalidMemoryError("texts must be a nonempty sequence.")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise InvalidMemoryError("embedding texts must be nonblank.")
        request: dict[str, Any] = {"model": self._model, "input": list(texts)}
        if self._dimensions is not None:
            request["dimensions"] = self._dimensions
        return request

    @staticmethod
    def _parse(raw: Any, count: int) -> tuple[list[tuple[float, ...]], EmbeddingUsage]:
        data = getattr(raw, "data", None)
        if not isinstance(data, list) or len(data) != count:
            raise LLMError("Invalid embedding response.")
        ordered: list[tuple[float, ...] | None] = [None] * count
        size: int | None = None
        for item in data:
            index = getattr(item, "index", None)
            vector = getattr(item, "embedding", None)
            if type(index) is not int or not 0 <= index < count or ordered[index] is not None:
                raise LLMError("Invalid embedding response.")
            if not isinstance(vector, (list, tuple)) or not vector:
                raise LLMError("Invalid embedding response.")
            if any(
                type(number) not in (float, int) or not math.isfinite(number) for number in vector
            ):
                raise LLMError("Invalid embedding response.")
            if size is not None and len(vector) != size:
                raise LLMError("Invalid embedding response.")
            size = len(vector)
            ordered[index] = tuple(float(number) for number in vector)
        if any(vector is None for vector in ordered):
            raise LLMError("Invalid embedding response.")
        reported = getattr(getattr(raw, "usage", None), "prompt_tokens", None)
        tokens = reported if type(reported) is int and reported >= 0 else None
        return cast(list[tuple[float, ...]], ordered), EmbeddingUsage(1, tokens)

    def _embed(self, texts: Sequence[str]) -> tuple[list[tuple[float, ...]], EmbeddingUsage]:
        request = self._request(texts)
        try:
            if self._client is not None:
                raw = self._client.embeddings.create(**request)
            else:
                with openai.OpenAI(**self._options()) as client:
                    raw = client.embeddings.create(**request)
        except openai.APIError as error:
            raise translate_error(error) from error
        vectors, usage = self._parse(raw, len(texts))
        if self._dimensions is not None and any(
            len(vector) != self._dimensions for vector in vectors
        ):
            raise LLMError("Invalid embedding response.")
        return vectors, usage

    async def _aembed(self, texts: Sequence[str]) -> tuple[list[tuple[float, ...]], EmbeddingUsage]:
        request = self._request(texts)
        try:
            if self._async_client is not None:
                raw = await self._async_client.embeddings.create(**request)
            else:
                async with openai.AsyncOpenAI(**self._options()) as client:
                    raw = await client.embeddings.create(**request)
        except openai.APIError as error:
            raise translate_error(error) from error
        vectors, usage = self._parse(raw, len(texts))
        if self._dimensions is not None and any(
            len(vector) != self._dimensions for vector in vectors
        ):
            raise LLMError("Invalid embedding response.")
        return vectors, usage

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return self._embed(texts)[0]

    async def aembed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        return (await self._aembed(texts))[0]


def _schema(path: Path, *, hybrid: bool = False) -> None:
    if not path.parent.is_dir() or path.is_dir():
        raise MemoryStoreError("Invalid memory database path.")
    try:
        with closing(sqlite3.connect(path, timeout=30)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA busy_timeout=30000")
            db.execute("BEGIN IMMEDIATE")
            existing = {
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            }
            if existing and "legion_meta" not in existing:
                raise MemoryStoreError("Unknown memory database schema.")
            db.execute(
                "CREATE TABLE IF NOT EXISTS legion_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            row = db.execute("SELECT value FROM legion_meta WHERE key='version'").fetchone()
            if row is None:
                if existing:
                    raise MemoryStoreError("Unknown memory database schema.")
                db.execute("INSERT INTO legion_meta VALUES ('version','1')")
            elif row[0] != "1":
                raise MemoryStoreError("Unsupported memory database schema.")
            db.execute(
                "CREATE TABLE IF NOT EXISTS memory_records ("
                "pk INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, namespace TEXT NOT NULL, "
                "text TEXT NOT NULL, metadata TEXT NOT NULL, created_at TEXT NOT NULL, "
                "updated_at TEXT NOT NULL, embedding_model TEXT NOT NULL, "
                "dim INTEGER NOT NULL, vector BLOB NOT NULL)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS memory_namespace_order "
                "ON memory_records(namespace, created_at, id)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS conversation_snapshots ("
                "namespace TEXT NOT NULL, key TEXT NOT NULL, payload TEXT NOT NULL, "
                "PRIMARY KEY(namespace,key))"
            )
            if hybrid:
                exists = db.execute(
                    "SELECT name FROM sqlite_master WHERE name='memory_fts'"
                ).fetchone()
                if not exists:
                    db.execute("CREATE VIRTUAL TABLE memory_fts USING fts5(text)")
                    db.execute(
                        "INSERT INTO memory_fts(rowid,text) SELECT pk,text FROM memory_records"
                    )
    except sqlite3.Error as error:
        raise MemoryStoreError("Memory database operation failed.") from error


@contextmanager
def _connection(path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    try:
        with closing(sqlite3.connect(path, timeout=30)) as db, db:
            db.execute("PRAGMA busy_timeout=30000")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
    except sqlite3.Error as error:
        raise MemoryStoreError("Memory database operation failed.") from error


def _vector_bytes(vector: tuple[float, ...]) -> bytes:
    try:
        packed = struct.pack(f"<{len(vector)}f", *vector)
        if any(not math.isfinite(value) for value in struct.unpack(f"<{len(vector)}f", packed)):
            raise ValueError("nonfinite")
    except (OverflowError, ValueError, struct.error):
        raise InvalidMemoryError("Embedding vector cannot be stored.") from None
    return packed


def _decode(row: sqlite3.Row) -> tuple[MemoryRecord, tuple[float, ...]]:
    size = row["dim"]
    raw = row["vector"]
    if type(size) is not int or size < 1 or len(raw) != size * 4:
        raise MemoryStoreError("Invalid stored memory vector.")
    vector = struct.unpack(f"<{size}f", raw)
    try:
        record = MemoryRecord(
            id=row["id"],
            namespace=row["namespace"],
            text=row["text"],
            metadata=json.loads(row["metadata"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            embedding_model=row["embedding_model"],
        )
    except (ValueError, TypeError, KeyError) as error:
        raise MemoryStoreError("Invalid stored memory record.") from error
    return record, vector


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    a = math.sqrt(sum(value * value for value in left))
    b = math.sqrt(sum(value * value for value in right))
    if not a or not b:
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(left, right)) / (a * b)))


class Memory:
    """A small, durable namespace of text facts; one SQLite file may hold many namespaces."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        namespace: str,
        embedder: OpenAIEmbedder,
        search_mode: SearchMode = "cosine",
        max_item_chars: int = 4000,
        duplicate_threshold: float = 0.92,
    ) -> None:
        try:
            self._path = Path(path)
        except (TypeError, ValueError):
            raise InvalidMemoryError("Invalid memory database path.") from None
        self._namespace = _nonblank(namespace, "namespace")
        if not isinstance(embedder, OpenAIEmbedder):
            raise InvalidMemoryError("embedder must be an OpenAIEmbedder.")
        if search_mode not in ("cosine", "hybrid"):
            raise InvalidMemoryError("Invalid memory search mode.")
        self._max_chars = _positive(max_item_chars, "max_item_chars")
        if (
            type(duplicate_threshold) not in (int, float)
            or not math.isfinite(duplicate_threshold)
            or not 0 < duplicate_threshold <= 1
        ):
            raise InvalidMemoryError("Invalid duplicate threshold.")
        self._threshold = float(duplicate_threshold)
        self._embedder = embedder
        self._mode = search_mode
        _schema(self._path, hybrid=search_mode == "hybrid")

    def __repr__(self) -> str:
        return "Memory()"

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def search_mode(self) -> SearchMode:
        return self._mode

    @property
    def embedder(self) -> OpenAIEmbedder:
        return self._embedder

    def _log(self, operation: str, started: float, count: int, *, k: int | None = None) -> None:
        key = self._embedder._key
        namespace = self._namespace.replace(key, "[REDACTED]") if key else self._namespace
        embedder = self._embedder.name.replace(key, "[REDACTED]") if key else self._embedder.name
        _LOG.debug(
            "Memory operation finished",
            extra={
                "namespace": namespace,
                "operation": operation,
                "search_mode": self._mode,
                "result_count": count,
                "duration": time.monotonic() - started,
                "k": k,
                "embedder": embedder,
            },
        )

    def _text(self, text: str) -> str:
        _nonblank(text, "text")
        if len(text) > self._max_chars:
            raise InvalidMemoryError("Memory text exceeds its character limit.")
        return text

    def _rows(self, db: sqlite3.Connection) -> list[tuple[MemoryRecord, tuple[float, ...]]]:
        db.row_factory = sqlite3.Row
        return [
            _decode(row)
            for row in db.execute(
                "SELECT * FROM memory_records WHERE namespace=?", (self._namespace,)
            )
        ]

    def _matching_space(
        self, records: list[tuple[MemoryRecord, tuple[float, ...]]], dimension: int
    ) -> None:
        if any(
            record.embedding_model != self._embedder.name or len(vector) != dimension
            for record, vector in records
        ):
            raise EmbeddingMismatchError("Memory embedding space does not match.")

    def _insert(
        self,
        db: sqlite3.Connection,
        text: str,
        metadata: dict[str, str | int | float | bool],
        vector: tuple[float, ...],
    ) -> MemoryRecord:
        now = datetime.now(timezone.utc)
        record = MemoryRecord(
            uuid.uuid4().hex, self._namespace, text, dict(metadata), now, now, self._embedder.name
        )
        cursor = db.execute(
            "INSERT INTO memory_records("
            "id,namespace,text,metadata,created_at,updated_at,embedding_model,dim,vector) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (
                record.id,
                self._namespace,
                text,
                json.dumps(metadata, ensure_ascii=False, allow_nan=False),
                now.isoformat(),
                now.isoformat(),
                self._embedder.name,
                len(vector),
                _vector_bytes(vector),
            ),
        )
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_fts'").fetchone():
            db.execute("INSERT INTO memory_fts(rowid,text) VALUES (?,?)", (cursor.lastrowid, text))
        return record

    def _add_embedded(
        self, text: str, metadata: dict[str, str | int | float | bool], vector: tuple[float, ...]
    ) -> MemoryRecord:
        with _connection(self._path, write=True) as db:
            self._matching_space(self._rows(db), len(vector))
            return self._insert(db, text, metadata, vector)

    def add(self, text: str, *, metadata: Mapping[str, Any] | None = None) -> MemoryRecord:
        started = time.monotonic()
        valid = self._text(text)
        values = _metadata(metadata)
        vector = self._embedder._embed([valid])[0][0]
        result = self._add_embedded(valid, values, vector)
        self._log("add", started, 1)
        return result

    async def aadd(self, text: str, *, metadata: Mapping[str, Any] | None = None) -> MemoryRecord:
        started = time.monotonic()
        valid = self._text(text)
        values = _metadata(metadata)
        vector = (await self._embedder._aembed([valid]))[0][0]
        result = await _offload(self._add_embedded, valid, values, vector)
        self._log("add", started, 1)
        return result

    def _update_embedded(
        self,
        id: str,
        text: str,
        metadata: dict[str, str | int | float | bool] | None,
        vector: tuple[float, ...],
    ) -> MemoryRecord:
        with _connection(self._path, write=True) as db:
            records = self._rows(db)
            self._matching_space(records, len(vector))
            existing = next((record for record, _ in records if record.id == id), None)
            if existing is None:
                raise InvalidMemoryError("Unknown memory ID.")
            values = existing.metadata if metadata is None else metadata
            now = datetime.now(timezone.utc)
            db.execute(
                "UPDATE memory_records SET text=?, metadata=?, updated_at=?, vector=? "
                "WHERE namespace=? AND id=?",
                (
                    text,
                    json.dumps(values, ensure_ascii=False, allow_nan=False),
                    now.isoformat(),
                    _vector_bytes(vector),
                    self._namespace,
                    id,
                ),
            )
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_fts'").fetchone():
                pk = db.execute(
                    "SELECT pk FROM memory_records WHERE namespace=? AND id=?",
                    (self._namespace, id),
                ).fetchone()[0]
                db.execute("DELETE FROM memory_fts WHERE rowid=?", (pk,))
                db.execute("INSERT INTO memory_fts(rowid,text) VALUES (?,?)", (pk, text))
            return MemoryRecord(
                id,
                self._namespace,
                text,
                dict(values),
                existing.created_at,
                now,
                self._embedder.name,
            )

    def update(
        self, id: str, text: str, *, metadata: Mapping[str, Any] | None = None
    ) -> MemoryRecord:
        started = time.monotonic()
        _nonblank(id, "id")
        valid = self._text(text)
        values = None if metadata is None else _metadata(metadata)
        vector = self._embedder._embed([valid])[0][0]
        result = self._update_embedded(id, valid, values, vector)
        self._log("update", started, 1)
        return result

    async def aupdate(
        self, id: str, text: str, *, metadata: Mapping[str, Any] | None = None
    ) -> MemoryRecord:
        started = time.monotonic()
        _nonblank(id, "id")
        valid = self._text(text)
        values = None if metadata is None else _metadata(metadata)
        vector = (await self._embedder._aembed([valid]))[0][0]
        result = await _offload(self._update_embedded, id, valid, values, vector)
        self._log("update", started, 1)
        return result

    @staticmethod
    def _normalized(text: str) -> str:
        return " ".join(text.split()).casefold()

    def _remember_embedded(
        self,
        text: str,
        metadata: dict[str, str | int | float | bool],
        vector: tuple[float, ...],
        resolution: Resolution,
        replace_id: str | None,
    ) -> MemoryWrite:
        with _connection(self._path, write=True) as db:
            records = self._rows(db)
            self._matching_space(records, len(vector))
            for record, _ in records:
                if self._normalized(record.text) == self._normalized(text):
                    return MemoryWrite("duplicate", record)
            similar = [
                MemoryHit(record, score, score)
                for record, saved in records
                if (score := _cosine(vector, saved)) >= self._threshold
            ]
            similar.sort(
                key=lambda hit: (-hit.cosine, -hit.record.created_at.timestamp(), hit.record.id)
            )
            if not similar:
                if resolution != "auto" or replace_id is not None:
                    raise InvalidMemoryError("No similar memory to resolve.")
                return MemoryWrite("added", self._insert(db, text, metadata, vector))
            if resolution == "auto":
                return MemoryWrite("similar", None, similar[:5])
            if resolution == "skip":
                return MemoryWrite("skipped", similar[0].record, similar[:5])
            if resolution == "keep_both":
                return MemoryWrite(
                    "kept_both", self._insert(db, text, metadata, vector), similar[:5]
                )
            selected = next((hit.record for hit in similar if hit.record.id == replace_id), None)
            if selected is None:
                raise InvalidMemoryError(
                    "Replacement must identify a similar memory in this namespace."
                )
            now = datetime.now(timezone.utc)
            db.execute(
                "UPDATE memory_records SET text=?, metadata=?, updated_at=?, vector=? "
                "WHERE namespace=? AND id=?",
                (
                    text,
                    json.dumps(metadata, ensure_ascii=False, allow_nan=False),
                    now.isoformat(),
                    _vector_bytes(vector),
                    self._namespace,
                    selected.id,
                ),
            )
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_fts'").fetchone():
                pk = db.execute(
                    "SELECT pk FROM memory_records WHERE namespace=? AND id=?",
                    (self._namespace, selected.id),
                ).fetchone()[0]
                db.execute("DELETE FROM memory_fts WHERE rowid=?", (pk,))
                db.execute("INSERT INTO memory_fts(rowid,text) VALUES (?,?)", (pk, text))
            updated = MemoryRecord(
                selected.id,
                self._namespace,
                text,
                dict(metadata),
                selected.created_at,
                now,
                self._embedder.name,
            )
            return MemoryWrite("updated", updated, similar[:5])

    def _remember_with_usage(
        self,
        text: str,
        *,
        resolution: Resolution = "auto",
        replace_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[MemoryWrite, EmbeddingUsage]:
        valid = self._text(text)
        values = _metadata(metadata)
        if resolution not in ("auto", "skip", "replace", "keep_both") or (
            replace_id is not None
            and (
                resolution != "replace" or not isinstance(replace_id, str) or not replace_id.strip()
            )
        ):
            raise InvalidMemoryError("Invalid similarity resolution.")
        if resolution == "replace" and replace_id is None:
            raise InvalidMemoryError("Replacement ID is required.")
        vectors, usage = self._embedder._embed([valid])
        return self._remember_embedded(valid, values, vectors[0], resolution, replace_id), usage

    async def _aremember_with_usage(
        self,
        text: str,
        *,
        resolution: Resolution = "auto",
        replace_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[MemoryWrite, EmbeddingUsage]:
        valid = self._text(text)
        values = _metadata(metadata)
        if resolution not in ("auto", "skip", "replace", "keep_both") or (
            replace_id is not None
            and (
                resolution != "replace" or not isinstance(replace_id, str) or not replace_id.strip()
            )
        ):
            raise InvalidMemoryError("Invalid similarity resolution.")
        if resolution == "replace" and replace_id is None:
            raise InvalidMemoryError("Replacement ID is required.")
        vectors, usage = await self._embedder._aembed([valid])
        return await _offload(
            self._remember_embedded, valid, values, vectors[0], resolution, replace_id
        ), usage

    def remember(
        self,
        text: str,
        *,
        resolution: Resolution = "auto",
        replace_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryWrite:
        started = time.monotonic()
        result = self._remember_with_usage(
            text, resolution=resolution, replace_id=replace_id, metadata=metadata
        )[0]
        self._log("remember", started, int(result.record is not None))
        return result

    async def aremember(
        self,
        text: str,
        *,
        resolution: Resolution = "auto",
        replace_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryWrite:
        started = time.monotonic()
        result = (
            await self._aremember_with_usage(
                text, resolution=resolution, replace_id=replace_id, metadata=metadata
            )
        )[0]
        self._log("remember", started, int(result.record is not None))
        return result

    def _search_embedded(
        self,
        query: str,
        vector: tuple[float, ...],
        k: int,
        min_score: float | None,
        filter: dict[str, str | int | float | bool],
    ) -> list[MemoryHit]:
        with _connection(self._path) as db:
            records = self._rows(db)
            self._matching_space(records, len(vector))
            filtered = [
                (record, saved)
                for record, saved in records
                if all(
                    key in record.metadata
                    and type(record.metadata[key]) is type(value)
                    and record.metadata[key] == value
                    for key, value in filter.items()
                )
            ]
            cosine = []
            for record, saved in filtered:
                score = _cosine(vector, saved)
                cosine.append(MemoryHit(record, score, score))
            cosine.sort(
                key=lambda hit: (-hit.cosine, -hit.record.created_at.timestamp(), hit.record.id)
            )
            if self._mode == "cosine":
                return [hit for hit in cosine if min_score is None or hit.score >= min_score][:k]
            tokens = _TOKEN.findall(query)
            bm25: dict[str, int] = {}
            if tokens:
                expression = " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)
                db.row_factory = sqlite3.Row
                found = db.execute(
                    "SELECT r.id FROM memory_fts "
                    "JOIN memory_records r ON r.pk=memory_fts.rowid "
                    "WHERE memory_fts MATCH ? AND r.namespace=? "
                    "ORDER BY bm25(memory_fts), r.id",
                    (expression, self._namespace),
                ).fetchall()
                allowed = {record.id for record, _ in filtered}
                bm25 = {
                    row["id"]: index
                    for index, row in enumerate((row for row in found if row["id"] in allowed), 1)
                }
            cap = max(20, 4 * k)
            semantic_ranks = {hit.record.id: index for index, hit in enumerate(cosine[:cap], 1)}
            lexical_ranks = {id: rank for id, rank in bm25.items() if rank <= cap}
            by_id = {hit.record.id: hit for hit in cosine}
            fused = []
            for id in semantic_ranks.keys() | lexical_ranks.keys():
                source = by_id[id]
                score = (1 / (60 + semantic_ranks[id]) if id in semantic_ranks else 0) + (
                    1 / (60 + lexical_ranks[id]) if id in lexical_ranks else 0
                )
                fused.append(MemoryHit(source.record, score, source.cosine, lexical_ranks.get(id)))
            fused.sort(
                key=lambda hit: (
                    -hit.score,
                    -hit.cosine,
                    -hit.record.created_at.timestamp(),
                    hit.record.id,
                )
            )
            return [hit for hit in fused if min_score is None or hit.score >= min_score][:k]

    def _search_with_usage(
        self,
        query: str,
        *,
        k: int = 5,
        min_score: float | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> tuple[list[MemoryHit], EmbeddingUsage]:
        valid = _nonblank(query, "query")
        _positive(k, "k")
        values = _metadata(filter)
        if min_score is not None and (
            type(min_score) not in (int, float)
            or not math.isfinite(min_score)
            or not ((-1 <= min_score <= 1) if self._mode == "cosine" else (0 <= min_score <= 1))
        ):
            raise InvalidMemoryError("Invalid memory score threshold.")
        with _connection(self._path) as db:
            if not self._rows(db):
                return [], EmbeddingUsage()
        vectors, usage = self._embedder._embed([valid])
        return self._search_embedded(valid, vectors[0], k, min_score, values), usage

    async def _asearch_with_usage(
        self,
        query: str,
        *,
        k: int = 5,
        min_score: float | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> tuple[list[MemoryHit], EmbeddingUsage]:
        valid = _nonblank(query, "query")
        _positive(k, "k")
        values = _metadata(filter)
        if min_score is not None and (
            type(min_score) not in (int, float)
            or not math.isfinite(min_score)
            or not ((-1 <= min_score <= 1) if self._mode == "cosine" else (0 <= min_score <= 1))
        ):
            raise InvalidMemoryError("Invalid memory score threshold.")

        def has_records() -> bool:
            with _connection(self._path) as db:
                return bool(self._rows(db))

        if not await _offload(has_records):
            return [], EmbeddingUsage()
        vectors, usage = await self._embedder._aembed([valid])
        return await _offload(self._search_embedded, valid, vectors[0], k, min_score, values), usage

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        min_score: float | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> list[MemoryHit]:
        started = time.monotonic()
        hits = self._search_with_usage(query, k=k, min_score=min_score, filter=filter)[0]
        self._log("search", started, len(hits), k=k)
        return hits

    async def asearch(
        self,
        query: str,
        *,
        k: int = 5,
        min_score: float | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> list[MemoryHit]:
        started = time.monotonic()
        hits = (await self._asearch_with_usage(query, k=k, min_score=min_score, filter=filter))[0]
        self._log("search", started, len(hits), k=k)
        return hits

    def get(self, id: str) -> MemoryRecord | None:
        started = time.monotonic()
        _nonblank(id, "id")
        with _connection(self._path) as db:
            db.row_factory = sqlite3.Row
            row = db.execute(
                "SELECT * FROM memory_records WHERE namespace=? AND id=?", (self._namespace, id)
            ).fetchone()
            result = _decode(row)[0] if row else None
        self._log("get", started, int(result is not None))
        return result

    def list(self, *, limit: int = 100, offset: int = 0) -> list[MemoryRecord]:
        started = time.monotonic()
        _positive(limit, "limit", maximum=1000)
        if type(offset) is not int or offset < 0:
            raise InvalidMemoryError("offset must be a nonnegative integer.")
        with _connection(self._path) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                "SELECT * FROM memory_records WHERE namespace=? "
                "ORDER BY created_at,id LIMIT ? OFFSET ?",
                (self._namespace, limit, offset),
            ).fetchall()
            result = [_decode(row)[0] for row in rows]
        self._log("list", started, len(result))
        return result

    def delete(self, id: str) -> bool:
        started = time.monotonic()
        _nonblank(id, "id")
        with _connection(self._path, write=True) as db:
            row = db.execute(
                "SELECT pk FROM memory_records WHERE namespace=? AND id=?", (self._namespace, id)
            ).fetchone()
            if row is None:
                self._log("delete", started, 0)
                return False
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_fts'").fetchone():
                db.execute("DELETE FROM memory_fts WHERE rowid=?", (row[0],))
            db.execute(
                "DELETE FROM memory_records WHERE namespace=? AND id=?", (self._namespace, id)
            )
            self._log("delete", started, 1)
            return True

    def clear(self) -> int:
        started = time.monotonic()
        with _connection(self._path, write=True) as db:
            rows = db.execute(
                "SELECT pk FROM memory_records WHERE namespace=?", (self._namespace,)
            ).fetchall()
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='memory_fts'").fetchone():
                db.executemany("DELETE FROM memory_fts WHERE rowid=?", rows)
            db.execute("DELETE FROM memory_records WHERE namespace=?", (self._namespace,))
            count = len(rows)
        self._log("clear", started, count)
        return count


class ConversationStore:
    """Explicit snapshots of complete immutable Responses continuations."""

    def __init__(self, path: str | os.PathLike[str], *, namespace: str) -> None:
        try:
            self._path = Path(path)
        except (TypeError, ValueError):
            raise InvalidMemoryError("Invalid memory database path.") from None
        self._namespace = _nonblank(namespace, "namespace")
        _schema(self._path)

    def __repr__(self) -> str:
        return "ConversationStore()"

    def save(self, key: str, conversation: Conversation) -> None:
        _nonblank(key, "key")
        if not isinstance(conversation, Conversation):
            raise InvalidMemoryError("conversation must be a Conversation.")
        payload = json.dumps(
            {
                "items": conversation.items,
                "model": conversation.model,
                "digest": conversation._prompt_digest,
            },
            ensure_ascii=False,
            allow_nan=False,
        )
        with _connection(self._path, write=True) as db:
            db.execute(
                "INSERT INTO conversation_snapshots(namespace,key,payload) VALUES (?,?,?) "
                "ON CONFLICT(namespace,key) DO UPDATE SET payload=excluded.payload",
                (self._namespace, key, payload),
            )

    def load(self, key: str) -> Conversation | None:
        _nonblank(key, "key")
        with _connection(self._path) as db:
            row = db.execute(
                "SELECT payload FROM conversation_snapshots WHERE namespace=? AND key=?",
                (self._namespace, key),
            ).fetchone()
        if row is None:
            return None
        try:
            data = json.loads(row[0])
            if data == {"items": [], "model": None, "digest": None}:
                return Conversation()
            if (
                not isinstance(data, dict)
                or not isinstance(data.get("items"), list)
                or not isinstance(data.get("model"), str)
                or not isinstance(data.get("digest"), str)
            ):
                raise ValueError("invalid")
            return Conversation._from_items(data["items"], data["model"], data["digest"])
        except (AgentError, ValueError, TypeError, KeyError) as error:
            raise MemoryStoreError("Invalid stored conversation snapshot.") from error

    def delete(self, key: str) -> bool:
        _nonblank(key, "key")
        with _connection(self._path, write=True) as db:
            return bool(
                db.execute(
                    "DELETE FROM conversation_snapshots WHERE namespace=? AND key=?",
                    (self._namespace, key),
                ).rowcount
            )


@dataclass(frozen=True, repr=False)
class MemoryPolicy:
    memory: Memory
    auto_recall: bool = True
    auto_update: bool = True
    recall_k: int = 5
    min_score: float | None = None
    max_recall_chars: int = 4000
    memory_llm: LLM | None = None
    max_transcript_tokens: int = 12000
    summary_chunk_tokens: int = 6000
    summary_max_output_tokens: int = 512
    max_summary_passes: int = 3
    max_chunks_per_pass: int = 32
    max_memory_iterations: int = 16
    max_memory_tool_calls: int = 12

    def __post_init__(self) -> None:
        if (
            not isinstance(self.memory, Memory)
            or type(self.auto_recall) is not bool
            or type(self.auto_update) is not bool
        ):
            raise AgentConfigurationError("Invalid memory policy.")
        if self.memory_llm is not None and not isinstance(self.memory_llm, LLM):
            raise AgentConfigurationError("Invalid memory policy.")
        try:
            for name in (
                "recall_k",
                "max_recall_chars",
                "max_transcript_tokens",
                "summary_chunk_tokens",
                "summary_max_output_tokens",
                "max_summary_passes",
                "max_chunks_per_pass",
                "max_memory_iterations",
                "max_memory_tool_calls",
            ):
                _positive(getattr(self, name), name)
        except InvalidMemoryError:
            raise AgentConfigurationError("Invalid memory policy.") from None
        if self.min_score is not None:
            lower = -1 if self.memory.search_mode == "cosine" else 0
            if (
                type(self.min_score) not in (int, float)
                or not math.isfinite(self.min_score)
                or not lower <= self.min_score <= 1
            ):
                raise AgentConfigurationError("Invalid memory policy.")

    def __repr__(self) -> str:
        return "MemoryPolicy()"
