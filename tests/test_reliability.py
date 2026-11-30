"""Offline v9.0 retry and durable graph behavior."""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict

import httpx
import openai
import pytest
from conftest import FakeAsyncClient, FakeClient

from legion import (
    END,
    LLM,
    START,
    CheckpointBusyError,
    CheckpointError,
    CheckpointVersionError,
    RateLimitError,
    RetryConfigurationError,
    RetryPolicy,
    SQLiteCheckpointer,
    StateGraph,
    StateGraphConfigurationError,
    StateGraphExecutionError,
)


class State(TypedDict):
    value: int


def graph(store: SQLiteCheckpointer, first: Any, second: Any, version: str = "1") -> Any:
    builder = StateGraph(State)
    builder.add_node("first", first).add_node("second", second)
    builder.add_edge(START, "first").add_edge("first", "second").add_edge("second", END)
    return builder.compile(checkpointer=store, version=version)


def rate_error(*, quota: bool = False, retry_after: str | None = None) -> openai.RateLimitError:
    request = httpx.Request("POST", "https://example.invalid")
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    return openai.RateLimitError(
        "private provider message",
        response=httpx.Response(429, request=request, headers=headers),
        body={"error": {"code": "insufficient_quota" if quota else "rate_limit_exceeded"}},
    )


class Scripted(FakeClient):
    def __init__(self, failures: list[Exception]) -> None:
        super().__init__()
        self.failures = failures

    def create(self, **kwargs: Any) -> Any:
        if self.failures:
            error = self.failures.pop(0)
            self.calls.append(kwargs)
            raise error
        return super().create(**kwargs)


class AsyncScripted(FakeAsyncClient):
    def __init__(self, failures: list[Exception]) -> None:
        super().__init__()
        self.failures = failures

    async def create(self, **kwargs: Any) -> Any:
        if self.failures:
            error = self.failures.pop(0)
            self.calls.append(kwargs)
            raise error
        return await super().create(**kwargs)


def test_R1_R2_R3_R4_R5_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    import legion.reliability as reliability

    clock = [0.0]
    delays: list[float] = []
    monkeypatch.setattr(reliability.time, "monotonic", lambda: clock[0])

    def sleep(value: float) -> None:
        delays.append(value)
        clock[0] += value

    monkeypatch.setattr(reliability.time, "sleep", sleep)
    client = Scripted([rate_error(), rate_error()])
    llm = LLM("m", client=client, retry=RetryPolicy(jitter=0))
    assert llm.complete([{"role": "user", "content": "hi"}]).content == "hello"
    assert len(client.calls) == 3 and delays == [0.25, 0.5]
    assert client.calls[0]["input"] == client.calls[1]["input"]
    assert client.calls[2]["messages"] == client.calls[0]["input"]

    client = Scripted([rate_error(quota=True)])
    with pytest.raises(RateLimitError):
        LLM("m", client=client, retry=RetryPolicy(jitter=0)).complete(
            [{"role": "user", "content": "hi"}]
        )
    assert len(client.calls) == 1
    assert len(delays) == 2

    client = Scripted([rate_error(retry_after="2")])
    LLM("m", client=client, retry=RetryPolicy(jitter=0)).complete(
        [{"role": "user", "content": "hi"}]
    )
    assert delays[-1] == 2

    client = Scripted([rate_error(retry_after="60")])
    with pytest.raises(RateLimitError):
        LLM("m", client=client, retry=RetryPolicy(max_elapsed=1, jitter=0)).complete(
            [{"role": "user", "content": "hi"}]
        )
    assert len(client.calls) == 1

    with pytest.raises(RetryConfigurationError):
        RetryPolicy(max_attempts=True)
    with pytest.raises(RetryConfigurationError):
        LLM("m", client=FakeClient(), retry="bad")  # type: ignore[arg-type]


@pytest.mark.parametrize("status", [408, 409, 500, 502, 503, 504])
def test_R3_transient_statuses(status: int, monkeypatch: pytest.MonkeyPatch) -> None:
    import legion.reliability as reliability

    monkeypatch.setattr(reliability.time, "sleep", lambda delay: None)
    request = httpx.Request("POST", "https://example.invalid")
    error = openai.APIStatusError(
        "private status body", response=httpx.Response(status, request=request), body={}
    )
    client = Scripted([error])
    assert (
        LLM("m", client=client, retry=RetryPolicy(jitter=0))
        .complete([{"role": "user", "content": "hi"}])
        .content
        == "hello"
    )
    assert len(client.calls) == 2


def test_R1_R6_owned_client_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import legion.reliability as reliability

    options: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    failures = [rate_error()]
    from conftest import response, responses_view

    class Owned:
        def __init__(self, **kwargs: Any) -> None:
            options.append(kwargs)
            self.responses = SimpleNamespace(create=self.create)

        def create(self, **kwargs: Any) -> Any:
            calls.append(kwargs)
            if failures:
                raise failures.pop()
            return responses_view(response())

        def __enter__(self) -> Owned:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr(openai, "OpenAI", Owned)
    monkeypatch.setattr(reliability.time, "sleep", lambda delay: None)
    llm = LLM("m", api_key="private-key", retry=RetryPolicy(max_elapsed=2, jitter=0))
    assert llm.complete([{"role": "user", "content": "hi"}]).content == "hello"
    assert options == [{"api_key": "private-key", "max_retries": 0}]
    assert len(calls) == 2 and all(0 < call["timeout"] <= 2 for call in calls)
    assert "private-key" not in repr(llm)

    once = Scripted([rate_error()])
    error = once.failures[0]
    with pytest.raises(RateLimitError) as raised:
        LLM("m", client=once).complete([{"role": "user", "content": "hi"}])
    assert len(once.calls) == 1 and raised.value.__cause__ is error


async def test_R3_async_retry_and_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    import legion.reliability as reliability

    async def no_wait(_: float) -> None:
        return None

    monkeypatch.setattr(reliability.asyncio, "sleep", no_wait)
    client = AsyncScripted([rate_error()])
    result = await LLM("m", async_client=client, retry=RetryPolicy(jitter=0)).acomplete(
        [{"role": "user", "content": "hi"}]
    )
    assert result.content == "hello" and len(client.calls) == 2


async def test_R6_async_retry_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    import legion.reliability as reliability

    sleeping = asyncio.Event()

    async def wait(_: float) -> None:
        sleeping.set()
        await asyncio.Future()

    monkeypatch.setattr(reliability.asyncio, "sleep", wait)
    client = AsyncScripted([rate_error()])
    task = asyncio.create_task(
        LLM("m", async_client=client, retry=RetryPolicy()).acomplete(
            [{"role": "user", "content": "hi"}]
        )
    )
    await sleeping.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(client.calls) == 1


def test_R5_invalid_header_and_R8_count(monkeypatch: pytest.MonkeyPatch) -> None:
    import legion.reliability as reliability

    waits: list[float] = []
    monkeypatch.setattr(reliability.time, "sleep", waits.append)
    count_calls: list[dict[str, Any]] = []
    errors = [rate_error(retry_after="not-a-date")]

    def count(**kwargs: Any) -> Any:
        count_calls.append(kwargs)
        if errors:
            raise errors.pop()
        return SimpleNamespace(input_tokens=7)

    client = SimpleNamespace(responses=SimpleNamespace(input_tokens=SimpleNamespace(count=count)))
    llm = LLM("m", client=client, retry=RetryPolicy(jitter=0))
    assert llm.count_input_tokens([{"role": "user", "content": "hi"}]) == 7
    assert len(count_calls) == 2 and waits == [0.25]


def test_R2_override_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    import legion.reliability as reliability

    monkeypatch.setattr(reliability.time, "sleep", lambda delay: None)
    client = Scripted([rate_error()])
    llm = LLM("m", client=client, retry=RetryPolicy(jitter=0))
    result = llm.complete([{"role": "user", "content": "hi"}])
    assert result.content
    assert len(client.calls) == 2
    from legion import ConfigurationError

    with pytest.raises(ConfigurationError):
        llm.complete([{"role": "user", "content": "hi"}], retry=RetryPolicy())


def test_P1_P3_P8_checkpoint_resume(tmp_path: Path) -> None:
    store = SQLiteCheckpointer(tmp_path / "run.db")
    calls: list[str] = []
    fail = [True]

    def first(state: State) -> dict[str, int]:
        calls.append("first")
        return {"value": state["value"] + 1}

    def second(state: State) -> dict[str, int]:
        calls.append("second")
        if fail and fail.pop(0):
            raise ValueError("private node message")
        return {"value": state["value"] + 1}

    compiled = graph(store, first, second)
    with pytest.raises(StateGraphExecutionError):
        compiled.invoke({"value": 1}, execution_id="run")
    checkpoint = store.get("run")
    assert checkpoint is not None
    assert checkpoint.sequence == 1
    assert checkpoint.status == "interrupted"
    assert checkpoint.state == {"value": 2}
    assert checkpoint.ready_nodes == ("second",)
    assert compiled.resume("run") == {"value": 3}
    assert calls == ["first", "second", "second"]
    reopened = SQLiteCheckpointer(tmp_path / "run.db")
    assert reopened.get("run") is not None
    assert compiled.resume("run") == {"value": 3}
    assert calls == ["first", "second", "second"]
    reopened.delete("run")
    assert reopened.get("run") is None


def test_P5_busy_force_and_version(tmp_path: Path) -> None:
    store = SQLiteCheckpointer(tmp_path / "run.db")
    entered = threading.Event()
    release = threading.Event()

    def first(state: State) -> dict[str, int]:
        entered.set()
        assert release.wait(3)
        return {"value": 2}

    compiled = graph(store, first, lambda state: {})
    errors: list[BaseException] = []

    def invoke() -> None:
        try:
            compiled.invoke({"value": 1}, execution_id="run")
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=invoke)
    thread.start()
    assert entered.wait(3)
    with pytest.raises(CheckpointBusyError):
        compiled.resume("run")
    with pytest.raises(CheckpointBusyError):
        store.recover("run")
    store.recover("run", force=True)
    release.set()
    thread.join(3)
    assert len(errors) == 1 and isinstance(errors[0], CheckpointBusyError)
    with pytest.raises(CheckpointVersionError):
        graph(store, first, lambda state: {}, version="2").resume("run")


def test_P7_json_and_default(tmp_path: Path) -> None:
    store = SQLiteCheckpointer(tmp_path / "run.db")
    compiled = graph(store, lambda state: {"value": 2}, lambda state: {})
    with pytest.raises(StateGraphConfigurationError):
        compiled.invoke({"value": 1})
    assert compiled.invoke({"value": 1}, execution_id="run") == {"value": 2}
    with pytest.raises(CheckpointBusyError):
        compiled.invoke({"value": 1}, execution_id="run")

    builder = StateGraph(State)
    builder.add_node("node", lambda state: {}).add_edge(START, "node").add_edge("node", END)
    assert builder.compile().invoke({"value": 1}) == {"value": 1}


def test_P2_branch_join_resume(tmp_path: Path) -> None:
    store = SQLiteCheckpointer(tmp_path / "branch.db")
    calls: list[str] = []
    fail = [True]
    builder = StateGraph(State)

    def root(state: State) -> dict[str, int]:
        calls.append("root")
        return {}

    def even(state: State) -> dict[str, int]:
        calls.append("even")
        return {"value": 2}

    def odd(state: State) -> dict[str, int]:
        calls.append("odd")
        return {"value": 3}

    def join(state: State) -> dict[str, int]:
        calls.append("join")
        if fail and fail.pop():
            raise ValueError("interrupted")
        return {"value": state["value"] + 1}

    for name, fn in (("root", root), ("even", even), ("odd", odd), ("join", join)):
        builder.add_node(name, fn)
    builder.add_edge(START, "root")
    builder.add_conditional_edges(
        "root",
        lambda state: "even" if state["value"] % 2 == 0 else "odd",
        {"even": "even", "odd": "odd"},
    )
    builder.add_edge("even", "join").add_edge("odd", "join").add_edge("join", END)
    compiled = builder.compile(checkpointer=store, version="branch-1")
    with pytest.raises(StateGraphExecutionError):
        compiled.invoke({"value": 4}, execution_id="branch")
    checkpoint = store.get("branch")
    assert checkpoint is not None
    assert checkpoint.sequence == 2 and checkpoint.ready_nodes == ("join",)
    assert compiled.resume("branch") == {"value": 3}
    assert calls == ["root", "even", "join", "join"]


def test_P4_atomic_failed_write(tmp_path: Path) -> None:
    path = tmp_path / "failed.db"
    store = SQLiteCheckpointer(path)
    later: list[bool] = []

    def first(state: State) -> dict[str, int]:
        with sqlite3.connect(path) as connection:
            connection.execute(
                "CREATE TRIGGER deny_checkpoint BEFORE UPDATE OF sequence "
                "ON legion_checkpoints BEGIN SELECT RAISE(ABORT, 'private db text'); END"
            )
        return {"value": 2}

    compiled = graph(store, first, lambda state: later.append(True) or {})
    with pytest.raises(CheckpointError) as caught:
        compiled.invoke({"value": 1}, execution_id="atomic")
    assert caught.value.checkpoint is not None
    assert caught.value.checkpoint.sequence == 0
    checkpoint = store.get("atomic")
    assert checkpoint is not None
    assert checkpoint.sequence == 0 and checkpoint.state == {"value": 1}
    assert not later
    assert "private db text" not in str(caught.value)


def test_P7_P9_invalid_records_and_state(tmp_path: Path) -> None:
    path = tmp_path / "invalid.db"
    store = SQLiteCheckpointer(path)

    def fails(state: State) -> dict[str, int]:
        raise ValueError("private failure text")

    compiled = graph(store, fails, lambda state: {})
    with pytest.raises(CheckpointError):
        compiled.resume("missing")
    with pytest.raises(StateGraphExecutionError):
        compiled.invoke({"value": 1}, execution_id="bad")
    checkpoint = store.get("bad")
    assert checkpoint is not None
    checkpoint.state["value"] = 123
    assert store.get("bad").state == {"value": 1}  # type: ignore[union-attr]
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE legion_checkpoints SET cursor=? WHERE execution_id='bad'",
            (
                json.dumps(
                    {
                        "ready": ["unknown"],
                        "completed": [],
                        "pending": {},
                        "active": {},
                        "end_active": False,
                    }
                ),
            ),
        )
    with pytest.raises(CheckpointError):
        compiled.resume("bad")

    class FloatState(TypedDict):
        value: float

    builder = StateGraph(FloatState)
    builder.add_node("node", lambda state: {}).add_edge(START, "node").add_edge("node", END)
    with pytest.raises(CheckpointError):
        builder.compile(checkpointer=store, version="float-1").invoke(
            {"value": math.nan}, execution_id="nan"
        )
    assert store.get("nan") is None
    with pytest.raises(StateGraphConfigurationError):
        builder.compile().invoke({"value": 1.0}, execution_id="no-store")


def test_P10_no_exception_in_database(tmp_path: Path) -> None:
    path = tmp_path / "private.db"
    store = SQLiteCheckpointer(path)

    def fail(state: State) -> dict[str, int]:
        raise ValueError("private exception text")

    compiled = graph(store, fail, lambda state: {})
    with pytest.raises(StateGraphExecutionError):
        compiled.invoke({"value": 17}, execution_id="private-run")
    raw = path.read_bytes()
    assert b"private exception text" not in raw
    assert b"17" in raw


async def test_P1_P6_async_checkpoint_resume(tmp_path: Path) -> None:
    store = SQLiteCheckpointer(tmp_path / "async.db")
    attempts = 0

    async def first(state: State) -> dict[str, int]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ValueError("fail once")
        return {"value": state["value"] + 1}

    compiled = graph(store, first, lambda state: {"value": state["value"] + 1})
    with pytest.raises(StateGraphExecutionError):
        await compiled.ainvoke({"value": 1}, execution_id="async")
    assert (await compiled.aresume("async")) == {"value": 3}
    assert attempts == 2
    assert store.get("async").status == "completed"  # type: ignore[union-attr]


async def test_P6_async_cancel_and_resume(tmp_path: Path) -> None:
    store = SQLiteCheckpointer(tmp_path / "run.db")
    entered = asyncio.Event()

    async def first(state: State) -> dict[str, int]:
        entered.set()
        await asyncio.Future()
        return {"value": 2}

    compiled = graph(store, first, lambda state: {})
    running = asyncio.create_task(compiled.ainvoke({"value": 1}, execution_id="run"))
    await asyncio.wait_for(entered.wait(), 3)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    checkpoint = store.get("run")
    assert checkpoint is not None and checkpoint.status == "interrupted"
