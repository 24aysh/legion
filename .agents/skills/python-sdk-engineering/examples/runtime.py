"""Small, async-only teaching runtime. Read CONTRACTS.md before adapting it."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TypeAlias, TypeVar


@dataclass(frozen=True)
class User:
    text: str


@dataclass(frozen=True)
class Final:
    text: str


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    argument: str


@dataclass(frozen=True)
class ToolBatch:
    calls: tuple[ToolCall, ...]


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    text: str


Response: TypeAlias = Final | ToolBatch
HistoryItem: TypeAlias = User | Final | ToolBatch | ToolResult
Model: TypeAlias = Callable[[tuple[HistoryItem, ...]], Awaitable[Response]]
Tool: TypeAlias = Callable[[str], Awaitable[str]]


@dataclass(frozen=True)
class RunResult:
    answer: str
    history: tuple[HistoryItem, ...]
    requests: int
    tool_calls: int


class LimitExceeded(RuntimeError):
    """The run exhausted its configured budget before starting more work."""


class InvalidResponse(ValueError):
    """The normalized response violates this runtime's supported contract."""


async def run(
    prompt: str,
    *,
    model: Model,
    tools: Mapping[str, Tool],
    max_requests: int = 8,
    max_tool_calls: int = 16,
) -> RunResult:
    """Run with fresh state, serial tools and borrowed model/tool dependencies.

    Preflight the whole tool batch before invoking any member. This does not
    make its effects transactional. Exceptions and cancellation propagate.
    A request means one model callback; hidden adapter retries are outside
    this counter and need their own explicit bounded policy.
    """
    if max_requests < 1 or max_tool_calls < 0:
        raise ValueError("max_requests must be >= 1 and max_tool_calls >= 0")

    available_tools = dict(tools)
    history: list[HistoryItem] = [User(prompt)]
    seen_ids: set[str] = set()
    tool_calls = 0

    for request_number in range(1, max_requests + 1):
        response = await model(tuple(history))
        if isinstance(response, Final):
            history.append(response)
            return RunResult(response.text, tuple(history), request_number, tool_calls)
        if not isinstance(response, ToolBatch) or not response.calls:
            raise InvalidResponse("expected a final answer or a nonempty tool batch")

        batch_ids = [call.call_id for call in response.calls]
        if any(not call_id for call_id in batch_ids):
            raise InvalidResponse("tool call IDs must be nonempty")
        if len(set(batch_ids)) != len(batch_ids) or seen_ids.intersection(batch_ids):
            raise InvalidResponse("tool call IDs must be unique within a run")
        unknown = {call.name for call in response.calls} - available_tools.keys()
        if unknown:
            raise InvalidResponse(f"unknown tools: {sorted(unknown)!r}")
        if tool_calls + len(response.calls) > max_tool_calls:
            raise LimitExceeded("tool call budget would be exceeded")

        seen_ids.update(batch_ids)
        history.append(response)
        for call in response.calls:
            tool_calls += 1
            value = await available_tools[call.name](call.argument)
            history.append(ToolResult(call.call_id, value))

    raise LimitExceeded("request budget exhausted")


T = TypeVar("T")
R = TypeVar("R")


async def bounded_map(
    items: Iterable[T],
    operation: Callable[[T], Awaitable[R]],
    *,
    workers: int,
) -> list[R]:
    """Map a finite, nonblocking iterable with bounded task/input admission.

    Fixed workers pull one item at a time. Result order follows input order.
    Failure cancels siblings; TaskGroup's ExceptionGroup propagates. Results
    occupy O(n) memory; this is not an unbounded streaming output API.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    indexed = enumerate(items)
    results: dict[int, R] = {}

    async def worker() -> None:
        # Pulling the next item and assigning its index contains no await.
        # The iterator belongs to these workers on this event loop only.
        for index, item in indexed:
            results[index] = await operation(item)

    async with asyncio.TaskGroup() as group:
        for index in range(workers):
            group.create_task(worker(), name=f"sdk-example-worker-{index}")

    return [results[index] for index in range(len(results))]
