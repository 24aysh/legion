"""Behavioral tests using standard-library unittest; no network or API keys."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import aclosing, asynccontextmanager
import unittest

from runtime import (
    Final,
    HistoryItem,
    InvalidResponse,
    LimitExceeded,
    Response,
    ToolBatch,
    ToolCall,
    ToolResult,
    User,
    bounded_map,
    run,
)


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_tool_round_trip_and_final_history(self) -> None:
        observed: list[tuple[HistoryItem, ...]] = []

        async def model(history: tuple[HistoryItem, ...]) -> Response:
            observed.append(history)
            if len(observed) == 1:
                return ToolBatch((ToolCall("a", "upper", "hello"),))
            self.assertEqual(history[-1], ToolResult("a", "HELLO"))
            return Final("accepted")

        async def upper(text: str) -> str:
            return text.upper()

        result = await run("start", model=model, tools={"upper": upper})
        self.assertEqual((result.answer, result.requests, result.tool_calls),
                         ("accepted", 2, 1))
        self.assertEqual(observed[0], (User("start"),))
        self.assertEqual(result.history[-1], Final("accepted"))

    async def test_request_budget_prevents_extra_request(self) -> None:
        requests = 0

        async def model(history: tuple[HistoryItem, ...]) -> Response:
            nonlocal requests
            requests += 1
            return ToolBatch((ToolCall(str(requests), "echo", "x"),))

        async def echo(text: str) -> str:
            return text

        with self.assertRaises(LimitExceeded):
            await run("start", model=model, tools={"echo": echo}, max_requests=2)
        self.assertEqual(requests, 2)

    async def test_final_at_request_boundary_is_accepted(self) -> None:
        async def model(history: tuple[HistoryItem, ...]) -> Response:
            return Final("")

        result = await run("start", model=model, tools={}, max_requests=1,
                           max_tool_calls=0)
        self.assertEqual(result.answer, "")
        self.assertEqual(result.requests, 1)

    async def test_invalid_limits_do_no_io(self) -> None:
        async def model(history: tuple[HistoryItem, ...]) -> Response:
            self.fail("invalid config must be rejected before the model call")

        for requests, tools in [(0, 1), (-1, 1), (1, -1)]:
            with self.subTest(requests=requests, tools=tools):
                with self.assertRaises(ValueError):
                    await run("start", model=model, tools={},
                              max_requests=requests, max_tool_calls=tools)

    async def test_batch_budget_preflight_has_no_partial_effects(self) -> None:
        effects: list[str] = []

        async def model(history: tuple[HistoryItem, ...]) -> Response:
            return ToolBatch((ToolCall("a", "write", "first"),
                              ToolCall("b", "write", "second")))

        async def write(text: str) -> str:
            effects.append(text)
            return text

        with self.assertRaises(LimitExceeded):
            await run("start", model=model, tools={"write": write}, max_tool_calls=1)
        self.assertEqual(effects, [])

    async def test_invalid_batch_preflight_has_no_partial_effects(self) -> None:
        effects: list[str] = []

        async def write(text: str) -> str:
            effects.append(text)
            return text

        batches = [
            ToolBatch(()),
            ToolBatch((ToolCall("", "write", "x"),)),
            ToolBatch((ToolCall("a", "write", "x"), ToolCall("a", "write", "y"))),
            ToolBatch((ToolCall("a", "write", "x"), ToolCall("b", "unknown", "y"))),
        ]
        for batch in batches:
            with self.subTest(batch=batch):
                async def model(history: tuple[HistoryItem, ...]) -> Response:
                    return batch

                with self.assertRaises(InvalidResponse):
                    await run("start", model=model, tools={"write": write})
        self.assertEqual(effects, [])

    async def test_duplicate_id_across_turns_is_not_executed_twice(self) -> None:
        effects: list[str] = []

        async def model(history: tuple[HistoryItem, ...]) -> Response:
            return ToolBatch((ToolCall("same", "write", "x"),))

        async def write(text: str) -> str:
            effects.append(text)
            return text

        with self.assertRaises(InvalidResponse):
            await run("start", model=model, tools={"write": write})
        self.assertEqual(effects, ["x"])

    async def test_tool_failure_propagates_and_stops_later_effect(self) -> None:
        effects: list[str] = []
        error = RuntimeError("write failed")

        async def model(history: tuple[HistoryItem, ...]) -> Response:
            return ToolBatch((ToolCall("a", "write", "first"),
                              ToolCall("b", "write", "second")))

        async def write(text: str) -> str:
            effects.append(text)
            raise error

        with self.assertRaises(RuntimeError) as caught:
            await run("start", model=model, tools={"write": write})
        self.assertIs(caught.exception, error)
        self.assertEqual(effects, ["first"])

    async def test_provider_failure_is_not_retried_or_hidden(self) -> None:
        error = OSError("transport down")
        requests = 0

        async def model(history: tuple[HistoryItem, ...]) -> Response:
            nonlocal requests
            requests += 1
            raise error

        with self.assertRaises(OSError) as caught:
            await run("start", model=model, tools={})
        self.assertIs(caught.exception, error)
        self.assertEqual(requests, 1)

    async def test_concurrent_runs_have_isolated_histories(self) -> None:
        both_started = asyncio.Event()
        histories: list[tuple[HistoryItem, ...]] = []

        async def model(history: tuple[HistoryItem, ...]) -> Response:
            histories.append(history)
            if len(histories) == 2:
                both_started.set()
            await both_started.wait()
            self.assertEqual(len(history), 1)
            first = history[0]
            self.assertIsInstance(first, User)
            assert isinstance(first, User)
            return Final(first.text)

        async with asyncio.timeout(10):
            async with asyncio.TaskGroup() as group:
                left = group.create_task(run("left", model=model, tools={}))
                right = group.create_task(run("right", model=model, tools={}))
        self.assertEqual(left.result().answer, "left")
        self.assertEqual(right.result().answer, "right")

    async def test_cancellation_closes_tool_scope_and_propagates(self) -> None:
        started = asyncio.Event()
        cleaned = asyncio.Event()

        async def model(history: tuple[HistoryItem, ...]) -> Response:
            return ToolBatch((ToolCall("a", "wait", "x"),))

        async def wait(text: str) -> str:
            try:
                started.set()
                await asyncio.Event().wait()
                return text
            finally:
                cleaned.set()

        async with asyncio.timeout(10):
            task = asyncio.create_task(run("start", model=model, tools={"wait": wait}))
            try:
                await started.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(cleaned.is_set())
        self.assertTrue(task.cancelled())

    async def test_borrowed_dependency_closes_only_at_caller_exit(self) -> None:
        closed: list[bool] = []

        @asynccontextmanager
        async def connection() -> AsyncIterator[object]:
            try:
                yield object()
            finally:
                closed.append(True)

        async with connection() as borrowed:
            async def model(history: tuple[HistoryItem, ...]) -> Response:
                self.assertIsNotNone(borrowed)
                self.assertEqual(closed, [])
                return Final("ok")

            await run("start", model=model, tools={})
            self.assertEqual(closed, [])
        self.assertEqual(closed, [True])

    async def test_stream_scope_closes_on_public_early_break(self) -> None:
        closed = asyncio.Event()

        async def events() -> AsyncIterator[str]:
            try:
                yield "first"
                yield "second"
            finally:
                closed.set()

        async with aclosing(events()) as stream:
            async for event in stream:
                self.assertEqual(event, "first")
                break
        self.assertTrue(closed.is_set())


class BoundedMapTests(unittest.IsolatedAsyncioTestCase):
    async def test_lazily_admits_only_worker_count_and_preserves_order(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        pulled: list[int] = []
        owned_tasks: set[asyncio.Task[object]] = set()
        active = 0
        peak = 0

        def inputs() -> Iterator[int]:
            for value in range(20):
                pulled.append(value)
                yield value

        async def operation(value: int) -> int:
            nonlocal active, peak
            task = asyncio.current_task()
            assert task is not None
            owned_tasks.add(task)
            active += 1
            peak = max(peak, active)
            if active == 3:
                started.set()
            try:
                await release.wait()
                return value * 2
            finally:
                active -= 1

        async with asyncio.timeout(10):
            task = asyncio.create_task(bounded_map(inputs(), operation, workers=3))
            try:
                await started.wait()
                self.assertEqual(pulled, [0, 1, 2])
                release.set()
                result = await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(result, [value * 2 for value in range(20)])
        self.assertEqual(peak, 3)
        self.assertEqual(active, 0)
        self.assertEqual(len(owned_tasks), 3)
        self.assertTrue(all(worker.done() for worker in owned_tasks))

    async def test_result_order_is_not_completion_order(self) -> None:
        second_finished = asyncio.Event()
        completion: list[int] = []

        async def operation(value: int) -> int:
            if value == 0:
                await second_finished.wait()
            completion.append(value)
            if value == 1:
                second_finished.set()
            return value

        async with asyncio.timeout(10):
            result = await bounded_map([0, 1], operation, workers=2)
        self.assertEqual(completion, [1, 0])
        self.assertEqual(result, [0, 1])

    async def test_failure_cancels_and_awaits_sibling(self) -> None:
        sibling_started = asyncio.Event()
        sibling_cleaned = asyncio.Event()
        owned_tasks: set[asyncio.Task[object]] = set()

        async def operation(value: int) -> int:
            task = asyncio.current_task()
            assert task is not None
            owned_tasks.add(task)
            if value == 0:
                await sibling_started.wait()
                raise ValueError("failed item")
            try:
                sibling_started.set()
                await asyncio.Event().wait()
                return value
            finally:
                sibling_cleaned.set()

        async with asyncio.timeout(10):
            with self.assertRaises(ExceptionGroup) as caught:
                await bounded_map([0, 1], operation, workers=2)
        self.assertEqual(len(caught.exception.exceptions), 1)
        self.assertIsInstance(caught.exception.exceptions[0], ValueError)
        self.assertTrue(sibling_cleaned.is_set())
        self.assertTrue(all(task.done() for task in owned_tasks))

    async def test_external_cancellation_drains_all_workers(self) -> None:
        all_started = asyncio.Event()
        owned_tasks: set[asyncio.Task[object]] = set()
        cleaned: set[int] = set()

        async def operation(value: int) -> int:
            task = asyncio.current_task()
            assert task is not None
            owned_tasks.add(task)
            if len(owned_tasks) == 2:
                all_started.set()
            try:
                await asyncio.Event().wait()
                return value
            finally:
                cleaned.add(value)

        async with asyncio.timeout(10):
            task = asyncio.create_task(bounded_map(range(10), operation, workers=2))
            try:
                await all_started.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(cleaned, {0, 1})
        self.assertTrue(all(worker.done() for worker in owned_tasks))

    async def test_empty_input_and_invalid_worker_count(self) -> None:
        async def operation(value: int) -> int:
            self.fail("no operation expected")

        self.assertEqual(await bounded_map([], operation, workers=2), [])
        for workers in [0, -1]:
            with self.assertRaises(ValueError):
                await bounded_map([1], operation, workers=workers)


if __name__ == "__main__":
    unittest.main()
