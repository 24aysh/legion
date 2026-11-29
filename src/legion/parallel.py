"""Bounded, stateless fan-out followed by one merger agent run."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from .agent import Agent, AgentResult
from .exceptions import ParallelConfigurationError, ParallelMergerError, ParallelTaskError
from .llm import Usage
from .orchestration import Task, TaskResult, _input, _validate_input

_LOGGER = logging.getLogger("legion")
_MERGE_INSTRUCTION = (
    "Combine the task outputs into one coherent answer to the original request. "
    "Use relevant findings from every task and note disagreements or uncertainty. "
    "Output only the final answer."
)


def _usage(results: Sequence[TaskResult]) -> Usage:
    return Usage(
        prompt_tokens=sum(item.agent_result.usage.prompt_tokens for item in results),
        completion_tokens=sum(item.agent_result.usage.completion_tokens for item in results),
        total_tokens=sum(item.agent_result.usage.total_tokens for item in results),
    )


def _add_usage(first: Usage, second: Usage) -> Usage:
    return Usage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        total_tokens=first.total_tokens + second.total_tokens,
    )


@dataclass(repr=False)
class ParallelPartialResult:
    task_results: list[TaskResult]
    worker_usage: Usage
    output: str = ""

    def __repr__(self) -> str:
        return "ParallelPartialResult()"


@dataclass(repr=False)
class ParallelResult:
    output: str
    task_results: list[TaskResult]
    merger_result: AgentResult
    worker_usage: Usage
    merger_usage: Usage
    usage: Usage

    def __getitem__(self, task_name: str) -> TaskResult:
        for result in self.task_results:
            if result.task_name == task_name:
                return result
        raise KeyError(task_name)

    def __str__(self) -> str:
        return self.output

    def __repr__(self) -> str:
        return "ParallelResult()"


def _ordered(slots: Sequence[TaskResult | None]) -> list[TaskResult]:
    return [result for result in slots if result is not None]


def _partial(slots: Sequence[TaskResult | None]) -> ParallelPartialResult:
    completed = _ordered(slots)
    return ParallelPartialResult(completed, _usage(completed))


def _merger_input(original: str, results: Sequence[TaskResult]) -> str:
    entries = "\n\n".join("## " + item.task_name + "\n" + item.output for item in results)
    return "\n\n".join(
        (
            "Original request:\n" + original,
            "Task outputs:\n\n" + entries,
            "Instruction:\n" + _MERGE_INSTRUCTION,
        )
    )


@dataclass(frozen=True, init=False, repr=False)
class ParallelLegion:
    tasks: tuple[Task, ...]
    merger: Agent
    max_concurrency: int
    _names: tuple[str, ...] = field(repr=False)

    def __init__(self, *, tasks: Sequence[Task], merger: Agent, max_concurrency: int = 4) -> None:
        if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
            raise ParallelConfigurationError("tasks must be a sequence of at least two Tasks.")
        selected = tuple(tasks)
        if len(selected) < 2 or any(not isinstance(task, Task) for task in selected):
            raise ParallelConfigurationError("tasks must be a sequence of at least two Tasks.")
        if len({id(task) for task in selected}) != len(selected):
            raise ParallelConfigurationError("tasks must have unique identities.")
        if len({id(task.agent) for task in selected}) != len(selected):
            raise ParallelConfigurationError("task agents must have unique identities.")
        names = tuple(task.name or f"task_{i}" for i, task in enumerate(selected, 1))
        if len(set(names)) != len(names):
            raise ParallelConfigurationError("task names must be unique.")
        if not isinstance(merger, Agent):
            raise ParallelConfigurationError("merger must be an Agent.")
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ParallelConfigurationError("max_concurrency must be a positive integer.")
        object.__setattr__(self, "tasks", selected)
        object.__setattr__(self, "merger", merger)
        object.__setattr__(self, "max_concurrency", max_concurrency)
        object.__setattr__(self, "_names", names)

    def __repr__(self) -> str:
        return "ParallelLegion()"

    def _sync_worker(self, index: int, original: str, in_flight: int) -> TaskResult:
        task = self.tasks[index]
        name = self._names[index]
        prompt = _input(original, task, [])
        started = time.monotonic()
        _LOGGER.debug(
            "Parallel worker started",
            extra={"task_name": name, "task_index": index + 1, "in_flight": in_flight},
        )
        try:
            result = task.agent.run(prompt)
        except BaseException:
            _LOGGER.debug(
                "Parallel worker failed",
                extra={
                    "task_name": name,
                    "task_index": index + 1,
                    "in_flight": in_flight,
                    "duration": time.monotonic() - started,
                    "status": "failed",
                },
            )
            raise
        _LOGGER.debug(
            "Parallel worker completed",
            extra={
                "task_name": name,
                "task_index": index + 1,
                "in_flight": in_flight,
                "duration": time.monotonic() - started,
                "status": "completed",
                "usage": result.usage.model_dump(),
            },
        )
        return TaskResult(task, name, prompt, result, result.output)

    async def _async_worker(self, index: int, original: str, in_flight: int) -> TaskResult:
        task = self.tasks[index]
        name = self._names[index]
        prompt = _input(original, task, [])
        started = time.monotonic()
        _LOGGER.debug(
            "Parallel worker started",
            extra={"task_name": name, "task_index": index + 1, "in_flight": in_flight},
        )
        try:
            result = await task.agent.arun(prompt)
        except BaseException as exc:
            _LOGGER.debug(
                "Parallel worker stopped",
                extra={
                    "task_name": name,
                    "task_index": index + 1,
                    "in_flight": in_flight,
                    "duration": time.monotonic() - started,
                    "status": "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                },
            )
            raise
        _LOGGER.debug(
            "Parallel worker completed",
            extra={
                "task_name": name,
                "task_index": index + 1,
                "in_flight": in_flight,
                "duration": time.monotonic() - started,
                "status": "completed",
                "usage": result.usage.model_dump(),
            },
        )
        return TaskResult(task, name, prompt, result, result.output)

    def _finish(self, original: str, slots: Sequence[TaskResult | None]) -> ParallelResult:
        results = _ordered(slots)
        partial = _partial(slots)
        started = time.monotonic()
        _LOGGER.debug("Parallel merger started", extra={"worker_count": len(results)})
        try:
            merged = self.merger.run(_merger_input(original, results))
        except Exception as exc:
            _LOGGER.debug(
                "Parallel merger failed",
                extra={"duration": time.monotonic() - started, "status": "failed"},
            )
            raise ParallelMergerError(partial) from exc
        _LOGGER.debug(
            "Parallel merger completed",
            extra={
                "duration": time.monotonic() - started,
                "status": "completed",
                "usage": merged.usage.model_dump(),
            },
        )
        return ParallelResult(
            merged.output,
            results,
            merged,
            partial.worker_usage,
            merged.usage,
            _add_usage(partial.worker_usage, merged.usage),
        )

    async def _afinish(self, original: str, slots: Sequence[TaskResult | None]) -> ParallelResult:
        results = _ordered(slots)
        partial = _partial(slots)
        started = time.monotonic()
        _LOGGER.debug("Parallel merger started", extra={"worker_count": len(results)})
        try:
            merged = await self.merger.arun(_merger_input(original, results))
        except Exception as exc:
            _LOGGER.debug(
                "Parallel merger failed",
                extra={"duration": time.monotonic() - started, "status": "failed"},
            )
            raise ParallelMergerError(partial) from exc
        _LOGGER.debug(
            "Parallel merger completed",
            extra={
                "duration": time.monotonic() - started,
                "status": "completed",
                "usage": merged.usage.model_dump(),
            },
        )
        return ParallelResult(
            merged.output,
            results,
            merged,
            partial.worker_usage,
            merged.usage,
            _add_usage(partial.worker_usage, merged.usage),
        )

    def run(self, input: str) -> ParallelResult:
        _validate_input(input)
        started = time.monotonic()
        capacity = min(self.max_concurrency, len(self.tasks))
        slots: list[TaskResult | None] = [None] * len(self.tasks)
        failures: dict[int, Exception] = {}
        active: dict[Future[TaskResult], int] = {}
        next_index = 0
        try:
            with ThreadPoolExecutor(max_workers=capacity) as pool:
                while next_index < len(self.tasks) and len(active) < capacity:
                    future = pool.submit(self._sync_worker, next_index, input, len(active) + 1)
                    active[future] = next_index
                    next_index += 1
                while active:
                    done, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in sorted(done, key=lambda item: active[item]):
                        index = active.pop(future)
                        try:
                            slots[index] = future.result()
                        except Exception as exc:
                            failures[index] = exc
                    if not failures:
                        while next_index < len(self.tasks) and len(active) < capacity:
                            future = pool.submit(
                                self._sync_worker, next_index, input, len(active) + 1
                            )
                            active[future] = next_index
                            next_index += 1
            if failures:
                ordered = {self._names[index]: failures[index] for index in sorted(failures)}
                first = next(iter(ordered))
                raise ParallelTaskError(first, ordered, _partial(slots)) from ordered[first]
            return self._finish(input, slots)
        finally:
            self._log_fanout(started, capacity, next_index, slots, len(failures))

    async def arun(self, input: str) -> ParallelResult:
        _validate_input(input)
        started = time.monotonic()
        capacity = min(self.max_concurrency, len(self.tasks))
        slots: list[TaskResult | None] = [None] * len(self.tasks)
        failures: dict[int, Exception] = {}
        active: dict[asyncio.Task[TaskResult], int] = {}
        next_index = 0
        try:
            while next_index < len(self.tasks) and len(active) < capacity:
                child = asyncio.create_task(self._async_worker(next_index, input, len(active) + 1))
                active[child] = next_index
                next_index += 1
            while active:
                done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                for child in sorted(done, key=lambda item: active[item]):
                    index = active.pop(child)
                    try:
                        slots[index] = child.result()
                    except Exception as exc:
                        failures[index] = exc
                if failures:
                    await self._drain_async(active, slots, failures, cancel=True)
                    break
                while next_index < len(self.tasks) and len(active) < capacity:
                    child = asyncio.create_task(
                        self._async_worker(next_index, input, len(active) + 1)
                    )
                    active[child] = next_index
                    next_index += 1
            if failures:
                ordered = {self._names[index]: failures[index] for index in sorted(failures)}
                first = next(iter(ordered))
                raise ParallelTaskError(first, ordered, _partial(slots)) from ordered[first]
            return await self._afinish(input, slots)
        except BaseException:
            await self._drain_async(active, slots, failures, cancel=True)
            raise
        finally:
            self._log_fanout(started, capacity, next_index, slots, len(failures))

    @staticmethod
    async def _drain_async(
        active: dict[asyncio.Task[TaskResult], int],
        slots: list[TaskResult | None],
        failures: dict[int, Exception],
        *,
        cancel: bool,
    ) -> None:
        children = list(active)
        if cancel:
            for child in children:
                child.cancel()
        if children:
            outcomes = await asyncio.gather(*children, return_exceptions=True)
            for child, outcome in zip(children, outcomes):
                index = active.pop(child)
                if isinstance(outcome, Exception):
                    failures[index] = outcome
                elif isinstance(outcome, BaseException):
                    if not isinstance(outcome, asyncio.CancelledError):
                        raise outcome
                else:
                    slots[index] = outcome

    def _log_fanout(
        self,
        started: float,
        capacity: int,
        admitted: int,
        slots: Sequence[TaskResult | None],
        failed: int,
    ) -> None:
        completed = _ordered(slots)
        _LOGGER.debug(
            "Parallel fan-out finished",
            extra={
                "worker_count": len(self.tasks),
                "capacity": capacity,
                "duration": time.monotonic() - started,
                "succeeded": len(completed),
                "failed": failed,
                "cancelled": admitted - len(completed) - failed,
                "usage": _usage(completed).model_dump(),
            },
        )
