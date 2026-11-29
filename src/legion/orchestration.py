"""Stateless, sequential handoff across existing agents."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from .agent import Agent, AgentResult
from .exceptions import (
    OrchestrationConfigurationError,
    OrchestrationInputError,
    TaskExecutionError,
)
from .llm import Usage

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_LOGGER = logging.getLogger("legion")


@dataclass(frozen=True, init=False, repr=False)
class Task:
    description: str
    expected_output: str
    agent: Agent
    name: str | None

    def __init__(
        self, *, description: str, expected_output: str, agent: Agent, name: str | None = None
    ) -> None:
        if not isinstance(description, str) or not description.strip():
            raise OrchestrationConfigurationError("description must be a nonblank string.")
        if not isinstance(expected_output, str) or not expected_output.strip():
            raise OrchestrationConfigurationError("expected_output must be a nonblank string.")
        if not isinstance(agent, Agent):
            raise OrchestrationConfigurationError("agent must be an Agent.")
        if name is not None and (not isinstance(name, str) or _NAME.fullmatch(name) is None):
            raise OrchestrationConfigurationError("name must be a valid task identifier.")
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "expected_output", expected_output)
        object.__setattr__(self, "agent", agent)
        object.__setattr__(self, "name", name)

    def __repr__(self) -> str:
        return "Task()"


@dataclass(frozen=True, repr=False)
class TaskResult:
    task: Task
    task_name: str
    input: str
    agent_result: AgentResult
    output: str

    def __repr__(self) -> str:
        return "TaskResult()"


@dataclass(repr=False)
class LegionResult:
    output: str
    task_results: list[TaskResult]
    usage: Usage

    def __getitem__(self, task_name: str) -> TaskResult:
        for result in self.task_results:
            if result.task_name == task_name:
                return result
        raise KeyError(task_name)

    def __str__(self) -> str:
        return self.output

    def __repr__(self) -> str:
        return "LegionResult()"


def _result(completed: list[TaskResult]) -> LegionResult:
    return LegionResult(
        output=completed[-1].output if completed else "",
        task_results=list(completed),
        usage=Usage(
            prompt_tokens=sum(item.agent_result.usage.prompt_tokens for item in completed),
            completion_tokens=sum(item.agent_result.usage.completion_tokens for item in completed),
            total_tokens=sum(item.agent_result.usage.total_tokens for item in completed),
        ),
    )


def _input(original: str, task: Task, completed: list[TaskResult]) -> str:
    blocks = [
        "Original request:\n" + original,
        "Task:\n" + task.description.strip(),
        "Expected output:\n" + task.expected_output.strip(),
    ]
    if completed:
        blocks.append(
            "Previous task outputs:\n\n"
            + "\n\n".join("## " + item.task_name + "\n" + item.output for item in completed)
        )
    return "\n\n".join(blocks)


def _validate_input(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise OrchestrationInputError("input must be a nonblank string.")


def _log_task(name: str, index: int, duration: float, status: str, result: LegionResult) -> None:
    _LOGGER.debug(
        "Orchestration task finished",
        extra={
            "task_name": name,
            "task_index": index,
            "duration": duration,
            "status": status,
            "completed_tasks": len(result.task_results),
            "usage": result.usage.model_dump(),
        },
    )


def _log_run(duration: float, status: str, result: LegionResult) -> None:
    _LOGGER.debug(
        "Orchestration run finished",
        extra={
            "duration": duration,
            "status": status,
            "completed_tasks": len(result.task_results),
            "usage": result.usage.model_dump(),
        },
    )


@dataclass(frozen=True, init=False, repr=False)
class Legion:
    tasks: tuple[Task, ...]
    agents: tuple[Agent, ...]
    _names: tuple[str, ...] = field(repr=False)

    def __init__(self, *, tasks: Sequence[Task]) -> None:
        if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence) or not tasks:
            raise OrchestrationConfigurationError(
                "tasks must be a nonempty sequence of Task objects."
            )
        selected = tuple(tasks)
        if any(not isinstance(task, Task) for task in selected):
            raise OrchestrationConfigurationError("tasks must contain only Task objects.")
        if len({id(task) for task in selected}) != len(selected):
            raise OrchestrationConfigurationError("tasks must have unique identities.")
        names = tuple(task.name or f"task_{i}" for i, task in enumerate(selected, 1))
        if len(set(names)) != len(names):
            raise OrchestrationConfigurationError("task names must be unique.")
        agents = tuple(dict((id(task.agent), task.agent) for task in selected).values())
        object.__setattr__(self, "tasks", selected)
        object.__setattr__(self, "agents", agents)
        object.__setattr__(self, "_names", names)

    def __repr__(self) -> str:
        return "Legion()"

    def run(self, input: str) -> LegionResult:
        _validate_input(input)
        started = time.monotonic()
        completed: list[TaskResult] = []
        try:
            for index, (task, name) in enumerate(zip(self.tasks, self._names), 1):
                task_input = _input(input, task, completed)
                task_started = time.monotonic()
                try:
                    agent_result = task.agent.run(task_input)
                except Exception as exc:
                    partial = _result(completed)
                    _log_task(name, index, time.monotonic() - task_started, "failed", partial)
                    raise TaskExecutionError(name, partial) from exc
                completed.append(
                    TaskResult(task, name, task_input, agent_result, agent_result.output)
                )
                _log_task(
                    name, index, time.monotonic() - task_started, "completed", _result(completed)
                )
            return _result(completed)
        finally:
            _log_run(
                time.monotonic() - started,
                "completed" if len(completed) == len(self.tasks) else "failed",
                _result(completed),
            )

    async def arun(self, input: str) -> LegionResult:
        _validate_input(input)
        started = time.monotonic()
        completed: list[TaskResult] = []
        try:
            for index, (task, name) in enumerate(zip(self.tasks, self._names), 1):
                task_input = _input(input, task, completed)
                task_started = time.monotonic()
                try:
                    agent_result = await task.agent.arun(task_input)
                except Exception as exc:
                    partial = _result(completed)
                    _log_task(name, index, time.monotonic() - task_started, "failed", partial)
                    raise TaskExecutionError(name, partial) from exc
                completed.append(
                    TaskResult(task, name, task_input, agent_result, agent_result.output)
                )
                _log_task(
                    name, index, time.monotonic() - task_started, "completed", _result(completed)
                )
            return _result(completed)
        finally:
            _log_run(
                time.monotonic() - started,
                "completed" if len(completed) == len(self.tasks) else "failed",
                _result(completed),
            )
