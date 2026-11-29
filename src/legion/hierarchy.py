"""Bounded manager assignment and review over caller-defined tasks and workers."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from .agent import Agent, AgentResult
from .exceptions import (
    HierarchyConfigurationError,
    HierarchyLimitError,
    HierarchyTaskError,
    OrchestrationInputError,
)
from .llm import Usage

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_LOGGER = logging.getLogger("legion")
_INSTRUCTION = (
    "You are coordinating a fixed set of tasks. Reply with exactly one JSON object and no code "
    "fence or commentary. At assignment, choose one remaining task and one approved worker, "
    "and give a concrete instruction. After each worker answer, either accept it against the "
    "task's expected output or request a revision with specific feedback. All tasks must be "
    "accepted. Do not invent tasks or workers."
)
_ASSIGN = (
    "Choose an unaccepted task and an approved worker. Return "
    '{"action":"assign","task":"<name>","worker":"<name>",'
    '"instruction":"<nonblank text>"}.'
)
_REVIEW = (
    "Review the latest worker answer against its task's expected output. Return "
    '{"action":"accept"} or {"action":"revise","feedback":"<nonblank text>"}.'
)


def _name(value: str | None) -> bool:
    return value is None or isinstance(value, str) and _NAME.fullmatch(value) is not None


@dataclass(frozen=True, init=False, repr=False)
class HierarchicalTask:
    description: str
    expected_output: str
    name: str | None

    def __init__(self, *, description: str, expected_output: str, name: str | None = None) -> None:
        if not isinstance(description, str) or not description.strip():
            raise HierarchyConfigurationError("description must be nonblank text.")
        if not isinstance(expected_output, str) or not expected_output.strip():
            raise HierarchyConfigurationError("expected_output must be nonblank text.")
        if not _name(name):
            raise HierarchyConfigurationError("name must be a valid identifier.")
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "expected_output", expected_output)
        object.__setattr__(self, "name", name)

    def __repr__(self) -> str:
        return "HierarchicalTask()"


@dataclass(repr=False)
class DelegationAttempt:
    task: HierarchicalTask
    task_name: str
    worker_name: str
    instruction: str
    input: str
    agent_result: AgentResult | None = None
    output: str | None = None
    review: Literal["accepted", "rejected"] | None = None
    feedback: str | None = None

    def __repr__(self) -> str:
        return "DelegationAttempt()"


@dataclass(repr=False)
class HierarchicalTaskResult:
    task: HierarchicalTask
    task_name: str
    worker_name: str
    output: str
    agent_result: AgentResult
    attempts: list[DelegationAttempt]

    def __repr__(self) -> str:
        return "HierarchicalTaskResult()"


@dataclass(repr=False)
class HierarchicalResult:
    output: str
    task_results: list[HierarchicalTaskResult]
    attempts: list[DelegationAttempt]
    manager_calls: list[AgentResult]
    manager_usage: Usage
    worker_usage: Usage
    usage: Usage

    def __getitem__(self, task_name: str) -> HierarchicalTaskResult:
        for item in self.task_results:
            if item.task_name == task_name:
                return item
        raise KeyError(task_name)

    def __str__(self) -> str:
        return self.output

    def __repr__(self) -> str:
        return "HierarchicalResult()"


def _usage(results: Sequence[AgentResult]) -> Usage:
    return Usage(
        prompt_tokens=sum(item.usage.prompt_tokens for item in results),
        completion_tokens=sum(item.usage.completion_tokens for item in results),
        total_tokens=sum(item.usage.total_tokens for item in results),
    )


def _log(
    phase: str,
    task: str | None,
    worker: str | None,
    attempt: int,
    duration: float,
    status: str,
    completed: int,
    usage: Usage,
) -> None:
    _LOGGER.debug(
        "Hierarchy operation finished",
        extra={
            "phase": phase,
            "task_name": task,
            "worker_name": worker,
            "attempt": attempt,
            "duration": duration,
            "status": status,
            "completed_tasks": completed,
            "usage": usage.model_dump(),
        },
    )


@dataclass
class _Run:
    original: str
    tasks: tuple[HierarchicalTask, ...]
    names: tuple[str, ...]
    workers: Mapping[str, Agent]
    accepted: list[HierarchicalTaskResult] = field(default_factory=list)
    attempts: list[DelegationAttempt] = field(default_factory=list)
    manager_calls: list[AgentResult] = field(default_factory=list)

    def result(self) -> HierarchicalResult:
        manager_usage = _usage(self.manager_calls)
        worker_usage = _usage(
            [item.agent_result for item in self.attempts if item.agent_result is not None]
        )
        return HierarchicalResult(
            output=self.accepted[-1].output if self.accepted else "",
            task_results=list(self.accepted),
            attempts=list(self.attempts),
            manager_calls=list(self.manager_calls),
            manager_usage=manager_usage,
            worker_usage=worker_usage,
            usage=Usage(
                prompt_tokens=manager_usage.prompt_tokens + worker_usage.prompt_tokens,
                completion_tokens=manager_usage.completion_tokens + worker_usage.completion_tokens,
                total_tokens=manager_usage.total_tokens + worker_usage.total_tokens,
            ),
        )

    def remaining(self) -> list[str]:
        done = {item.task_name for item in self.accepted}
        return [name for name in self.names if name not in done]

    def prompt(self, phase: Literal["assignment", "review"], invalid: str | None) -> str:
        state = {
            "accepted": [
                {"task": item.task_name, "worker": item.worker_name, "output": item.output}
                for item in self.accepted
            ],
            "attempts": [
                {
                    "task": item.task_name,
                    "worker": item.worker_name,
                    "instruction": item.instruction,
                    "output": item.output,
                    "review": item.review,
                    "feedback": item.feedback,
                }
                for item in self.attempts
            ],
            "remaining": self.remaining(),
        }
        blocks = [
            _INSTRUCTION,
            "Original request:\n" + self.original,
            "Workers:\n"
            + "\n".join(
                f"- {name}: {agent.role} — {agent.goal}" for name, agent in self.workers.items()
            ),
            "Tasks:\n"
            + "\n".join(
                f"- {name}: {task.description.strip()} | Expected output: "
                f"{task.expected_output.strip()}"
                for name, task in zip(self.names, self.tasks)
            ),
            "State:\n"
            + json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            "Decision required:\n" + (_ASSIGN if phase == "assignment" else _REVIEW),
        ]
        if invalid is not None:
            blocks.append(f"Invalid previous decision: {invalid}. Return only a valid JSON object.")
        return "\n\n".join(blocks)

    def worker_input(
        self,
        task: HierarchicalTask,
        instruction: str,
        previous: str | None = None,
        feedback: str | None = None,
    ) -> str:
        blocks = [
            "Original request:\n" + self.original,
            "Task:\n" + task.description.strip(),
            "Expected output:\n" + task.expected_output.strip(),
        ]
        if self.accepted:
            blocks.append(
                "Previous task outputs:\n\n"
                + "\n\n".join("## " + item.task_name + "\n" + item.output for item in self.accepted)
            )
        blocks.append("Manager instruction:\n" + instruction)
        if previous is not None and feedback is not None:
            blocks.extend(("Previous attempt:\n" + previous, "Review feedback:\n" + feedback))
        return "\n\n".join(blocks)


def _parse(
    text: str,
    phase: Literal["assignment", "review"],
    remaining: list[str],
    workers: Mapping[str, Agent],
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return None, "invalid_json"
    if not isinstance(value, dict) or not isinstance(value.get("action"), str):
        return None, "invalid_shape"
    action = value["action"]
    if phase == "assignment":
        if action != "assign":
            return None, "invalid_action"
        if (
            set(value) != {"action", "task", "worker", "instruction"}
            or not isinstance(value.get("instruction"), str)
            or not value["instruction"].strip()
        ):
            return None, "invalid_shape"
        if not isinstance(value.get("task"), str) or value["task"] not in remaining:
            return None, "invalid_task"
        if not isinstance(value.get("worker"), str) or value["worker"] not in workers:
            return None, "invalid_worker"
    elif action == "accept":
        if set(value) != {"action"}:
            return None, "invalid_shape"
    elif action == "revise":
        if (
            set(value) != {"action", "feedback"}
            or not isinstance(value.get("feedback"), str)
            or not value["feedback"].strip()
        ):
            return None, "invalid_shape"
    else:
        return None, "invalid_action"
    return value, None


def _decision_metadata(
    state: _Run, phase: Literal["assignment", "review"], choice: dict[str, Any] | None
) -> tuple[str | None, str | None, int]:
    if phase == "assignment":
        return (
            choice["task"] if choice is not None else None,
            choice["worker"] if choice is not None else None,
            0,
        )
    latest = state.attempts[-1]
    attempt_number = sum(item.task_name == latest.task_name for item in state.attempts)
    return latest.task_name, latest.worker_name, attempt_number


def _decision_status(phase: Literal["assignment", "review"], choice: dict[str, Any] | None) -> str:
    if choice is None:
        return "invalid"
    if phase == "assignment":
        return "assigned"
    return "accepted" if choice["action"] == "accept" else "revision_requested"


@dataclass(frozen=True, init=False, repr=False)
class HierarchicalLegion:
    tasks: tuple[HierarchicalTask, ...]
    manager: Agent
    workers: Mapping[str, Agent]
    max_manager_decisions: int
    max_revisions_per_task: int
    _names: tuple[str, ...] = field(repr=False)

    def __init__(
        self,
        *,
        tasks: Sequence[HierarchicalTask],
        manager: Agent,
        workers: Mapping[str, Agent],
        max_manager_decisions: int = 32,
        max_revisions_per_task: int = 2,
    ) -> None:
        if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence) or not tasks:
            raise HierarchyConfigurationError("tasks must be nonempty hierarchical tasks.")
        selected = tuple(tasks)
        if any(not isinstance(item, HierarchicalTask) for item in selected):
            raise HierarchyConfigurationError("tasks must be hierarchical tasks.")
        if len({id(item) for item in selected}) != len(selected):
            raise HierarchyConfigurationError("task identities must be unique.")
        names = tuple(item.name or f"task_{index}" for index, item in enumerate(selected, 1))
        if len(set(names)) != len(names):
            raise HierarchyConfigurationError("task names must be unique.")
        if not isinstance(manager, Agent) or manager.tools:
            raise HierarchyConfigurationError("manager must be an Agent without tools.")
        if not isinstance(workers, Mapping) or not workers:
            raise HierarchyConfigurationError("workers must be a nonempty mapping.")
        snapshot = dict(workers)
        if any(not isinstance(key, str) or not _NAME.fullmatch(key) for key in snapshot):
            raise HierarchyConfigurationError("worker names must be valid identifiers.")
        if any(not isinstance(worker, Agent) for worker in snapshot.values()):
            raise HierarchyConfigurationError("workers must be Agents.")
        if len({id(worker) for worker in snapshot.values()}) != len(snapshot):
            raise HierarchyConfigurationError("worker identities must be unique.")
        if any(worker is manager for worker in snapshot.values()):
            raise HierarchyConfigurationError("manager cannot be a worker.")
        if type(max_manager_decisions) is not int or max_manager_decisions < 1:
            raise HierarchyConfigurationError("max_manager_decisions must be positive.")
        if type(max_revisions_per_task) is not int or max_revisions_per_task < 0:
            raise HierarchyConfigurationError("max_revisions_per_task must be nonnegative.")
        object.__setattr__(self, "tasks", selected)
        object.__setattr__(self, "manager", manager)
        object.__setattr__(self, "workers", MappingProxyType(snapshot))
        object.__setattr__(self, "max_manager_decisions", max_manager_decisions)
        object.__setattr__(self, "max_revisions_per_task", max_revisions_per_task)
        object.__setattr__(self, "_names", names)

    def __repr__(self) -> str:
        return "HierarchicalLegion()"

    def _start(self, input: str) -> _Run:
        if not isinstance(input, str) or not input.strip():
            raise OrchestrationInputError("input must be a nonblank string.")
        return _Run(input, self.tasks, self._names, self.workers)

    def _decision(
        self, state: _Run, phase: Literal["assignment", "review"], task_name: str | None
    ) -> dict[str, Any]:
        invalid = None
        while True:
            if len(state.manager_calls) >= self.max_manager_decisions:
                raise HierarchyLimitError("manager_decisions", state.result())
            started = time.monotonic()
            try:
                result = self.manager.run(state.prompt(phase, invalid))
            except Exception as exc:
                log_task, log_worker, log_attempt = _decision_metadata(state, phase, None)
                _log(
                    phase,
                    log_task or task_name,
                    log_worker,
                    log_attempt,
                    time.monotonic() - started,
                    "failed",
                    len(state.accepted),
                    state.result().usage,
                )
                raise HierarchyTaskError(task_name, state.result()) from exc
            state.manager_calls.append(result)
            choice, invalid = _parse(result.output, phase, state.remaining(), self.workers)
            log_task, log_worker, log_attempt = _decision_metadata(state, phase, choice)
            _log(
                phase,
                log_task or task_name,
                log_worker,
                log_attempt,
                time.monotonic() - started,
                _decision_status(phase, choice),
                len(state.accepted),
                result.usage,
            )
            if choice is not None:
                return choice

    async def _adecision(
        self, state: _Run, phase: Literal["assignment", "review"], task_name: str | None
    ) -> dict[str, Any]:
        invalid = None
        while True:
            if len(state.manager_calls) >= self.max_manager_decisions:
                raise HierarchyLimitError("manager_decisions", state.result())
            started = time.monotonic()
            try:
                result = await self.manager.arun(state.prompt(phase, invalid))
            except Exception as exc:
                log_task, log_worker, log_attempt = _decision_metadata(state, phase, None)
                _log(
                    phase,
                    log_task or task_name,
                    log_worker,
                    log_attempt,
                    time.monotonic() - started,
                    "failed",
                    len(state.accepted),
                    state.result().usage,
                )
                raise HierarchyTaskError(task_name, state.result()) from exc
            state.manager_calls.append(result)
            choice, invalid = _parse(result.output, phase, state.remaining(), self.workers)
            log_task, log_worker, log_attempt = _decision_metadata(state, phase, choice)
            _log(
                phase,
                log_task or task_name,
                log_worker,
                log_attempt,
                time.monotonic() - started,
                _decision_status(phase, choice),
                len(state.accepted),
                result.usage,
            )
            if choice is not None:
                return choice

    def _finish_review(
        self,
        state: _Run,
        attempt: DelegationAttempt,
        decision: dict[str, Any],
        revisions: int,
        task_attempts: list[DelegationAttempt],
    ) -> bool:
        if decision["action"] == "revise":
            attempt.review = "rejected"
            attempt.feedback = decision["feedback"]
            if revisions >= self.max_revisions_per_task:
                raise HierarchyLimitError("task_revisions", state.result())
            return False
        attempt.review = "accepted"
        assert attempt.agent_result is not None and attempt.output is not None
        state.accepted.append(
            HierarchicalTaskResult(
                attempt.task,
                attempt.task_name,
                attempt.worker_name,
                attempt.output,
                attempt.agent_result,
                list(task_attempts),
            )
        )
        return True

    def run(self, input: str) -> HierarchicalResult:
        state = self._start(input)
        while state.remaining():
            assignment = self._decision(state, "assignment", None)
            name: str = assignment["task"]
            worker_name: str = assignment["worker"]
            instruction: str = assignment["instruction"]
            task = self.tasks[self._names.index(name)]
            task_attempts: list[DelegationAttempt] = []
            previous: str | None = None
            feedback: str | None = None
            while True:
                worker_input = state.worker_input(task, instruction, previous, feedback)
                attempt = DelegationAttempt(task, name, worker_name, instruction, worker_input)
                state.attempts.append(attempt)
                task_attempts.append(attempt)
                started = time.monotonic()
                try:
                    result = self.workers[worker_name].run(worker_input)
                except Exception as exc:
                    _log(
                        "worker",
                        name,
                        worker_name,
                        len(task_attempts),
                        time.monotonic() - started,
                        "failed",
                        len(state.accepted),
                        state.result().usage,
                    )
                    raise HierarchyTaskError(name, state.result()) from exc
                attempt.agent_result = result
                attempt.output = result.output
                _log(
                    "worker",
                    name,
                    worker_name,
                    len(task_attempts),
                    time.monotonic() - started,
                    "completed",
                    len(state.accepted),
                    result.usage,
                )
                review = self._decision(state, "review", name)
                if self._finish_review(
                    state, attempt, review, len(task_attempts) - 1, task_attempts
                ):
                    break
                previous, feedback = attempt.output, attempt.feedback
        return state.result()

    async def arun(self, input: str) -> HierarchicalResult:
        state = self._start(input)
        while state.remaining():
            assignment = await self._adecision(state, "assignment", None)
            name: str = assignment["task"]
            worker_name: str = assignment["worker"]
            instruction: str = assignment["instruction"]
            task = self.tasks[self._names.index(name)]
            task_attempts: list[DelegationAttempt] = []
            previous: str | None = None
            feedback: str | None = None
            while True:
                worker_input = state.worker_input(task, instruction, previous, feedback)
                attempt = DelegationAttempt(task, name, worker_name, instruction, worker_input)
                state.attempts.append(attempt)
                task_attempts.append(attempt)
                started = time.monotonic()
                try:
                    result = await self.workers[worker_name].arun(worker_input)
                except Exception as exc:
                    _log(
                        "worker",
                        name,
                        worker_name,
                        len(task_attempts),
                        time.monotonic() - started,
                        "failed",
                        len(state.accepted),
                        state.result().usage,
                    )
                    raise HierarchyTaskError(name, state.result()) from exc
                attempt.agent_result = result
                attempt.output = result.output
                _log(
                    "worker",
                    name,
                    worker_name,
                    len(task_attempts),
                    time.monotonic() - started,
                    "completed",
                    len(state.accepted),
                    result.usage,
                )
                review = await self._adecision(state, "review", name)
                if self._finish_review(
                    state, attempt, review, len(task_attempts) - 1, task_attempts
                ):
                    break
                previous, feedback = attempt.output, attempt.feedback
        return state.result()
