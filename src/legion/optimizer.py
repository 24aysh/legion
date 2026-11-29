"""Bounded writer–critic refinement over existing stateless agents."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Literal

from .agent import Agent, AgentResult
from .exceptions import (
    OptimizationConfigurationError,
    OptimizationExecutionError,
    OptimizationLimitError,
    OptimizationProtocolError,
)
from .llm import Usage
from .orchestration import Task, TaskResult, _input, _validate_input

_LOGGER = logging.getLogger("legion")
_REVIEW_INSTRUCTION = (
    "Review the draft against the original request, task, and expected output. "
    'Reply with only one JSON object with exactly these fields: "accepted" (a boolean) '
    'and "feedback" (a string). If revision is needed, set "accepted" to false and '
    "give specific, actionable feedback. If the draft meets the expected output, "
    'set "accepted" to true; feedback may be empty.'
)
_REVISION_INSTRUCTION = (
    "Revise the previous draft to address the feedback. Return the complete revised answer only."
)


def _zero_usage() -> Usage:
    return Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)


def _sum_usage(first: Usage, second: Usage) -> Usage:
    return Usage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        total_tokens=first.total_tokens + second.total_tokens,
    )


def _revision_input(base: str, draft: str, feedback: str) -> str:
    return "\n\n".join(
        (
            base,
            "Previous draft:\n" + draft,
            "Critic feedback:\n" + feedback,
            _REVISION_INSTRUCTION,
        )
    )


def _critic_input(original: str, task: Task, draft: str) -> str:
    return "\n\n".join(
        (
            _REVIEW_INSTRUCTION,
            "Original request:\n" + original,
            "Task:\n" + task.description.strip(),
            "Expected output:\n" + task.expected_output.strip(),
            "Draft:\n" + draft,
        )
    )


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key.")
        result[key] = value
    return result


def _verdict(text: str) -> tuple[bool, str]:
    try:
        value = json.loads(text, object_pairs_hook=_unique_pairs)
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid critic verdict.") from exc
    if not isinstance(value, dict) or set(value) != {"accepted", "feedback"}:
        raise ValueError("Invalid critic verdict.")
    accepted = value["accepted"]
    feedback = value["feedback"]
    if type(accepted) is not bool or not isinstance(feedback, str):
        raise ValueError("Invalid critic verdict.")
    if not accepted and not feedback.strip():
        raise ValueError("Invalid critic verdict.")
    return accepted, feedback


@dataclass(repr=False)
class OptimizationRound:
    number: int
    writer: TaskResult
    critic_input: str
    critic_result: AgentResult
    accepted: bool
    feedback: str

    def __repr__(self) -> str:
        return "OptimizationRound()"


@dataclass(repr=False)
class OptimizationResult:
    output: str
    rounds: list[OptimizationRound]
    writer_usage: Usage
    critic_usage: Usage
    usage: Usage

    def __str__(self) -> str:
        return self.output

    def __repr__(self) -> str:
        return "OptimizationResult()"


@dataclass(repr=False)
class OptimizationPartialResult:
    output: str
    rounds: list[OptimizationRound]
    current_writer: TaskResult | None
    current_critic_input: str | None
    current_critic_result: AgentResult | None
    writer_usage: Usage
    critic_usage: Usage
    usage: Usage

    def __repr__(self) -> str:
        return "OptimizationPartialResult()"


def _partial(
    rounds: list[OptimizationRound],
    current_writer: TaskResult | None,
    current_critic_input: str | None,
    current_critic_result: AgentResult | None,
    writer_usage: Usage,
    critic_usage: Usage,
) -> OptimizationPartialResult:
    output = (
        current_writer.output
        if current_writer is not None
        else (rounds[-1].writer.output if rounds else "")
    )
    return OptimizationPartialResult(
        output,
        list(rounds),
        current_writer,
        current_critic_input,
        current_critic_result,
        writer_usage,
        critic_usage,
        _sum_usage(writer_usage, critic_usage),
    )


def _success(
    rounds: list[OptimizationRound], writer_usage: Usage, critic_usage: Usage
) -> OptimizationResult:
    return OptimizationResult(
        rounds[-1].writer.output,
        list(rounds),
        writer_usage,
        critic_usage,
        _sum_usage(writer_usage, critic_usage),
    )


@dataclass(frozen=True, init=False, repr=False)
class EvaluatorOptimizer:
    task: Task
    critic: Agent
    max_rounds: int

    def __init__(self, *, task: Task, critic: Agent, max_rounds: int = 3) -> None:
        if not isinstance(task, Task):
            raise OptimizationConfigurationError("task must be a Task.")
        if not isinstance(critic, Agent):
            raise OptimizationConfigurationError("critic must be an Agent.")
        if critic is task.agent:
            raise OptimizationConfigurationError("critic must differ from the writer agent.")
        if type(max_rounds) is not int or max_rounds < 1:
            raise OptimizationConfigurationError("max_rounds must be a positive integer.")
        object.__setattr__(self, "task", task)
        object.__setattr__(self, "critic", critic)
        object.__setattr__(self, "max_rounds", max_rounds)

    def __repr__(self) -> str:
        return "EvaluatorOptimizer()"

    def _log_round(self, item: OptimizationRound, duration: float) -> None:
        _LOGGER.debug(
            "Optimization round completed",
            extra={
                "task_name": item.writer.task_name,
                "round_number": item.number,
                "accepted": item.accepted,
                "duration": duration,
                "writer_usage": item.writer.agent_result.usage.model_dump(),
                "critic_usage": item.critic_result.usage.model_dump(),
            },
        )

    def _log_failure(
        self,
        phase: Literal["writer", "critic"],
        round_number: int,
        reason: Literal["execution", "protocol", "limit"],
    ) -> None:
        _LOGGER.debug(
            "Optimization failed",
            extra={
                "task_name": self.task.name or "task_1",
                "round_number": round_number,
                "phase": phase,
                "reason": reason,
            },
        )

    def _log_run(
        self,
        started: float,
        rounds: list[OptimizationRound],
        accepted: bool,
        writer_usage: Usage,
        critic_usage: Usage,
    ) -> None:
        _LOGGER.debug(
            "Optimization run finished",
            extra={
                "task_name": self.task.name or "task_1",
                "rounds_completed": len(rounds),
                "accepted": accepted,
                "duration": time.monotonic() - started,
                "usage": _sum_usage(writer_usage, critic_usage).model_dump(),
            },
        )

    def run(self, input: str) -> OptimizationResult:
        _validate_input(input)
        base = _input(input, self.task, [])
        name = self.task.name or "task_1"
        rounds: list[OptimizationRound] = []
        writer_usage = _zero_usage()
        critic_usage = _zero_usage()
        accepted = False
        started = time.monotonic()
        try:
            for number in range(1, self.max_rounds + 1):
                round_started = time.monotonic()
                writer_input = (
                    base
                    if not rounds
                    else _revision_input(base, rounds[-1].writer.output, rounds[-1].feedback)
                )
                try:
                    writer_result = self.task.agent.run(writer_input)
                except Exception as exc:
                    self._log_failure("writer", number, "execution")
                    raise OptimizationExecutionError(
                        "writer",
                        number,
                        _partial(rounds, None, None, None, writer_usage, critic_usage),
                    ) from exc
                writer = TaskResult(
                    self.task, name, writer_input, writer_result, writer_result.output
                )
                writer_usage = _sum_usage(writer_usage, writer_result.usage)
                critic_input = _critic_input(input, self.task, writer.output)
                try:
                    critic_result = self.critic.run(critic_input)
                except Exception as exc:
                    self._log_failure("critic", number, "execution")
                    raise OptimizationExecutionError(
                        "critic",
                        number,
                        _partial(rounds, writer, critic_input, None, writer_usage, critic_usage),
                    ) from exc
                critic_usage = _sum_usage(critic_usage, critic_result.usage)
                try:
                    verdict, feedback = _verdict(critic_result.output)
                except ValueError:
                    self._log_failure("critic", number, "protocol")
                    raise OptimizationProtocolError(
                        number,
                        _partial(
                            rounds, writer, critic_input, critic_result, writer_usage, critic_usage
                        ),
                    ) from None
                item = OptimizationRound(
                    number, writer, critic_input, critic_result, verdict, feedback
                )
                rounds.append(item)
                self._log_round(item, time.monotonic() - round_started)
                if verdict:
                    accepted = True
                    return _success(rounds, writer_usage, critic_usage)
            self._log_failure("critic", self.max_rounds, "limit")
            raise OptimizationLimitError(
                self.max_rounds, _partial(rounds, None, None, None, writer_usage, critic_usage)
            )
        finally:
            self._log_run(started, rounds, accepted, writer_usage, critic_usage)

    async def arun(self, input: str) -> OptimizationResult:
        _validate_input(input)
        base = _input(input, self.task, [])
        name = self.task.name or "task_1"
        rounds: list[OptimizationRound] = []
        writer_usage = _zero_usage()
        critic_usage = _zero_usage()
        accepted = False
        started = time.monotonic()
        try:
            for number in range(1, self.max_rounds + 1):
                round_started = time.monotonic()
                writer_input = (
                    base
                    if not rounds
                    else _revision_input(base, rounds[-1].writer.output, rounds[-1].feedback)
                )
                try:
                    writer_result = await self.task.agent.arun(writer_input)
                except Exception as exc:
                    self._log_failure("writer", number, "execution")
                    raise OptimizationExecutionError(
                        "writer",
                        number,
                        _partial(rounds, None, None, None, writer_usage, critic_usage),
                    ) from exc
                writer = TaskResult(
                    self.task, name, writer_input, writer_result, writer_result.output
                )
                writer_usage = _sum_usage(writer_usage, writer_result.usage)
                critic_input = _critic_input(input, self.task, writer.output)
                try:
                    critic_result = await self.critic.arun(critic_input)
                except Exception as exc:
                    self._log_failure("critic", number, "execution")
                    raise OptimizationExecutionError(
                        "critic",
                        number,
                        _partial(rounds, writer, critic_input, None, writer_usage, critic_usage),
                    ) from exc
                critic_usage = _sum_usage(critic_usage, critic_result.usage)
                try:
                    verdict, feedback = _verdict(critic_result.output)
                except ValueError:
                    self._log_failure("critic", number, "protocol")
                    raise OptimizationProtocolError(
                        number,
                        _partial(
                            rounds, writer, critic_input, critic_result, writer_usage, critic_usage
                        ),
                    ) from None
                item = OptimizationRound(
                    number, writer, critic_input, critic_result, verdict, feedback
                )
                rounds.append(item)
                self._log_round(item, time.monotonic() - round_started)
                if verdict:
                    accepted = True
                    return _success(rounds, writer_usage, critic_usage)
            self._log_failure("critic", self.max_rounds, "limit")
            raise OptimizationLimitError(
                self.max_rounds, _partial(rounds, None, None, None, writer_usage, critic_usage)
            )
        finally:
            self._log_run(started, rounds, accepted, writer_usage, critic_usage)
