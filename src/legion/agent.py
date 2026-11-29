"""Bounded, one-run agent execution with explicit function tools."""

import json
import time
from collections.abc import Sequence
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .exceptions import (
    AgentConfigurationError,
    AgentError,
    InvalidMessageError,
    MaxIterationsError,
    MaxToolCallsError,
    ToolCallError,
    ToolExecutionError,
)
from .llm import LLM, LLMResponse, Message, ToolCall, Usage
from .tools import Tool


class ToolExecution(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    tool_call_id: str = Field(repr=False)
    name: str = Field(repr=False)
    arguments: str = Field(repr=False)
    output: str = Field(repr=False)
    duration: float = Field(ge=0)


class Step(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    response: LLMResponse = Field(repr=False)
    tool_executions: list[ToolExecution] = Field(repr=False)


class AgentResult(BaseModel):
    """Final or exception-attached partial data for one agent run."""

    model_config = ConfigDict(strict=True, extra="forbid")
    output: str = Field(repr=False)
    response: LLMResponse = Field(repr=False)
    messages: list[Message] = Field(repr=False)
    usage: Usage
    iterations: int = Field(ge=1)
    steps: list[Step] = Field(repr=False)

    def __str__(self) -> str:
        return self.output


def _positive_limit(value: int, name: str) -> int:
    if type(value) is not int or value < 1:
        raise AgentConfigurationError(f"{name} must be a positive integer.")
    return value


def _sum_usage(left: Usage, right: Usage) -> Usage:
    return Usage(
        prompt_tokens=left.prompt_tokens + right.prompt_tokens,
        completion_tokens=left.completion_tokens + right.completion_tokens,
        total_tokens=left.total_tokens + right.total_tokens,
    )


def _serialize(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is not None and not isinstance(value, (bool, int, float, list, dict, Enum, BaseModel)):
        raise TypeError("Unsupported tool return type.")
    adapter: TypeAdapter[Any] = TypeAdapter(Any)
    normalized = adapter.dump_python(value, mode="json")
    return json.dumps(
        normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


class Agent:
    """Reusable agent configuration; mutable execution state is per call."""

    __slots__ = (
        "_llm",
        "_role",
        "_goal",
        "_persona",
        "_system_prompt",
        "_tools",
        "_max_iterations",
        "_max_tool_calls",
    )

    def __init__(
        self,
        *,
        llm: LLM,
        role: str,
        goal: str,
        persona: str | None = None,
        tools: Sequence[Tool] | None = None,
        max_iterations: int = 8,
        max_tool_calls: int = 32,
    ) -> None:
        if not isinstance(llm, LLM):
            raise AgentConfigurationError("llm must be an LLM instance.")
        for name, value in (("role", role), ("goal", goal)):
            if not isinstance(value, str) or not value.strip():
                raise AgentConfigurationError(f"{name} must be a nonblank string.")
        if persona is not None and (not isinstance(persona, str) or not persona.strip()):
            raise AgentConfigurationError("persona must be a nonblank string when provided.")
        if tools is None:
            selected: tuple[Tool, ...] = ()
        elif isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
            raise AgentConfigurationError("tools must be a sequence of Tool objects.")
        else:
            selected = tuple(tools)
        if any(not isinstance(item, Tool) for item in selected):
            raise AgentConfigurationError("tools must contain only Tool objects.")
        if len({item.name for item in selected}) != len(selected):
            raise AgentConfigurationError("tool names must be unique.")
        if len({item.is_async for item in selected}) > 1:
            raise AgentConfigurationError("sync and async tools cannot be mixed.")
        self._llm = llm
        self._role = role
        self._goal = goal
        self._persona = persona
        self._tools = selected
        self._max_iterations = _positive_limit(max_iterations, "max_iterations")
        self._max_tool_calls = _positive_limit(max_tool_calls, "max_tool_calls")
        parts = [f"You are {role}.", f"Your goal: {goal}"]
        if persona is not None:
            parts.append(f"Persona: {persona}")
        self._system_prompt = "\n\n".join(parts)

    def __repr__(self) -> str:
        return "Agent()"

    @property
    def llm(self) -> LLM:
        return self._llm

    @property
    def role(self) -> str:
        return self._role

    @property
    def goal(self) -> str:
        return self._goal

    @property
    def persona(self) -> str | None:
        return self._persona

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @property
    def tools(self) -> tuple[Tool, ...]:
        return self._tools

    @property
    def max_iterations(self) -> int:
        return self._max_iterations

    @property
    def max_tool_calls(self) -> int:
        return self._max_tool_calls

    def _start(
        self, input: str, async_mode: bool, max_iterations: int | None, max_tool_calls: int | None
    ) -> tuple[list[Message], int, int]:
        if not isinstance(input, str) or not input.strip():
            raise InvalidMessageError("Agent input must be a nonblank string.")
        requests = (
            self._max_iterations
            if max_iterations is None
            else _positive_limit(max_iterations, "max_iterations")
        )
        calls = (
            self._max_tool_calls
            if max_tool_calls is None
            else _positive_limit(max_tool_calls, "max_tool_calls")
        )
        if self._tools and self._tools[0].is_async != async_mode:
            raise AgentConfigurationError("Tool mode is incompatible with this run method.")
        return (
            [
                Message(role="system", content=self._system_prompt),
                Message(role="user", content=input),
            ],
            requests,
            calls,
        )

    def _preflight(self, response: LLMResponse) -> list[tuple[ToolCall, Tool, dict[str, Any]]]:
        available = {item.name: item for item in self._tools}
        seen: set[str] = set()
        prepared = []
        for call in response.tool_calls:
            if call.id in seen:
                raise ToolCallError(call.id, "invalid_arguments", response=response)
            seen.add(call.id)
            selected = available.get(call.name)
            if selected is None:
                raise ToolCallError(call.id, "unknown_tool", response=response)
            try:
                parsed = json.loads(call.arguments) if call.arguments.strip() else {}
                if not isinstance(parsed, dict):
                    raise ValueError("Arguments must be a JSON object.")
                arguments = selected._validate(parsed)
            except (ValueError, ValidationError, TypeError):
                raise ToolCallError(call.id, "invalid_arguments", response=response) from None
            prepared.append((call, selected, arguments))
        return prepared

    def _result(
        self, response: LLMResponse, snapshot: list[Message], usage: Usage, steps: list[Step]
    ) -> AgentResult:
        return AgentResult(
            output=response.content,
            response=response,
            messages=[message.model_copy(deep=True) for message in snapshot],
            usage=usage,
            iterations=len(steps),
            steps=steps,
        )

    def run(
        self, input: str, *, max_iterations: int | None = None, max_tool_calls: int | None = None
    ) -> AgentResult:
        messages, request_limit, tool_limit = self._start(
            input, False, max_iterations, max_tool_calls
        )
        usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        steps: list[Step] = []
        executed = 0
        while True:
            snapshot = [message.model_copy(deep=True) for message in messages]
            response = self._llm.complete(snapshot, tools=self._tools or None)
            usage = _sum_usage(usage, response.usage)
            step = Step(response=response, tool_executions=[])
            steps.append(step)
            if response.finish_reason == "stop" and not response.tool_calls:
                return self._result(response, snapshot, usage, steps)
            if response.finish_reason != "tool_calls" or not response.tool_calls or not self._tools:
                raise AgentError("Agent did not produce a complete response.", response=response)
            partial = self._result(response, snapshot, usage, steps)
            if len(steps) >= request_limit:
                raise MaxIterationsError(partial)
            if executed + len(response.tool_calls) > tool_limit:
                raise MaxToolCallsError(partial)
            prepared = self._preflight(response)
            messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                    response_items=response.output_items or None,
                )
            )
            for call, selected, arguments in prepared:
                started = time.monotonic()
                try:
                    output = _serialize(selected(**arguments))
                except Exception as error:
                    raise ToolExecutionError(call.id, response=response) from error
                step.tool_executions.append(
                    ToolExecution(
                        tool_call_id=call.id,
                        name=call.name,
                        arguments=call.arguments,
                        output=output,
                        duration=time.monotonic() - started,
                    )
                )
                messages.append(Message(role="tool", tool_call_id=call.id, content=output))
                executed += 1

    async def arun(
        self, input: str, *, max_iterations: int | None = None, max_tool_calls: int | None = None
    ) -> AgentResult:
        messages, request_limit, tool_limit = self._start(
            input, True, max_iterations, max_tool_calls
        )
        usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        steps: list[Step] = []
        executed = 0
        while True:
            snapshot = [message.model_copy(deep=True) for message in messages]
            response = await self._llm.acomplete(snapshot, tools=self._tools or None)
            usage = _sum_usage(usage, response.usage)
            step = Step(response=response, tool_executions=[])
            steps.append(step)
            if response.finish_reason == "stop" and not response.tool_calls:
                return self._result(response, snapshot, usage, steps)
            if response.finish_reason != "tool_calls" or not response.tool_calls or not self._tools:
                raise AgentError("Agent did not produce a complete response.", response=response)
            partial = self._result(response, snapshot, usage, steps)
            if len(steps) >= request_limit:
                raise MaxIterationsError(partial)
            if executed + len(response.tool_calls) > tool_limit:
                raise MaxToolCallsError(partial)
            prepared = self._preflight(response)
            messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                    response_items=response.output_items or None,
                )
            )
            for call, selected, arguments in prepared:
                started = time.monotonic()
                try:
                    output = _serialize(await selected(**arguments))
                except Exception as error:
                    raise ToolExecutionError(call.id, response=response) from error
                step.tool_executions.append(
                    ToolExecution(
                        tool_call_id=call.id,
                        name=call.name,
                        arguments=call.arguments,
                        output=output,
                        duration=time.monotonic() - started,
                    )
                )
                messages.append(Message(role="tool", tool_call_id=call.id, content=output))
                executed += 1
