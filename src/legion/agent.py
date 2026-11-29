"""Bounded, one-run agent execution with explicit function tools."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from math import floor
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .context import CompactionEvent, CompactionResult, ContextPolicy, Conversation
from .exceptions import (
    AgentConfigurationError,
    AgentError,
    ContextBudgetExceededError,
    DelegationError,
    DelegationLimitError,
    InvalidMessageError,
    MaxIterationsError,
    MaxToolCallsError,
    ToolCallError,
    ToolExecutionError,
)
from .llm import LLM, LLMResponse, Message, ToolCall, Usage
from .llm._openai import encode_messages
from .memory import EmbeddingUsage, MemoryHit, MemoryPolicy, MemoryUpdateResult
from .memory_runtime import arecall, aupdate_memory, recall, update_memory
from .tools import Tool, tool


@dataclass(repr=False)
class DelegationRecord:
    tool_call_id: str
    worker_role: str
    worker_goal: str
    instruction: str
    output: str | None
    result: AgentResult | None
    duration: float

    def __repr__(self) -> str:
        return "DelegationRecord()"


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

    model_config = ConfigDict(strict=True, extra="forbid", arbitrary_types_allowed=True)
    output: str = Field(repr=False)
    response: LLMResponse = Field(repr=False)
    messages: list[Message] = Field(repr=False)
    usage: Usage
    iterations: int = Field(ge=1)
    steps: list[Step] = Field(repr=False)
    conversation: Conversation | None = Field(default=None, repr=False)
    compactions: list[CompactionEvent] = Field(default_factory=list)
    input_token_counts: list[int] = Field(default_factory=list)
    request_items: list[dict[str, Any]] = Field(default_factory=list, repr=False)
    recalled: list[MemoryHit] = Field(default_factory=list, repr=False)
    memory_update: MemoryUpdateResult | None = Field(default=None, repr=False)
    memory_embedding_usage: EmbeddingUsage = Field(default_factory=EmbeddingUsage)
    delegations: list[DelegationRecord] = Field(default_factory=list, repr=False)
    worker_usage: Usage = Field(
        default_factory=lambda: Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    )

    @property
    def total_usage(self) -> Usage:
        return _sum_usage(self.usage, self.worker_usage)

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


def _delegation_usage(records: Sequence[DelegationRecord]) -> Usage:
    total = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    for record in records:
        if record.result is not None:
            total = _sum_usage(total, record.result.usage)
    return total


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
        "_context",
        "_memory",
        "_delegation",
        "_max_workers",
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
        context: ContextPolicy | None = None,
        memory: MemoryPolicy | None = None,
        delegation: bool = False,
        max_workers: int = 2,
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
        if type(delegation) is not bool:
            raise AgentConfigurationError("delegation must be a bool.")
        if delegation and any(item.name == "delegate" for item in selected):
            raise AgentConfigurationError("delegate is reserved when delegation is enabled.")
        if len({item.is_async for item in selected}) > 1:
            raise AgentConfigurationError("sync and async tools cannot be mixed.")
        self._llm = llm
        self._role = role
        self._goal = goal
        self._persona = persona
        self._tools = selected
        self._max_iterations = _positive_limit(max_iterations, "max_iterations")
        self._max_tool_calls = _positive_limit(max_tool_calls, "max_tool_calls")
        if context is not None and not isinstance(context, ContextPolicy):
            raise AgentConfigurationError("context must be a ContextPolicy.")
        self._context = context
        if memory is not None and not isinstance(memory, MemoryPolicy):
            raise AgentConfigurationError("memory must be a MemoryPolicy.")
        self._memory = memory
        self._delegation = delegation
        self._max_workers = _positive_limit(max_workers, "max_workers")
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

    @property
    def context(self) -> ContextPolicy | None:
        return self._context

    @property
    def memory(self) -> MemoryPolicy | None:
        return self._memory

    @property
    def delegation(self) -> bool:
        return self._delegation

    @property
    def max_workers(self) -> int:
        return self._max_workers

    def _effective_tools(self, async_mode: bool) -> tuple[Tool, ...]:
        if not self._delegation:
            return self._tools
        description = (
            "Create a non-delegating worker for a bounded subtask. Give it a role, goal, "
            "and self-contained instruction."
        )
        if async_mode:

            async def adelegate(role: str, goal: str, instruction: str) -> str:
                return ""

            delegate_tool = tool(name="delegate", description=description)(adelegate)
        else:

            def delegate(role: str, goal: str, instruction: str) -> str:
                return ""

            delegate_tool = tool(name="delegate", description=description)(delegate)
        return (*self._tools, delegate_tool)

    def _worker(self, arguments: dict[str, Any]) -> Agent:
        return Agent(
            llm=self._llm,
            role=arguments["role"],
            goal=arguments["goal"],
            max_iterations=1,
        )

    @staticmethod
    def _log_delegation(
        call_id: str, ordinal: int, duration: float, result: AgentResult | None
    ) -> None:
        logging.getLogger("legion").debug(
            "Delegation finished",
            extra={
                "tool_call_id": call_id,
                "worker_ordinal": ordinal,
                "duration": duration,
                "status": "completed" if result is not None else "failed",
                "usage": result.usage.model_dump() if result is not None else None,
            },
        )

    def _log_delegation_run(
        self, records: list[DelegationRecord], duration: float, usage: Usage
    ) -> None:
        if not self._delegation:
            return
        logging.getLogger("legion").debug(
            "Delegating agent run finished",
            extra={
                "model": self._llm._safe_model(),
                "delegation_count": len(records),
                "duration": duration,
                "usage": usage.model_dump(),
            },
        )

    def _prompt_digest(self) -> str:
        return hashlib.sha256(self._system_prompt.encode("utf-8")).hexdigest()

    def _history(self, conversation: Conversation | None) -> list[dict[str, Any]]:
        if conversation is None:
            return []
        if not isinstance(conversation, Conversation):
            raise AgentConfigurationError("conversation must be a Conversation.")
        if conversation.model is not None and (
            conversation.model != self._llm.model
            or conversation._prompt_digest != self._prompt_digest()
        ):
            raise AgentConfigurationError("Conversation belongs to another agent configuration.")
        return list(conversation.items)

    @staticmethod
    def _with_history(run_messages: list[Message], history: list[dict[str, Any]]) -> list[Message]:
        if not history:
            return run_messages
        carrier = Message(role="assistant", content="", response_items=deepcopy(history))
        return [run_messages[0], carrier, *run_messages[1:]]

    def _new_conversation(
        self,
        request_items: list[dict[str, Any]],
        response: LLMResponse,
        original_input: str | None = None,
    ) -> Conversation:
        stored = deepcopy(request_items[1:])
        if original_input is not None:
            for item in reversed(stored):
                if item.get("role") == "user":
                    item["content"] = original_input
                    break
        return Conversation._from_items(
            stored + deepcopy(response.output_items),
            self._llm.model,
            self._prompt_digest(),
        )

    def _compaction_event(self, before: int, after: int, old: int, new: int) -> CompactionEvent:
        event = CompactionEvent(before, after, old, new)
        logging.getLogger("legion").debug(
            "Conversation compacted",
            extra={
                "model": self._llm._safe_model(),
                "input_tokens_before": before,
                "input_tokens_after": after,
                "items_before": old,
                "items_after": new,
            },
        )
        return event

    def _preflight_context(
        self,
        run_messages: list[Message],
        history: list[dict[str, Any]],
        counts: list[int],
        events: list[CompactionEvent],
        effective_tools: tuple[Tool, ...],
    ) -> list[dict[str, Any]]:
        policy = self._context
        if policy is None:
            return history
        budget = policy.max_context_tokens - policy.output_reserve
        messages = self._with_history(run_messages, history)
        before = self._llm.count_input_tokens(messages, tools=effective_tools or None)
        counts.append(before)
        threshold = max(1, floor(budget * policy.compact_at_ratio))
        if before >= threshold and history:
            history_count = self._llm.count_input_tokens(
                [run_messages[0], self._with_history(run_messages, history)[1]],
                tools=effective_tools or None,
            )
            if history_count > policy.max_context_tokens:
                raise ContextBudgetExceededError(history_count, policy.max_context_tokens)
            compacted = self._llm._compact_items(history)
            Conversation._from_items(compacted, self._llm.model, self._prompt_digest())
            after = self._llm.count_input_tokens(
                self._with_history(run_messages, compacted), tools=effective_tools or None
            )
            counts.append(after)
            events.append(self._compaction_event(before, after, len(history), len(compacted)))
            history = compacted
            before = after
        if before > budget:
            raise ContextBudgetExceededError(before, budget)
        return history

    async def _apreflight_context(
        self,
        run_messages: list[Message],
        history: list[dict[str, Any]],
        counts: list[int],
        events: list[CompactionEvent],
        effective_tools: tuple[Tool, ...],
    ) -> list[dict[str, Any]]:
        policy = self._context
        if policy is None:
            return history
        budget = policy.max_context_tokens - policy.output_reserve
        before = await self._llm.acount_input_tokens(
            self._with_history(run_messages, history), tools=effective_tools or None
        )
        counts.append(before)
        threshold = max(1, floor(budget * policy.compact_at_ratio))
        if before >= threshold and history:
            history_count = await self._llm.acount_input_tokens(
                [run_messages[0], self._with_history(run_messages, history)[1]],
                tools=effective_tools or None,
            )
            if history_count > policy.max_context_tokens:
                raise ContextBudgetExceededError(history_count, policy.max_context_tokens)
            compacted = await self._llm._acompact_items(history)
            Conversation._from_items(compacted, self._llm.model, self._prompt_digest())
            after = await self._llm.acount_input_tokens(
                self._with_history(run_messages, compacted), tools=effective_tools or None
            )
            counts.append(after)
            events.append(self._compaction_event(before, after, len(history), len(compacted)))
            history = compacted
            before = after
        if before > budget:
            raise ContextBudgetExceededError(before, budget)
        return history

    def compact(self, conversation: Conversation) -> CompactionResult:
        history = self._history(conversation)
        if self._context is None or not history:
            raise AgentConfigurationError(
                "Compaction requires a bound, nonempty conversation and policy."
            )
        system = Message(role="system", content=self._system_prompt)
        effective_tools = self._effective_tools(False)
        before = self._llm.count_input_tokens(
            self._with_history([system], history), tools=effective_tools or None
        )
        if before > self._context.max_context_tokens:
            raise ContextBudgetExceededError(before, self._context.max_context_tokens)
        new_items = self._llm._compact_items(history)
        result = Conversation._from_items(new_items, self._llm.model, self._prompt_digest())
        after = self._llm.count_input_tokens(
            self._with_history([system], new_items), tools=effective_tools or None
        )
        return CompactionResult(
            result, self._compaction_event(before, after, len(history), len(new_items))
        )

    async def acompact(self, conversation: Conversation) -> CompactionResult:
        history = self._history(conversation)
        if self._context is None or not history:
            raise AgentConfigurationError(
                "Compaction requires a bound, nonempty conversation and policy."
            )
        system = Message(role="system", content=self._system_prompt)
        effective_tools = self._effective_tools(True)
        before = await self._llm.acount_input_tokens(
            self._with_history([system], history), tools=effective_tools or None
        )
        if before > self._context.max_context_tokens:
            raise ContextBudgetExceededError(before, self._context.max_context_tokens)
        new_items = await self._llm._acompact_items(history)
        result = Conversation._from_items(new_items, self._llm.model, self._prompt_digest())
        after = await self._llm.acount_input_tokens(
            self._with_history([system], new_items), tools=effective_tools or None
        )
        return CompactionResult(
            result, self._compaction_event(before, after, len(history), len(new_items))
        )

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

    def _preflight(
        self, response: LLMResponse, effective_tools: tuple[Tool, ...]
    ) -> list[tuple[ToolCall, Tool, dict[str, Any]]]:
        available = {item.name: item for item in effective_tools}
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
                if (
                    selected.name == "delegate"
                    and self._delegation
                    and any(not arguments[name].strip() for name in ("role", "goal", "instruction"))
                ):
                    raise ValueError("Delegation arguments must be nonblank.")
            except (ValueError, ValidationError, TypeError):
                raise ToolCallError(call.id, "invalid_arguments", response=response) from None
            prepared.append((call, selected, arguments))
        return prepared

    def _result(
        self,
        response: LLMResponse,
        snapshot: list[Message],
        usage: Usage,
        steps: list[Step],
        conversation: Conversation | None = None,
        compactions: list[CompactionEvent] | None = None,
        input_token_counts: list[int] | None = None,
        original_input: str | None = None,
        delegations: list[DelegationRecord] | None = None,
    ) -> AgentResult:
        request_items = encode_messages(snapshot)
        return AgentResult(
            output=response.content,
            response=response,
            messages=[message.model_copy(deep=True) for message in snapshot],
            usage=usage,
            iterations=len(steps),
            steps=steps,
            conversation=(
                self._new_conversation(request_items, response, original_input)
                if conversation is not None
                else None
            ),
            compactions=list(compactions or []),
            input_token_counts=list(input_token_counts or []),
            request_items=deepcopy(request_items),
            delegations=list(delegations or []),
            worker_usage=_delegation_usage(delegations or []),
        )

    def run(
        self,
        input: str,
        *,
        conversation: Conversation | None = None,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
    ) -> AgentResult:
        run_started = time.monotonic()
        history = self._history(conversation)
        run_messages, request_limit, tool_limit = self._start(
            input, False, max_iterations, max_tool_calls
        )
        effective_tools = self._effective_tools(False)
        delegations: list[DelegationRecord] = []
        recalled: list[MemoryHit] = []
        memory_usage = EmbeddingUsage()
        if self._memory is not None:
            recalled, augmented, memory_usage = recall(self._memory, input)
            run_messages[1] = Message(role="user", content=augmented)
        usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        steps: list[Step] = []
        counts: list[int] = []
        events: list[CompactionEvent] = []
        executed = 0
        while True:
            history = self._preflight_context(
                run_messages, history, counts, events, effective_tools
            )
            messages = self._with_history(run_messages, history)
            snapshot = [message.model_copy(deep=True) for message in messages]
            response = self._llm.complete(snapshot, tools=effective_tools or None)
            usage = _sum_usage(usage, response.usage)
            step = Step(response=response, tool_executions=[])
            steps.append(step)
            if response.finish_reason == "stop" and not response.tool_calls:
                result = self._result(
                    response,
                    snapshot,
                    usage,
                    steps,
                    conversation,
                    events,
                    counts,
                    input if recalled else None,
                    delegations,
                )
                result.recalled = recalled
                result.memory_embedding_usage = memory_usage
                if self._memory is not None and self._memory.auto_update:
                    result.memory_update = update_memory(
                        result, input, conversation, self._memory, self._role, self._llm
                    )
                    result.memory_embedding_usage = memory_usage.plus(
                        result.memory_update.embedding_usage
                    )
                if self._memory is not None:
                    logging.getLogger("legion").debug(
                        "Agent memory finished",
                        extra={
                            "recalled_count": len(result.recalled),
                            "write_count": len(result.memory_update.writes)
                            if result.memory_update is not None
                            else 0,
                            "summary_calls": result.memory_update.summary_calls
                            if result.memory_update is not None
                            else 0,
                            "embedding_calls": result.memory_embedding_usage.calls,
                        },
                    )
                self._log_delegation_run(
                    delegations, time.monotonic() - run_started, result.total_usage
                )
                return result
            if (
                response.finish_reason != "tool_calls"
                or not response.tool_calls
                or not effective_tools
            ):
                raise AgentError("Agent did not produce a complete response.", response=response)
            partial = self._result(
                response,
                snapshot,
                usage,
                steps,
                compactions=events,
                input_token_counts=counts,
                delegations=delegations,
            )
            if len(steps) >= request_limit:
                raise MaxIterationsError(partial)
            if executed + len(response.tool_calls) > tool_limit:
                raise MaxToolCallsError(partial)
            prepared = self._preflight(response, effective_tools)
            run_messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                    response_items=response.output_items or None,
                )
            )
            for call, selected, arguments in prepared:
                started = time.monotonic()
                if self._delegation and call.name == "delegate":
                    if len(delegations) >= self._max_workers:
                        raise DelegationLimitError(
                            self._result(
                                response,
                                snapshot,
                                usage,
                                steps,
                                compactions=events,
                                input_token_counts=counts,
                                delegations=delegations,
                            ),
                            self._max_workers,
                        )
                    worker = self._worker(arguments)
                    try:
                        worker_result = worker.run(arguments["instruction"])
                    except Exception as error:
                        duration = time.monotonic() - started
                        delegations.append(
                            DelegationRecord(
                                call.id,
                                arguments["role"],
                                arguments["goal"],
                                arguments["instruction"],
                                None,
                                None,
                                duration,
                            )
                        )
                        self._log_delegation(call.id, len(delegations), duration, None)
                        raise DelegationError(
                            self._result(
                                response,
                                snapshot,
                                usage,
                                steps,
                                compactions=events,
                                input_token_counts=counts,
                                delegations=delegations,
                            ),
                            call.id,
                        ) from error
                    duration = time.monotonic() - started
                    output = worker_result.output
                    delegations.append(
                        DelegationRecord(
                            call.id,
                            arguments["role"],
                            arguments["goal"],
                            arguments["instruction"],
                            output,
                            worker_result,
                            duration,
                        )
                    )
                    self._log_delegation(call.id, len(delegations), duration, worker_result)
                else:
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
                run_messages.append(Message(role="tool", tool_call_id=call.id, content=output))
                executed += 1

    async def arun(
        self,
        input: str,
        *,
        conversation: Conversation | None = None,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
    ) -> AgentResult:
        run_started = time.monotonic()
        history = self._history(conversation)
        run_messages, request_limit, tool_limit = self._start(
            input, True, max_iterations, max_tool_calls
        )
        effective_tools = self._effective_tools(True)
        delegations: list[DelegationRecord] = []
        recalled: list[MemoryHit] = []
        memory_usage = EmbeddingUsage()
        if self._memory is not None:
            recalled, augmented, memory_usage = await arecall(self._memory, input)
            run_messages[1] = Message(role="user", content=augmented)
        usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        steps: list[Step] = []
        counts: list[int] = []
        events: list[CompactionEvent] = []
        executed = 0
        while True:
            history = await self._apreflight_context(
                run_messages, history, counts, events, effective_tools
            )
            messages = self._with_history(run_messages, history)
            snapshot = [message.model_copy(deep=True) for message in messages]
            response = await self._llm.acomplete(snapshot, tools=effective_tools or None)
            usage = _sum_usage(usage, response.usage)
            step = Step(response=response, tool_executions=[])
            steps.append(step)
            if response.finish_reason == "stop" and not response.tool_calls:
                result = self._result(
                    response,
                    snapshot,
                    usage,
                    steps,
                    conversation,
                    events,
                    counts,
                    input if recalled else None,
                    delegations,
                )
                result.recalled = recalled
                result.memory_embedding_usage = memory_usage
                if self._memory is not None and self._memory.auto_update:
                    result.memory_update = await aupdate_memory(
                        result, input, conversation, self._memory, self._role, self._llm
                    )
                    result.memory_embedding_usage = memory_usage.plus(
                        result.memory_update.embedding_usage
                    )
                if self._memory is not None:
                    logging.getLogger("legion").debug(
                        "Agent memory finished",
                        extra={
                            "recalled_count": len(result.recalled),
                            "write_count": len(result.memory_update.writes)
                            if result.memory_update is not None
                            else 0,
                            "summary_calls": result.memory_update.summary_calls
                            if result.memory_update is not None
                            else 0,
                            "embedding_calls": result.memory_embedding_usage.calls,
                        },
                    )
                self._log_delegation_run(
                    delegations, time.monotonic() - run_started, result.total_usage
                )
                return result
            if (
                response.finish_reason != "tool_calls"
                or not response.tool_calls
                or not effective_tools
            ):
                raise AgentError("Agent did not produce a complete response.", response=response)
            partial = self._result(
                response,
                snapshot,
                usage,
                steps,
                compactions=events,
                input_token_counts=counts,
                delegations=delegations,
            )
            if len(steps) >= request_limit:
                raise MaxIterationsError(partial)
            if executed + len(response.tool_calls) > tool_limit:
                raise MaxToolCallsError(partial)
            prepared = self._preflight(response, effective_tools)
            run_messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                    response_items=response.output_items or None,
                )
            )
            for call, selected, arguments in prepared:
                started = time.monotonic()
                if self._delegation and call.name == "delegate":
                    if len(delegations) >= self._max_workers:
                        raise DelegationLimitError(
                            self._result(
                                response,
                                snapshot,
                                usage,
                                steps,
                                compactions=events,
                                input_token_counts=counts,
                                delegations=delegations,
                            ),
                            self._max_workers,
                        )
                    worker = self._worker(arguments)
                    try:
                        worker_result = await worker.arun(arguments["instruction"])
                    except Exception as error:
                        duration = time.monotonic() - started
                        delegations.append(
                            DelegationRecord(
                                call.id,
                                arguments["role"],
                                arguments["goal"],
                                arguments["instruction"],
                                None,
                                None,
                                duration,
                            )
                        )
                        self._log_delegation(call.id, len(delegations), duration, None)
                        raise DelegationError(
                            self._result(
                                response,
                                snapshot,
                                usage,
                                steps,
                                compactions=events,
                                input_token_counts=counts,
                                delegations=delegations,
                            ),
                            call.id,
                        ) from error
                    duration = time.monotonic() - started
                    output = worker_result.output
                    delegations.append(
                        DelegationRecord(
                            call.id,
                            arguments["role"],
                            arguments["goal"],
                            arguments["instruction"],
                            output,
                            worker_result,
                            duration,
                        )
                    )
                    self._log_delegation(call.id, len(delegations), duration, worker_result)
                else:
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
                run_messages.append(Message(role="tool", tool_call_id=call.id, content=output))
                executed += 1
