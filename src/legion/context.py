"""Caller-owned, immutable Responses history and context budgets."""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from .exceptions import AgentConfigurationError, AgentError


@dataclass(frozen=True, init=False, repr=False)
class Conversation:
    _items: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    _model: str | None = None
    _prompt_digest: str | None = None

    def __init__(self) -> None:
        object.__setattr__(self, "_items", ())
        object.__setattr__(self, "_model", None)
        object.__setattr__(self, "_prompt_digest", None)

    def __repr__(self) -> str:
        return "Conversation()"

    @property
    def items(self) -> tuple[dict[str, Any], ...]:
        return deepcopy(self._items)

    @property
    def model(self) -> str | None:
        return self._model

    def clear(self) -> Conversation:
        return Conversation()

    @classmethod
    def _from_items(
        cls, items: list[dict[str, Any]], model: str, prompt_digest: str
    ) -> Conversation:
        if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
            raise AgentError("Invalid conversation items.")
        if any(item.get("role") in ("system", "developer") for item in items):
            raise AgentError("Invalid conversation items.")
        try:
            json.dumps(items, allow_nan=False)
        except (TypeError, ValueError):
            raise AgentError("Invalid conversation items.") from None
        allowed = {
            None,
            "message",
            "reasoning",
            "function_call",
            "function_call_output",
            "compaction",
        }
        if any(
            item.get("type") not in allowed
            or (
                item.get("type") in (None, "message")
                and item.get("role") not in ("user", "assistant")
            )
            for item in items
        ):
            raise AgentError("Invalid conversation items.")
        if any(
            item.get("type") == "compaction" and not isinstance(item.get("encrypted_content"), str)
            for item in items
        ):
            raise AgentError("Invalid conversation items.")
        if not any(item.get("type") == "compaction" for item in items):
            pending: set[str] = set()
            for item in items:
                kind = item.get("type")
                if kind == "function_call":
                    call_id = item.get("call_id")
                    if not isinstance(call_id, str) or not call_id or call_id in pending:
                        raise AgentError("Invalid conversation items.")
                    pending.add(call_id)
                elif kind == "function_call_output":
                    call_id = item.get("call_id")
                    if call_id not in pending:
                        raise AgentError("Invalid conversation items.")
                    pending.remove(call_id)
            if pending:
                raise AgentError("Invalid conversation items.")
        result = cls()
        object.__setattr__(result, "_items", tuple(deepcopy(items)))
        object.__setattr__(result, "_model", model)
        object.__setattr__(result, "_prompt_digest", prompt_digest)
        return result


@dataclass(frozen=True)
class ContextPolicy:
    max_context_tokens: int
    output_reserve: int = 1024
    compact_at_ratio: float = 0.8

    def __post_init__(self) -> None:
        if (
            type(self.max_context_tokens) is not int
            or self.max_context_tokens <= 0
            or type(self.output_reserve) is not int
            or not 0 < self.output_reserve < self.max_context_tokens
            or type(self.compact_at_ratio) not in (int, float)
            or not isfinite(self.compact_at_ratio)
            or not 0 < self.compact_at_ratio < 1
        ):
            raise AgentConfigurationError("Invalid context policy.")


@dataclass(frozen=True)
class CompactionEvent:
    input_tokens_before: int
    input_tokens_after: int
    items_before: int
    items_after: int


@dataclass(frozen=True)
class CompactionResult:
    conversation: Conversation
    event: CompactionEvent
