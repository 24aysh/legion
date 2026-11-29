"""Validated text inputs and normalized completion results."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Role = Literal["system", "user", "assistant", "tool"]
FinishReason = Literal["stop", "length", "content_filter", "tool_calls", "other"]


class ToolCall(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: str = Field(repr=False)

    @field_validator("id", "name")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Tool call identifiers must be nonblank.")
        return value


class Message(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", revalidate_instances="always")
    role: Role
    content: str
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    response_items: list[dict[str, Any]] | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def check_tool_fields(self) -> "Message":
        if self.response_items is not None and self.role != "assistant":
            raise ValueError("Only assistant messages may carry response items.")
        if self.tool_calls is not None and (self.role != "assistant" or not self.tool_calls):
            raise ValueError("Only assistant messages may carry nonempty tool calls.")
        if self.role == "tool":
            if not self.tool_call_id or not self.tool_call_id.strip():
                raise ValueError("Tool messages require a tool call ID.")
        elif self.tool_call_id is not None:
            raise ValueError("Only tool messages may carry a tool call ID.")
        return self


class Usage(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class LLMResponse(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    content: str
    finish_reason: FinishReason
    usage: Usage
    model: str
    id: str
    tool_calls: list[ToolCall] = Field(default_factory=list, repr=False)
    output_items: list[dict[str, Any]] = Field(default_factory=list, repr=False)
    raw: Any = Field(exclude=True, repr=False)
