"""Validated text inputs and normalized completion results."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant"]
FinishReason = Literal["stop", "length", "content_filter", "other"]


class Message(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", revalidate_instances="always")
    role: Role
    content: str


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
    raw: Any = Field(exclude=True, repr=False)
