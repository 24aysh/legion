"""OpenAI wire translation, kept separate from client lifetime."""

from collections.abc import Mapping, Sequence
from inspect import signature
from typing import Any

import openai
from pydantic import ValidationError

from legion.exceptions import (
    AuthenticationError,
    BadRequestError,
    ConfigurationError,
    ContextLengthExceededError,
    InvalidMessageError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    RateLimitError,
)

from .models import LLMResponse, Message, Usage

RESERVED = {"api_key", "base_url", "client", "async_client", "max_retries", "messages"}
UNSUPPORTED = {
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "functions",
    "function_call",
    "response_format",
    "stream_options",
    "audio",
    "modalities",
}


def validate_options(options: dict[str, Any]) -> dict[str, Any]:
    if RESERVED.intersection(options):
        raise ConfigurationError("Transport options cannot be request parameters.")
    merged = {key: value for key, value in options.items() if value is not None}
    model = merged.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ConfigurationError("A nonblank model name is required.")
    if UNSUPPORTED.intersection(merged):
        raise ConfigurationError("This request capability is unsupported in Legion v1.0.")
    if "stream" in merged and merged["stream"] is not False:
        raise ConfigurationError("Streaming is unsupported in Legion v1.0.")
    if "n" in merged and (type(merged["n"]) is not int or merged["n"] != 1):
        raise ConfigurationError("Exactly one completion is supported.")
    body = merged.get("extra_body")
    protected = (
        RESERVED
        | UNSUPPORTED
        | {
            "model",
            "temperature",
            "max_tokens",
            "max_completion_tokens",
            "top_p",
            "stop",
            "seed",
            "timeout",
            "stream",
            "n",
        }
    )
    if isinstance(body, Mapping) and protected.intersection(body):
        raise ConfigurationError("Extra body fields cannot override Legion request controls.")
    if "max_tokens" in merged:
        if "max_completion_tokens" in merged:
            raise ConfigurationError("Specify only one output token limit name.")
        merged["max_completion_tokens"] = merged.pop("max_tokens")
    return merged


def encode_messages(messages: Sequence[Message | dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        raise InvalidMessageError("A nonempty sequence of text messages is required.")
    try:
        return [Message.model_validate(message).model_dump() for message in messages]
    except ValidationError:
        raise InvalidMessageError("Messages require a supported role and string content.") from None


def normalize(response: Any) -> LLMResponse:
    try:
        choice = response.choices[0]
        reported_usage = getattr(response, "usage", None)
        usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        if reported_usage is not None:
            usage = Usage(
                prompt_tokens=reported_usage.prompt_tokens,
                completion_tokens=reported_usage.completion_tokens,
                total_tokens=reported_usage.total_tokens,
            )
        reason = choice.finish_reason
        return LLMResponse(
            content=choice.message.content if choice.message.content is not None else "",
            finish_reason=reason if reason in ("stop", "length", "content_filter") else "other",
            usage=usage,
            model=response.model,
            id=response.id,
            raw=response,
        )
    except (AttributeError, IndexError, TypeError, ValidationError):
        raise LLMError("Invalid provider response.") from None


def check_keywords(create: Any, request: dict[str, Any]) -> None:
    # Bind before invoking: an unrelated TypeError inside a client must still propagate.
    try:
        parameters = signature(create)
    except (TypeError, ValueError):
        return  # Some opaque extension callables do not expose a Python signature.
    try:
        parameters.bind(**request)
    except TypeError:
        raise ConfigurationError("Unsupported completion request parameters.") from None


def translate_error(error: openai.APIError) -> LLMError:
    if isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return AuthenticationError("Provider authentication or permission denied.")
    if isinstance(error, openai.RateLimitError):
        return RateLimitError("Provider rate limit reached.")
    if isinstance(error, openai.APITimeoutError):
        return LLMTimeoutError("Provider request timed out.")
    if isinstance(error, openai.APIConnectionError):
        return LLMConnectionError("Provider connection failed.")
    if isinstance(error, openai.APIStatusError) and error.status_code in (400, 404, 422):
        body = error.body
        nested = body.get("error", body) if isinstance(body, dict) else {}
        code = nested.get("code") if isinstance(nested, dict) else None
        if error.code == "context_length_exceeded" or code == "context_length_exceeded":
            return ContextLengthExceededError("Provider context length exceeded.")
        return BadRequestError("Provider rejected the request.")
    return LLMError("Provider API request failed.")
