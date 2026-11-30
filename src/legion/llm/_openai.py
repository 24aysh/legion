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

from .models import FinishReason, LLMResponse, Message, ToolCall, Usage

RESERVED = {
    "api_key",
    "base_url",
    "client",
    "async_client",
    "max_retries",
    "retry",
    "messages",
    "input",
    "tools",
}
UNSUPPORTED = {
    "tool_choice",
    "parallel_tool_calls",
    "functions",
    "function_call",
    "response_format",
    "stream_options",
    "audio",
    "modalities",
    "stop",
    "seed",
    "n",
    "max_completion_tokens",
    "previous_response_id",
    "conversation",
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
    if "store" in merged and merged["store"] is not False:
        raise ConfigurationError("Stored responses are unsupported.")
    body = merged.get("extra_body")
    protected = (
        RESERVED
        | UNSUPPORTED
        | {
            "model",
            "temperature",
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "store",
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
        if "max_output_tokens" in merged:
            raise ConfigurationError("Specify only one output token limit name.")
        merged["max_output_tokens"] = merged.pop("max_tokens")
    return merged


def encode_messages(messages: Sequence[Message | dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages:
        raise InvalidMessageError("A nonempty sequence of text messages is required.")
    try:
        validated = [Message.model_validate(message) for message in messages]
        payload: list[dict[str, Any]] = []
        for message in validated:
            if message.response_items is not None:
                payload.extend(message.response_items)
                continue
            if message.role == "tool":
                payload.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.tool_call_id,
                        "output": message.content,
                    }
                )
            else:
                if message.role != "assistant" or message.content:
                    payload.append({"role": message.role, "content": message.content})
                for call in message.tool_calls or []:
                    payload.append(
                        {
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.name,
                            "arguments": call.arguments,
                        }
                    )
        return payload
    except ValidationError:
        raise InvalidMessageError("Messages require a supported role and string content.") from None


def normalize(response: Any) -> LLMResponse:
    def plain(value: Any) -> Any:
        if hasattr(value, "model_dump"):
            return value.model_dump(exclude_none=True)
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if hasattr(value, "__dict__"):
            return plain(vars(value))
        raise TypeError("Unsupported provider item")

    try:
        if response.status not in ("completed", "incomplete"):
            raise TypeError("Unexpected response status")
        reported_usage = getattr(response, "usage", None)
        usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        if reported_usage is not None:
            usage = Usage(
                prompt_tokens=reported_usage.input_tokens,
                completion_tokens=reported_usage.output_tokens,
                total_tokens=reported_usage.total_tokens,
            )
        normalized_calls = []
        parts = []
        refused = False
        output_items = []
        for item in response.output:
            output_items.append(plain(item))
            if item.type == "function_call":
                normalized_calls.append(
                    ToolCall(id=item.call_id, name=item.name, arguments=item.arguments)
                )
            elif item.type == "message":
                for content in item.content:
                    if content.type == "output_text":
                        parts.append(content.text)
                    elif content.type == "refusal":
                        refused = True
                    else:
                        raise TypeError("Unsupported output content")
            elif item.type != "reasoning":
                raise TypeError("Unsupported output item")
        if response.status == "incomplete":
            detail = getattr(getattr(response, "incomplete_details", None), "reason", None)
            reason: FinishReason = (
                "length"
                if detail == "max_output_tokens"
                else "content_filter"
                if detail == "content_filter"
                else "other"
            )
        else:
            reason = "tool_calls" if normalized_calls else "content_filter" if refused else "stop"
        return LLMResponse(
            content="".join(parts),
            finish_reason=reason,
            usage=usage,
            model=response.model,
            id=response.id,
            tool_calls=normalized_calls,
            output_items=output_items,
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
