"""Text completion facade with explicit per-call client ownership."""

import logging
import os
import time
from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import openai

from legion.exceptions import ConfigurationError
from legion.tools import Tool

from ._openai import (
    RESERVED,
    check_keywords,
    encode_messages,
    normalize,
    translate_error,
    validate_options,
)
from .models import LLMResponse, Message

logger = logging.getLogger("legion")


class LLM:
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: str | list[str] | None = None,
        seed: int | None = None,
        timeout: float | None = None,
        client: Any | None = None,
        async_client: Any | None = None,
        **extra_params: Any,
    ) -> None:
        options = dict(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            seed=seed,
            timeout=timeout,
            **extra_params,
        )
        validate_options(options)
        self._options = deepcopy(options)
        self._api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY")
        if self._api_key is not None and not self._api_key.strip():
            raise ConfigurationError("API key must be nonblank.")
        if not self._api_key and client is None and async_client is None:
            raise ConfigurationError("An API key or injected client is required.")
        self._base_url = base_url
        self._client = client
        self._async_client = async_client

    def __repr__(self) -> str:
        return "LLM()"

    def _request(
        self, messages: Sequence[Message | dict[str, Any]], overrides: dict[str, Any]
    ) -> dict[str, Any]:
        payload = encode_messages(messages)
        if RESERVED.intersection(overrides):
            raise ConfigurationError("Transport options cannot be overridden per call.")
        options = validate_options({**deepcopy(self._options), **deepcopy(overrides)})
        return {**options, "messages": payload}

    def _client_options(self) -> dict[str, Any]:
        if not self._api_key:
            raise ConfigurationError("An API key is required for this completion path.")
        options: dict[str, Any] = {"api_key": self._api_key, "max_retries": 0}
        if self._base_url is not None:
            options["base_url"] = self._base_url
        return options

    def complete(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        tools: Sequence[Tool] | None = None,
        **overrides: Any,
    ) -> LLMResponse:
        request = self._request(messages, overrides)
        request.update(self._tool_request(tools))
        started = time.monotonic()
        try:
            if self._client is not None:
                create = self._client.chat.completions.create
                check_keywords(create, request)
                result = normalize(create(**request))
            else:
                with openai.OpenAI(**self._client_options()) as client:
                    check_keywords(client.chat.completions.create, request)
                    result = normalize(client.chat.completions.create(**request))
        except openai.APIError as error:
            raise translate_error(error) from error
        self._log(result, len(request["messages"]), started)
        return result

    async def acomplete(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        tools: Sequence[Tool] | None = None,
        **overrides: Any,
    ) -> LLMResponse:
        request = self._request(messages, overrides)
        request.update(self._tool_request(tools))
        started = time.monotonic()
        try:
            if self._async_client is not None:
                create = self._async_client.chat.completions.create
                check_keywords(create, request)
                result = normalize(await create(**request))
            else:
                async with openai.AsyncOpenAI(**self._client_options()) as client:
                    check_keywords(client.chat.completions.create, request)
                    result = normalize(await client.chat.completions.create(**request))
        except openai.APIError as error:
            raise translate_error(error) from error
        self._log(result, len(request["messages"]), started)
        return result

    def _tool_request(self, tools: Sequence[Tool] | None) -> dict[str, Any]:
        if tools is None:
            return {}
        if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
            raise ConfigurationError("Tools must be a sequence of Tool objects.")
        if not tools:
            return {}
        if any(not isinstance(item, Tool) for item in tools):
            raise ConfigurationError("Tools must be Tool objects.")
        names = [item.name for item in tools]
        if len(names) != len(set(names)):
            raise ConfigurationError("Tool names must be unique.")
        return {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": item.name,
                        "description": item.description,
                        "parameters": item.parameters,
                    },
                }
                for item in tools
            ]
        }

    def _log(self, result: LLMResponse, count: int, started: float) -> None:
        model = result.model
        if self._api_key:
            model = model.replace(self._api_key, "[REDACTED]")
        logger.debug(
            "Completion finished",
            extra={
                "model": model,
                "message_count": count,
                "latency": time.monotonic() - started,
                "usage": result.usage.model_dump(),
            },
        )
