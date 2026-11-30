"""Text completion facade with explicit per-call client ownership."""

import logging
import os
import time
from collections.abc import Sequence
from copy import deepcopy
from typing import Any, cast

import openai

from legion.exceptions import ConfigurationError, LLMError
from legion.reliability import RetryPolicy, request_async, request_sync
from legion.tools import Tool

from ._openai import (
    RESERVED,
    check_keywords,
    encode_messages,
    normalize,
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
        retry: RetryPolicy | None = None,
        **extra_params: Any,
    ) -> None:
        if retry is not None and not isinstance(retry, RetryPolicy):
            from legion.exceptions import RetryConfigurationError

            raise RetryConfigurationError("Invalid retry policy.")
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
        self._retry = retry

    def __repr__(self) -> str:
        return "LLM()"

    @property
    def model(self) -> str:
        return str(self._options["model"])

    @property
    def retry(self) -> RetryPolicy | None:
        return self._retry

    def _safe_model(self) -> str:
        return self.model.replace(self._api_key, "[REDACTED]") if self._api_key else self.model

    def _request(
        self, messages: Sequence[Message | dict[str, Any]], overrides: dict[str, Any]
    ) -> dict[str, Any]:
        payload = encode_messages(messages)
        if RESERVED.intersection(overrides):
            raise ConfigurationError("Transport options cannot be overridden per call.")
        options = validate_options({**deepcopy(self._options), **deepcopy(overrides)})
        return {**options, "input": payload, "store": False}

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
        if self._client is not None:
            create = self._client.responses.create
            check_keywords(create, request)
            result = request_sync(
                lambda payload: normalize(create(**payload)), request, self._retry, owned=False
            )
        else:
            with openai.OpenAI(**self._client_options()) as client:
                create = client.responses.create
                check_keywords(create, request)
                result = request_sync(
                    lambda payload: normalize(create(**payload)), request, self._retry, owned=True
                )
        self._log(result, len(messages), started)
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
        if self._async_client is not None:
            create = self._async_client.responses.create
            check_keywords(create, request)
            result = await request_async(
                lambda payload: self._anormalize(create, payload),
                request,
                self._retry,
                owned=False,
            )
        else:
            async with openai.AsyncOpenAI(**self._client_options()) as client:
                create = client.responses.create
                check_keywords(create, request)
                result = await request_async(
                    lambda payload: self._anormalize(create, payload),
                    request,
                    self._retry,
                    owned=True,
                )
        self._log(result, len(messages), started)
        return result

    @staticmethod
    async def _anormalize(create: Any, payload: dict[str, Any]) -> LLMResponse:
        return normalize(await create(**payload))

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
                    "name": item.name,
                    "description": item.description,
                    "parameters": item.parameters,
                    "strict": False,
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

    def _count_request(
        self, messages: Sequence[Message | dict[str, Any]], tools: Sequence[Tool] | None
    ) -> dict[str, Any]:
        request = {"model": self.model, "input": encode_messages(messages)}
        request.update(self._tool_request(tools))
        return request

    @staticmethod
    def _checked_count(response: Any) -> int:
        count = getattr(response, "input_tokens", None)
        if type(count) is not int or count < 0:
            raise LLMError("Invalid provider token count.")
        return count

    @staticmethod
    def _checked_compaction(response: Any) -> list[dict[str, Any]]:
        output = getattr(response, "output", None)
        if not isinstance(output, list) or not output:
            raise LLMError("Invalid provider compaction response.")
        items: list[dict[str, Any]] = []
        for item in output:
            if isinstance(item, dict):
                data = deepcopy(item)
            elif hasattr(item, "model_dump"):
                data = item.model_dump(exclude_none=True)
            else:
                raise LLMError("Invalid provider compaction response.")
            if not isinstance(data, dict) or data.get("role") in ("system", "developer"):
                raise LLMError("Invalid provider compaction response.")
            items.append(data)
        return items

    def count_input_tokens(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        tools: Sequence[Tool] | None = None,
    ) -> int:
        request = self._count_request(messages, tools)
        started = time.monotonic()
        if self._client is not None:
            count = self._client.responses.input_tokens.count
            check_keywords(count, request)
            response = request_sync(
                lambda payload: count(**payload), request, self._retry, owned=False
            )
        else:
            with openai.OpenAI(**self._client_options()) as client:
                count = client.responses.input_tokens.count
                check_keywords(count, request)
                response = request_sync(
                    lambda payload: count(**payload), request, self._retry, owned=True
                )
        result = self._checked_count(response)
        logger.debug(
            "Input tokens counted",
            extra={
                "model": self._safe_model(),
                "input_tokens": result,
                "latency": time.monotonic() - started,
            },
        )
        return result

    async def acount_input_tokens(
        self,
        messages: Sequence[Message | dict[str, Any]],
        *,
        tools: Sequence[Tool] | None = None,
    ) -> int:
        request = self._count_request(messages, tools)
        started = time.monotonic()
        if self._async_client is not None:
            count = self._async_client.responses.input_tokens.count
            check_keywords(count, request)
            response = await request_async(
                lambda payload: count(**payload), request, self._retry, owned=False
            )
        else:
            async with openai.AsyncOpenAI(**self._client_options()) as client:
                count = client.responses.input_tokens.count
                check_keywords(count, request)
                response = await request_async(
                    lambda payload: count(**payload), request, self._retry, owned=True
                )
        result = self._checked_count(response)
        logger.debug(
            "Input tokens counted",
            extra={
                "model": self._safe_model(),
                "input_tokens": result,
                "latency": time.monotonic() - started,
            },
        )
        return result

    def _compact_items(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        request = {"model": self.model, "input": deepcopy(items)}
        if self._client is not None:
            compact = self._client.responses.compact
            check_keywords(compact, request)
            response = request_sync(
                lambda payload: compact(**payload), request, self._retry, owned=False
            )
        else:
            with openai.OpenAI(**self._client_options()) as client:
                compact = cast(Any, client.responses.compact)
                check_keywords(compact, request)
                response = request_sync(
                    lambda payload: compact(**payload), request, self._retry, owned=True
                )
        return self._checked_compaction(response)

    async def _acompact_items(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        request = {"model": self.model, "input": deepcopy(items)}
        if self._async_client is not None:
            compact = self._async_client.responses.compact
            check_keywords(compact, request)
            response = await request_async(
                lambda payload: compact(**payload), request, self._retry, owned=False
            )
        else:
            async with openai.AsyncOpenAI(**self._client_options()) as client:
                compact = cast(Any, client.responses.compact)
                check_keywords(compact, request)
                response = await request_async(
                    lambda payload: compact(**payload), request, self._retry, owned=True
                )
        return self._checked_compaction(response)
