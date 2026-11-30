"""Bounded retries for one OpenAI Responses request at a time."""

from __future__ import annotations

import asyncio
import math
import random
import time
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, TypeVar

import openai

from .exceptions import LLMTimeoutError, RetryConfigurationError
from .llm._openai import translate_error

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 0.25
    max_delay: float = 5.0
    max_elapsed: float = 30.0
    jitter: float = 0.25

    def __post_init__(self) -> None:
        if (
            type(self.max_attempts) is not int
            or self.max_attempts < 1
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                for value in (self.base_delay, self.max_delay, self.max_elapsed, self.jitter)
            )
            or self.base_delay <= 0
            or self.max_delay < self.base_delay
            or self.max_elapsed <= 0
            or not 0 <= self.jitter <= 1
        ):
            raise RetryConfigurationError("Invalid retry policy.")


def _eligible(error: openai.APIError) -> bool:
    if isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return False
    if isinstance(error, openai.RateLimitError):
        body = error.body
        nested = body.get("error", body) if isinstance(body, dict) else {}
        code = nested.get("code") if isinstance(nested, dict) else None
        return error.code != "insufficient_quota" and code != "insufficient_quota"
    if isinstance(error, (openai.APITimeoutError, openai.APIConnectionError)):
        return True
    if isinstance(error, openai.APIStatusError):
        return error.status_code in (408, 409) or 500 <= error.status_code < 600
    return False


def _retry_after(error: openai.APIError) -> float | None:
    response = getattr(error, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    if header is None:
        return None
    try:
        seconds = float(header)
    except ValueError:
        try:
            parsed = parsedate_to_datetime(header)
            seconds = (parsed - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return float(seconds) if math.isfinite(seconds) and seconds >= 0 else None


def _delay(policy: RetryPolicy, attempt: int, error: openai.APIError) -> float:
    base = min(policy.max_delay, policy.base_delay * (2 ** (attempt - 1)))
    jittered = base * (1 + random.uniform(-policy.jitter, policy.jitter))
    server = _retry_after(error)
    return float(max(jittered, server) if server is not None else jittered)


def request_sync(
    call: Callable[[dict[str, Any]], T],
    request: dict[str, Any],
    policy: RetryPolicy | None,
    *,
    owned: bool,
) -> T:
    started = time.monotonic()
    attempts = policy.max_attempts if policy is not None else 1
    last_error: openai.APIError | None = None
    for attempt in range(1, attempts + 1):
        payload = deepcopy(request)
        if policy is not None and owned:
            remaining = policy.max_elapsed - (time.monotonic() - started)
            if remaining <= 0:
                if last_error is not None:
                    raise translate_error(last_error) from last_error
                raise LLMTimeoutError("Provider request timed out.")
            payload["timeout"] = min(float(payload.get("timeout") or remaining), remaining)
        try:
            return call(payload)
        except openai.APIError as error:
            last_error = error
            if policy is None or attempt == attempts or not _eligible(error):
                raise translate_error(error) from error
            delay = _delay(policy, attempt, error)
            if time.monotonic() - started + delay >= policy.max_elapsed:
                raise translate_error(error) from error
            time.sleep(delay)
    raise AssertionError("Unreachable retry state.")


async def request_async(
    call: Callable[[dict[str, Any]], Awaitable[T]],
    request: dict[str, Any],
    policy: RetryPolicy | None,
    *,
    owned: bool,
) -> T:
    started = time.monotonic()
    attempts = policy.max_attempts if policy is not None else 1
    last_error: openai.APIError | None = None
    for attempt in range(1, attempts + 1):
        payload = deepcopy(request)
        if policy is not None and owned:
            remaining = policy.max_elapsed - (time.monotonic() - started)
            if remaining <= 0:
                if last_error is not None:
                    raise translate_error(last_error) from last_error
                raise LLMTimeoutError("Provider request timed out.")
            payload["timeout"] = min(float(payload.get("timeout") or remaining), remaining)
        try:
            return await call(payload)
        except openai.APIError as error:
            last_error = error
            if policy is None or attempt == attempts or not _eligible(error):
                raise translate_error(error) from error
            delay = _delay(policy, attempt, error)
            if time.monotonic() - started + delay >= policy.max_elapsed:
                raise translate_error(error) from error
            await asyncio.sleep(delay)
    raise AssertionError("Unreachable retry state.")
