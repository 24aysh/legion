"""Stable exception types for callers; provider failures retain their causes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm.models import LLMResponse


class LegionError(Exception):
    """Base class for Legion failures."""


class ConfigurationError(LegionError):
    """Invalid local configuration."""


class InvalidMessageError(LegionError, ValueError):
    """Invalid text conversation."""


class LLMError(LegionError):
    """Provider request or response failure."""


class AuthenticationError(LLMError):
    """Provider denied access."""


class RateLimitError(LLMError):
    """Provider rate limit reached."""


class LLMTimeoutError(LLMError):
    """Provider request timed out."""


class LLMConnectionError(LLMError):
    """Provider connection failed."""


class BadRequestError(LLMError):
    """Provider rejected the request."""


class ContextLengthExceededError(BadRequestError):
    """Provider context window exceeded."""


class AgentError(LegionError):
    """An agent run did not produce a complete result."""

    response: LLMResponse | None

    def __init__(self, message: str, *, response: LLMResponse | None = None) -> None:
        super().__init__(message)
        self.response = response


class AgentConfigurationError(AgentError):
    """Invalid agent configuration."""
