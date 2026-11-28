"""Stable exception types for callers; provider failures retain their causes."""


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
