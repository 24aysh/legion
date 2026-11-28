"""A24: run using the installed wheel from outside this checkout."""

from importlib.resources import files
from types import SimpleNamespace

import legion


def main() -> None:
    for name in (
        "LLM",
        "Message",
        "Usage",
        "LLMResponse",
        "Role",
        "FinishReason",
        "LegionError",
        "ConfigurationError",
        "InvalidMessageError",
        "LLMError",
        "AuthenticationError",
        "RateLimitError",
        "LLMTimeoutError",
        "LLMConnectionError",
        "BadRequestError",
        "ContextLengthExceededError",
    ):
        assert getattr(legion, name) is not None
    assert files("legion").joinpath("py.typed").is_file()
    raw = SimpleNamespace(
        id="wheel",
        model="wheel",
        usage=None,
        choices=[SimpleNamespace(message=SimpleNamespace(content="hello"), finish_reason="stop")],
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: raw))
    )
    result = legion.LLM("wheel", client=client).complete(
        [legion.Message(role="user", content="hi")]
    )
    assert result.content == "hello" and result.raw is raw
    assert "raw" not in result.model_dump()
    print("Installed wheel: exports, typing marker and completion passed")


if __name__ == "__main__":
    main()
