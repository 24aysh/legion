"""A24/B18: run using the installed wheel from outside this checkout."""

from importlib.metadata import version
from importlib.resources import files
from types import SimpleNamespace

import legion


def main() -> None:
    assert version("legion-sdk") == "2.0.0"
    for name in (
        "Agent",
        "AgentResult",
        "AgentError",
        "AgentConfigurationError",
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
    agent = legion.Agent(llm=legion.LLM("wheel", client=client), role="Analyst", goal="Help")
    agent_result = agent.run("hi")
    assert isinstance(agent_result, legion.AgentResult)
    assert agent_result.output == "hello"
    assert agent_result.messages[0].role == "system"
    assert agent_result.messages[1] == legion.Message(role="user", content="hi")
    print("Installed wheel: exports, typing marker, completion and agent passed")


if __name__ == "__main__":
    main()
