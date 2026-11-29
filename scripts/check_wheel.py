"""A24/B18/C28: run using the installed wheel from outside this checkout."""

from importlib.metadata import version
from importlib.resources import files
from types import SimpleNamespace

import legion


def main() -> None:
    assert version("legion-sdk") == "3.0.0"
    for name in (
        "Agent",
        "AgentResult",
        "AgentError",
        "AgentConfigurationError",
        "tool",
        "Tool",
        "ToolCall",
        "ToolExecution",
        "Step",
        "ToolDefinitionError",
        "ToolCallError",
        "ToolExecutionError",
        "MaxIterationsError",
        "MaxToolCallsError",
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

    @legion.tool
    def add(a: int, b: int) -> int:
        """Add integers."""
        return a + b

    tool_call = SimpleNamespace(
        id="wheel-tool",
        type="function",
        function=SimpleNamespace(name="add", arguments='{"a":2,"b":3}'),
    )
    first = SimpleNamespace(
        id="tool-1",
        model="wheel",
        usage=None,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=[tool_call]),
                finish_reason="tool_calls",
            )
        ],
    )
    replies = iter((first, raw))
    scripted = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: next(replies)))
    )
    tool_result = legion.Agent(
        llm=legion.LLM("wheel", client=scripted), role="Calculator", goal="Add", tools=[add]
    ).run("2+3")
    assert tool_result.output == "hello" and tool_result.iterations == 2
    assert tool_result.steps[0].tool_executions[0].output == "5"
    print("Installed wheel: exports, typing marker, completion and tool agent passed")


if __name__ == "__main__":
    main()
