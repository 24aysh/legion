"""Run offline with: uv run python examples/tool_agent.py"""

from types import SimpleNamespace

from legion import LLM, Agent, tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def reply(content: str | None, reason: str, calls: list[object] | None = None) -> object:
    return SimpleNamespace(
        id="example",
        model="scripted-model",
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3, total_tokens=5),
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=calls), finish_reason=reason
            )
        ],
    )


class ScriptedClient:
    def __init__(self) -> None:
        call = SimpleNamespace(
            id="call-1",
            type="function",
            function=SimpleNamespace(name="add", arguments='{"a":17,"b":25}'),
        )
        self._replies = [reply(None, "tool_calls", [call]), reply("42", "stop")]
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: object) -> object:
        return self._replies.pop(0)


def main() -> None:
    agent = Agent(
        llm=LLM("scripted-model", client=ScriptedClient()),
        role="Calculator",
        goal="Answer arithmetic questions",
        tools=[add],
    )
    result = agent.run("What is 17 plus 25?")
    print(result.output)
    print([(step.response.finish_reason, len(step.tool_executions)) for step in result.steps])


if __name__ == "__main__":
    main()
