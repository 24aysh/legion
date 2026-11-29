"""Run offline with: uv run python examples/tool_agent.py"""

from types import SimpleNamespace

from legion import LLM, Agent, tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def reply(content: str | None, calls: list[object] | None = None) -> object:
    output = list(calls or [])
    if content is not None:
        output.append(
            SimpleNamespace(
                type="message", content=[SimpleNamespace(type="output_text", text=content)]
            )
        )
    return SimpleNamespace(
        id="example",
        model="scripted-model",
        status="completed",
        usage=SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
        output=output,
    )


class ScriptedClient:
    def __init__(self) -> None:
        call = SimpleNamespace(
            type="function_call",
            call_id="call-1",
            name="add",
            arguments='{"a":17,"b":25}',
        )
        self._replies = [reply(None, [call]), reply("42")]
        self.responses = SimpleNamespace(create=self.create)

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
