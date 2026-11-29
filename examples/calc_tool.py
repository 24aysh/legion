"""Run with: uv run --env-file .env python examples/calc_tool.py"""

import os

from legion import LLM, Agent, tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def main() -> None:
    agent = Agent(
        llm=LLM(os.getenv("LEGION_MODEL", "gpt-6-luna"), max_tokens=128, timeout=30),
        role="Calculator",
        goal="Answer arithmetic questions",
        tools=[add],
    )
    result = agent.run("What is 17 plus 25?")
    print(result.output)
    print([(step.response.finish_reason, len(step.tool_executions)) for step in result.steps])


if __name__ == "__main__":
    main()
