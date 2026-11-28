"""Run with: uv run --env-file .env python examples/agent.py"""

import os

from legion import LLM, Agent


def main() -> None:
    agent = Agent(
        llm=LLM(os.getenv("LEGION_MODEL", "gpt-4o-mini"), max_tokens=80, timeout=30),
        role="Research analyst",
        goal="Explain technical subjects clearly",
        persona="Be concise and direct",
    )
    result = agent.run("Explain vector databases in two sentences.")
    print(result.output)


if __name__ == "__main__":
    main()
