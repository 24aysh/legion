"""Run with: uv run --env-file .env python examples/completion.py"""

import os

from legion import LLM, Message


def main() -> None:
    llm = LLM(os.getenv("LEGION_MODEL", "gpt-6-luna"), max_tokens=128, timeout=30)
    result = llm.complete([Message(role="user", content="Say hi.")])
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
