"""Live revisions: uv run --env-file .env python examples/evaluator_optimizer_live.py.

The critic may accept the first draft, in which case no revision is needed.
"""

import os
import sys
from collections.abc import Sequence
from difflib import unified_diff

from legion import LLM, Agent, EvaluatorOptimizer, OptimizationLimitError, OptimizationRound, Task


def show_rounds(rounds: Sequence[OptimizationRound]) -> None:
    previous_draft: str | None = None
    for item in rounds:
        print(f"\n=== Round {item.number} ===")
        print(f"Writer draft:\n{item.writer.output}")
        if previous_draft is not None:
            changes = list(
                unified_diff(
                    previous_draft.splitlines(),
                    item.writer.output.splitlines(),
                    fromfile="previous draft",
                    tofile=f"round {item.number} draft",
                    lineterm="",
                )
            )
            print("Changes from the previous draft:")
            for line in changes or ["(no text changes)"]:
                print(line)
        print(f"Critic decision: {'accept' if item.accepted else 'revise'}")
        print(f"Critic feedback: {item.feedback or '(none)'}")
        previous_draft = item.writer.output


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in .env and use uv run --env-file .env.")

    model = os.getenv("LEGION_MODEL", "gpt-6-luna")
    writer = Agent(
        llm=LLM(model, max_tokens=1200, timeout=90),
        role="General-purpose writer",
        goal="Answer the user's request clearly and improve the answer using specific feedback",
        persona="Stay on the requested topic. Use simple language and avoid unsupported claims.",
    )
    critic = Agent(
        llm=LLM(model, max_tokens=1200, timeout=90),
        role="Exacting evaluator",
        goal="Check that an answer addresses the user's request and meets the expected output",
        persona="Request specific revisions for missing, irrelevant, or unsupported content.",
    )
    optimizer = EvaluatorOptimizer(
        task=Task(
            description="Answer the original request directly and stay on its subject.",
            expected_output=(
                "An answer that satisfies the original request, follows any format or length "
                "the user asks for, adds relevant context when useful, "
                "and avoids unsupported claims."
            ),
            agent=writer,
        ),
        critic=critic,
        max_rounds=3,
    )

    question = (
        " ".join(sys.argv[1:]).strip()
        or "tell me something about indian mughal history and taj mahal"
    )
    print(f"Original request: {question}")
    try:
        result = optimizer.run(question)
    except OptimizationLimitError as error:
        show_rounds(error.partial_result.rounds)
        print(f"\nNo draft was accepted after {optimizer.max_rounds} rounds.")
        print(f"Last draft:\n{error.partial_result.output}")
        raise SystemExit(1) from error

    show_rounds(result.rounds)
    print(f"\n=== Accepted final output ===\n{result.output}")


if __name__ == "__main__":
    main()
