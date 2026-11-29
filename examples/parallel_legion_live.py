"""Live example: uv run --env-file .env python examples/parallel_legion_live.py."""

import os

from legion import LLM, Agent, ParallelLegion, Task


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in .env and use uv run --env-file .env.")

    llm = LLM(os.getenv("LEGION_MODEL", "gpt-6-luna"), max_tokens=1200, timeout=90)
    tasks = [
        Task(
            name="foundations",
            description="Explain embeddings and similarity search from existing knowledge.",
            expected_output="Three concise, accurate findings.",
            agent=Agent(
                llm=llm,
                role="Vector search researcher",
                goal="Explain vector search fundamentals accurately",
            ),
        ),
        Task(
            name="indexing",
            description="Explain how vector indexes speed up nearest-neighbor search.",
            expected_output="Three concise findings and one tradeoff.",
            agent=Agent(
                llm=llm,
                role="Index researcher",
                goal="Explain approximate nearest-neighbor indexing",
            ),
        ),
        Task(
            name="applications",
            description="Identify practical uses and limitations of vector databases.",
            expected_output="Two use cases and two limitations.",
            agent=Agent(
                llm=llm,
                role="Applications researcher",
                goal="Identify useful applications and caveats",
            ),
        ),
    ]
    merger = Agent(
        llm=llm,
        role="Technical explainer",
        goal="Combine independent findings into a clear explanation for beginners",
    )
    team = ParallelLegion(tasks=tasks, merger=merger, max_concurrency=3)
    result = team.run("Explain vector databases to a software engineer new to AI.")

    for item in result.task_results:
        print(f"\n=== {item.task_name} ===")
        print(f"Agent input:\n{item.input}")
        print(f"Agent output:\n{item.output}")

    print("\n=== merger ===")
    print(f"Agent input:\n{result.merger_result.messages[1].content}")
    print(f"Final merged output:\n{result.output}")


if __name__ == "__main__":
    main()
