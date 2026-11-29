"""Run with: uv run --env-file .env python examples/sequential_single_agent_live.py"""

import os

from legion import LLM, Agent, Legion, Task


def main() -> None:
    worker = Agent(
        llm=LLM(os.getenv("LEGION_MODEL", "gpt-6-luna"), max_tokens=1200, timeout=60),
        role="Technical researcher and writer",
        goal="Find reliable foundational facts and explain them clearly",
        persona="Be precise, concise, and honest about uncertainty.",
    )

    workflow = Legion(
        tasks=[
            Task(
                name="research",
                description=(
                    "Research vector databases using your existing knowledge. Cover "
                    "embeddings, similarity search, indexes, common uses, and limitations. "
                    "Do not invent citations or claim to have browsed the web."
                ),
                expected_output="A short list of accurate findings and caveats.",
                agent=worker,
            ),
            Task(
                name="summarize",
                description=(
                    "Summarize the research findings for a beginner. Explain what a vector "
                    "database is, when it helps, and one important limitation."
                ),
                expected_output="One clear paragraph with a concrete example.",
                agent=worker,
            ),
        ]
    )

    result = workflow.run("Explain vector databases.")
    for task_result in result.task_results:
        print(f"\n{task_result.task_name.upper()}\n{task_result.output}")
    print(f"\nFinal summary:\n{result.output}")
    print(f"\nTotal model tokens: {result.usage.total_tokens}")


if __name__ == "__main__":
    main()
