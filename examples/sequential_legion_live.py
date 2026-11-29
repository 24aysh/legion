"""Run with: uv run --env-file .env python examples/sequential_legion_live.py"""

import os

from legion import LLM, Agent, Legion, Task


def main() -> None:
    model = os.getenv("LEGION_MODEL", "gpt-6-luna")
    llm = LLM(model, max_tokens=1200, timeout=60)

    researcher = Agent(
        llm=llm,
        role="Technical researcher",
        goal="Identify accurate foundational facts about a technical topic",
        persona="Distinguish established concepts from claims that would require current sources.",
    )
    explainer = Agent(
        llm=llm,
        role="Technical explainer",
        goal="Turn research findings into a clear explanation for a curious beginner",
        persona="Use concrete examples and define jargon briefly.",
    )

    legion = Legion(
        tasks=[
            Task(
                name="research",
                description=(
                    "Research the topic using your existing knowledge. Cover embeddings, "
                    "similarity search, indexes, common use cases, and limitations. "
                    "Do not invent citations or claim to have browsed the web."
                ),
                expected_output="A concise, factual set of findings with important caveats.",
                agent=researcher,
            ),
            Task(
                name="explain",
                description=(
                    "Write an accessible explanation of the topic using the research "
                    "findings from the previous task."
                ),
                expected_output=(
                    "A short explanation with one intuitive example, practical uses, "
                    "and a limitation."
                ),
                agent=explainer,
            ),
        ]
    )

    result = legion.run("Explain vector databases.")
    for task_result in result.task_results:
        print(f"\n{task_result.task_name.upper()}\n{task_result.output}")
    print(f"\nFinal explanation:\n{result.output}")
    print(f"\nTotal model tokens: {result.usage.total_tokens}")


if __name__ == "__main__":
    main()
