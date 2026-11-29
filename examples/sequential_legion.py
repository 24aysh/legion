"""Run an offline two-agent handoff: uv run python examples/sequential_legion.py"""

from copy import deepcopy
from types import SimpleNamespace

from legion import LLM, Agent, Legion, Task


class Output(SimpleNamespace):
    def model_dump(self, **_options: object) -> dict[str, object]:
        return deepcopy(self.wire)


class ScriptedResponses:
    def __init__(self, answer: str) -> None:
        self.answer = answer

    def create(self, **_request: object) -> SimpleNamespace:
        wire = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": self.answer}],
        }
        output = Output(
            type="message",
            content=[SimpleNamespace(type="output_text", text=self.answer)],
            wire=wire,
        )
        return SimpleNamespace(
            id="offline-example",
            model="demo-model",
            status="completed",
            usage=None,
            output=[output],
        )


def main() -> None:
    researcher = Agent(
        llm=LLM(
            "demo-model",
            client=SimpleNamespace(
                responses=ScriptedResponses(
                    "Vectors represent meaning; indexes find similar vectors."
                )
            ),
        ),
        role="Researcher",
        goal="Identify useful facts",
    )
    writer = Agent(
        llm=LLM(
            "demo-model",
            client=SimpleNamespace(
                responses=ScriptedResponses(
                    "Vector databases store embeddings and support similarity search."
                )
            ),
        ),
        role="Writer",
        goal="Write a concise explanation",
    )
    workflow = Legion(
        tasks=[
            Task(
                name="research",
                description="Research the request",
                expected_output="Key facts",
                agent=researcher,
            ),
            Task(
                name="write",
                description="Explain the findings",
                expected_output="One sentence",
                agent=writer,
            ),
        ]
    )
    result = workflow.run("Explain vector databases")
    for item in result.task_results:
        print(f"{item.task_name}: {item.output}")
    print(f"Final: {result.output}")


if __name__ == "__main__":
    main()
