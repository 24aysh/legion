"""Run an offline manager, researcher and writer: uv run python examples/hierarchical_legion.py"""

from copy import deepcopy
from types import SimpleNamespace

from legion import LLM, Agent, HierarchicalLegion, HierarchicalTask


class Output(SimpleNamespace):
    def model_dump(self, **_options: object) -> dict[str, object]:
        return deepcopy(self.wire)


class ScriptedResponses:
    def __init__(self, *answers: str) -> None:
        self.answers = iter(answers)

    def create(self, **_request: object) -> SimpleNamespace:
        text = next(self.answers)
        wire = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }
        return SimpleNamespace(
            id="offline-demo",
            model="demo-model",
            status="completed",
            usage=None,
            output=[
                Output(
                    type="message",
                    role="assistant",
                    content=[SimpleNamespace(type="output_text", text=text)],
                    wire=wire,
                )
            ],
        )


def make_agent(role: str, goal: str, *answers: str) -> Agent:
    client = SimpleNamespace(responses=ScriptedResponses(*answers))
    return Agent(llm=LLM("demo-model", client=client), role=role, goal=goal)


def main() -> None:
    manager = make_agent(
        "Manager",
        "Assign and review the report",
        '{"action":"assign","task":"research","worker":"researcher",'
        '"instruction":"List foundational facts about vector databases."}',
        '{"action":"accept"}',
        '{"action":"assign","task":"write","worker":"writer",'
        '"instruction":"Write a concise report from the accepted research."}',
        '{"action":"accept"}',
    )
    researcher = make_agent(
        "Researcher",
        "Find useful facts",
        "Vector databases store embeddings and use indexes for similarity search.",
    )
    writer = make_agent(
        "Writer",
        "Explain technical topics clearly",
        "Vector databases store numerical representations of data called embeddings. "
        "They help find items with similar meaning, such as related documents, "
        "but search quality depends on the embedding model.",
    )
    team = HierarchicalLegion(
        tasks=[
            HierarchicalTask(
                name="research",
                description="Research vector databases",
                expected_output="Key facts and limitations",
            ),
            HierarchicalTask(
                name="write",
                description="Write a short report",
                expected_output="A clear paragraph with a limitation",
            ),
        ],
        manager=manager,
        workers={"researcher": researcher, "writer": writer},
    )
    result = team.run("Explain vector databases")
    for item in result.task_results:
        print(f"{item.task_name} ({item.worker_name}): {item.output}")
    print(f"Final report: {result.output}")


if __name__ == "__main__":
    main()
