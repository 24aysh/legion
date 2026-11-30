"""Run a conditional workflow entirely offline; no API key or network is needed."""

from types import SimpleNamespace

from legion import LLM, Agent, Workflow, WorkflowEdge, WorkflowNode


def scripted_agent(role: str, answer: str) -> Agent:
    def create(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            id="offline",
            model="offline",
            status="completed",
            usage=SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text=answer)],
                )
            ],
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return Agent(llm=LLM("offline", client=client), role=role, goal="Answer the request")


def main() -> None:
    workflow = Workflow(
        nodes=[
            WorkflowNode(name="classify", runner=scripted_agent("Classifier", "billing")),
            WorkflowNode(name="billing", runner=scripted_agent("Billing", "Invoice checked")),
            WorkflowNode(name="technical", runner=scripted_agent("Technical", "System checked")),
            WorkflowNode(name="join", runner=scripted_agent("Merger", "Billing findings merged")),
            WorkflowNode(name="answer", runner=scripted_agent("Answerer", "Your invoice is ready")),
        ],
        edges=[
            WorkflowEdge(
                source="classify",
                target="billing",
                condition=lambda item: item.output == "billing",
                label="billing",
            ),
            WorkflowEdge(
                source="classify",
                target="technical",
                condition=lambda item: item.output == "technical",
                label="technical",
            ),
            WorkflowEdge(source="billing", target="join"),
            WorkflowEdge(source="technical", target="join"),
            WorkflowEdge(source="join", target="answer"),
        ],
        output="answer",
    )
    workflow.graph()
    result = workflow.run("Please check my invoice.")
    for name, node_result in result.node_results.items():
        print(f"{name}: {node_result.status}; output={node_result.output!r}")
    print(f"Final: {result.output}")


if __name__ == "__main__":
    main()
