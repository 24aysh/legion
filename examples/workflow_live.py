"""Live parity graph: uv run --env-file .env python examples/workflow_live.py 17."""

import os
import sys
from types import SimpleNamespace

from legion import (
    LLM,
    Agent,
    AgentError,
    Workflow,
    WorkflowEdge,
    WorkflowExecutionError,
    WorkflowNode,
    WorkflowNodeResult,
)


def parity_classifier(number: int) -> Agent:
    """Adapt deterministic parity logic to a v8.0 Agent workflow node."""
    parity = "even" if number % 2 == 0 else "odd"

    def create(**kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            id="local-parity",
            model="local-parity",
            status="completed",
            usage=None,
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text=parity)],
                )
            ],
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    return Agent(
        llm=LLM("local-parity", client=client),
        role="Integer classifier",
        goal="Return the supplied integer's parity",
    )


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: uv run --env-file .env python examples/workflow_live.py <integer>")
    try:
        number = int(sys.argv[1])
    except ValueError:
        raise SystemExit("The argument must be an integer.") from None
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in .env and use uv run --env-file .env.")

    llm = LLM(os.getenv("LEGION_MODEL", "gpt-6-luna"), timeout=90)
    classify = parity_classifier(number)
    even_handler = Agent(
        llm=llm,
        role="Even number handler",
        goal="Explain briefly why the supplied integer is even",
    )
    odd_handler = Agent(
        llm=llm,
        role="Odd number handler",
        goal="Explain briefly why the supplied integer is odd",
    )
    answer = Agent(
        llm=llm,
        role="Final answer writer",
        goal="Turn the active handler's finding into one clear sentence",
    )

    def route(item: WorkflowNodeResult, label: str) -> bool:
        return item.output == label

    workflow = Workflow(
        nodes=[
            WorkflowNode(name="classify", runner=classify),
            WorkflowNode(name="even_handler", runner=even_handler),
            WorkflowNode(name="odd_handler", runner=odd_handler),
            WorkflowNode(name="answer", runner=answer),
        ],
        edges=[
            WorkflowEdge(
                source="classify",
                target="even_handler",
                condition=lambda item: route(item, "even"),
                label="even",
            ),
            WorkflowEdge(
                source="classify",
                target="odd_handler",
                condition=lambda item: route(item, "odd"),
                label="odd",
            ),
            WorkflowEdge(source="even_handler", target="answer"),
            WorkflowEdge(source="odd_handler", target="answer"),
        ],
        output="answer",
    )

    print("Workflow graph:")
    workflow.graph()
    try:
        result = workflow.run(str(number))
    except WorkflowExecutionError as exc:
        cause = exc.__cause__
        if isinstance(cause, AgentError) and cause.response is not None:
            print(
                f"Node {exc.node_name!r} returned finish_reason="
                f"{cause.response.finish_reason!r} after "
                f"{cause.response.usage.completion_tokens} output tokens.",
                file=sys.stderr,
            )
        raise

    for name, node_result in result.node_results.items():
        print(f"\n{name}: {node_result.status}")
        if node_result.status == "completed":
            print(f"Input: {node_result.input}")
            print(f"Output: {node_result.output}")

    print(f"\nFinal answer: {result.output}")


if __name__ == "__main__":
    main()
