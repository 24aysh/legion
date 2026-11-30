"""W16: the workflow's published types are usable under strict mypy."""

from collections.abc import Mapping

from legion import (
    Agent,
    Runner,
    RunResult,
    Workflow,
    WorkflowConditionError,
    WorkflowEdge,
    WorkflowExecutionError,
    WorkflowNode,
    WorkflowNodeResult,
    WorkflowPartialResult,
    WorkflowResult,
)


def build(agent: Agent) -> Workflow:
    runner: Runner = agent
    node = WorkflowNode(name="answer", runner=runner)
    return Workflow(nodes=[node], edges=[], output="answer", max_concurrency=1)


def conditional(agent: Agent) -> Workflow:
    first = WorkflowNode(name="first", runner=agent)
    second = WorkflowNode(name="second", runner=agent)

    def predicate(result: WorkflowNodeResult) -> bool:
        return result.output == "go"

    return Workflow(
        nodes=[first, second],
        edges=[WorkflowEdge(source="first", target="second", condition=predicate, label="go")],
        output="second",
    )


def inspect(result: WorkflowResult, error: WorkflowExecutionError) -> None:
    nodes: Mapping[str, WorkflowNodeResult] = result.node_results
    inner: RunResult | None = nodes["answer"].result
    partial: WorkflowPartialResult = error.partial_result
    output: str = result.output
    del inner, partial, output


def inspect_condition(error: WorkflowConditionError) -> str:
    return error.source + error.target
