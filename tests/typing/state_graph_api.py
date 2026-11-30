"""S21: public StateGraph typing under strict mypy."""

from typing import TypedDict

from legion import END, START, CompiledStateGraph, StateGraph, StateGraphExecutionError


class State(TypedDict):
    number: int
    result: str


def build() -> CompiledStateGraph[State]:
    builder = StateGraph(State)
    builder.add_node("first", lambda state: {"result": str(state["number"])})
    builder.add_edge(START, "first").add_edge("first", END)
    return builder.compile()


def invoke(graph: CompiledStateGraph[State]) -> State:
    return graph.invoke({"number": 1})


def inspect_error(error: StateGraphExecutionError) -> tuple[str | None, tuple[str, ...]]:
    return error.node_name, error.completed_nodes
