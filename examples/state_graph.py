"""Offline parity workflow: uv run python examples/state_graph.py"""

from typing import Literal, TypedDict

from legion import END, START, StateGraph


class State(TypedDict):
    number: int
    result: str


def classify(state: State) -> dict[str, str]:
    return {}


def even_handler(state: State) -> dict[str, str]:
    return {"result": "Even"}


def odd_handler(state: State) -> dict[str, str]:
    return {"result": "Odd"}


def answer(state: State) -> dict[str, str]:
    return {"result": f"{state['number']} is {state['result']}"}


def route(state: State) -> Literal["even", "odd"]:
    return "even" if state["number"] % 2 == 0 else "odd"


def main() -> None:
    builder = StateGraph(State)
    builder.add_node("classify", classify)
    builder.add_node("even_handler", even_handler)
    builder.add_node("odd_handler", odd_handler)
    builder.add_node("answer", answer)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route, {"even": "even_handler", "odd": "odd_handler"})
    builder.add_edge("even_handler", "answer")
    builder.add_edge("odd_handler", "answer")
    builder.add_edge("answer", END)
    graph = builder.compile()
    graph.graph()
    print(graph.invoke({"number": 10}))
    print(graph.invoke({"number": 7}))


if __name__ == "__main__":
    main()
