"""Live graph: two calculator-agent calls update the same state in sequence.

Run manually:
    uv run --env-file .env python examples/state_graph_calculator_live.py

Expected state path: 10 -> 15 -> 22.
"""

import json
import os
from typing import TypedDict

from legion import END, LLM, START, Agent, StateGraph, tool


class CalculatorState(TypedDict):
    total: int
    first_increment: int
    second_increment: int


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def main() -> None:
    calculator = Agent(
        llm=LLM(os.getenv("LEGION_MODEL", "gpt-6-luna"), max_tokens=128),
        role="Calculator",
        goal="Use the add tool for every addition",
        tools=[add],
        max_tool_calls=1,
    )

    def calculate(state: CalculatorState, increment: int) -> int:
        result = calculator.run(
            f"The current total is {state['total']}. "
            f"Call add with a={state['total']} and b={increment} exactly once, "
            "then reply with the result."
        )
        calls = [call for step in result.steps for call in step.tool_executions]
        if len(calls) != 1 or calls[0].name != "add":
            raise RuntimeError("The calculator did not call add exactly once.")
        arguments = json.loads(calls[0].arguments)
        if arguments != {"a": state["total"], "b": increment}:
            raise RuntimeError(f"Unexpected calculator arguments: {arguments}")
        print("  tool call:", calls[0].name, arguments, "->", calls[0].output)
        return int(calls[0].output)

    def first(state: CalculatorState) -> dict[str, int]:
        print("First call reads state:", state)
        total = calculate(state, state["first_increment"])
        print("First call updates total:", total)
        return {"total": total}

    def second(state: CalculatorState) -> dict[str, int]:
        print("Second call reads updated state:", state)
        total = calculate(state, state["second_increment"])
        print("Second call updates total:", total)
        return {"total": total}

    builder = StateGraph(CalculatorState)
    builder.add_node("first", first).add_node("second", second)
    builder.add_edge(START, "first").add_edge("first", "second").add_edge("second", END)
    graph = builder.compile()

    initial: CalculatorState = {"total": 10, "first_increment": 5, "second_increment": 7}
    print("Initial state:", initial)
    print("Final state:", graph.invoke(initial))


if __name__ == "__main__":
    main()
