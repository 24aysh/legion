"""Offline checkpoint demonstration: uv run python examples/reliability.py."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

from legion import END, START, SQLiteCheckpointer, StateGraph, StateGraphExecutionError


class State(TypedDict):
    count: int


def main() -> None:
    fail_once = True

    def first(state: State) -> dict[str, int]:
        return {"count": state["count"] + 1}

    def second(state: State) -> dict[str, int]:
        nonlocal fail_once
        if fail_once:
            fail_once = False
            raise RuntimeError("Simulated interruption")
        return {"count": state["count"] + 1}

    with TemporaryDirectory() as directory:
        store = SQLiteCheckpointer(Path(directory) / "runs.db")
        builder = StateGraph(State)
        builder.add_node("first", first).add_node("second", second)
        builder.add_edge(START, "first").add_edge("first", "second").add_edge("second", END)
        graph = builder.compile(checkpointer=store, version="demo-1")

        try:
            graph.invoke({"count": 0}, execution_id="example")
        except StateGraphExecutionError:
            checkpoint = store.get("example")
            assert checkpoint is not None
            print("Last durable state:", checkpoint.state, "sequence:", checkpoint.sequence)
        print("Resumed result:", graph.resume("example"))


if __name__ == "__main__":
    main()
