"""See how SQLite saves an updated number for the next live agent call.

Run from the project root:
    uv run --env-file .env python examples/sqlite_checkpoint_live.py start --number 2
    uv run python examples/sqlite_checkpoint_live.py inspect
    uv run --env-file .env python examples/sqlite_checkpoint_live.py resume

The expected state path is 2 (even) -> 3 (odd) -> 4 (even).
Start and resume each call OpenAI; inspect only reads SQLite.
Use a new --execution-id for another run.
The SQL inspection is educational; applications should use SQLiteCheckpointer.get().
"""

import argparse
import json
import os
import sqlite3
from pathlib import Path
from typing import TypedDict

from legion import (
    END,
    LLM,
    START,
    Agent,
    SQLiteCheckpointer,
    StateGraph,
    StateGraphExecutionError,
    tool,
)


class State(TypedDict):
    number: int


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def show_database(path: Path, execution_id: str) -> None:
    if not path.is_file():
        raise SystemExit(f"No checkpoint database at {path}")
    with sqlite3.connect(path) as connection:
        row = connection.execute(
            "SELECT sequence, status, state, cursor FROM legion_checkpoints WHERE execution_id = ?",
            (execution_id,),
        ).fetchone()
    if row is None:
        raise SystemExit(f"No checkpoint for execution ID {execution_id!r}")
    sequence, status, state_json, cursor_json = row
    cursor = json.loads(cursor_json)
    print(f"SQLite file: {path.resolve()}")
    print(f"Sequence: {sequence}; status: {status}")
    saved_state = json.loads(state_json)
    print("Saved state:", json.dumps(saved_state, indent=2))
    print("Saved number is:", "even" if saved_state["number"] % 2 == 0 else "odd")
    print("Completed nodes:", cursor["completed"])
    print("Ready nodes:", cursor["ready"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "inspect", "resume"))
    parser.add_argument("--number", type=int, default=2)
    parser.add_argument("--db", type=Path, default=Path(".legion-sqlite-checkpoint-live.db"))
    parser.add_argument("--execution-id", default="parity-demo")
    args = parser.parse_args()

    if args.action == "inspect":
        show_database(args.db, args.execution_id)
        return
    if args.action == "start" and args.number % 2 != 0:
        parser.error("--number must be even for the first step")

    store = SQLiteCheckpointer(args.db)
    calculator = Agent(
        llm=LLM(os.getenv("LEGION_MODEL", "gpt-6-luna"), max_tokens=128),
        role="Calculator",
        goal="Use the add tool to update numbers and give the requested greeting",
        tools=[add],
        max_tool_calls=1,
    )

    def greet_and_add(state: State, greeting: str) -> int:
        number = state["number"]
        result = calculator.run(
            f"The saved number is {number}. Call add(a={number}, b=1) exactly once. "
            f"Then reply with exactly '{greeting}' and nothing else."
        )
        calls = [call for step in result.steps for call in step.tool_executions]
        if len(calls) != 1 or calls[0].name != "add":
            raise RuntimeError("The calculator did not call add exactly once.")
        if json.loads(calls[0].arguments) != {"a": number, "b": 1}:
            raise RuntimeError("The calculator used unexpected arguments.")
        updated = int(calls[0].output)
        if (
            updated != number + 1
            or result.output.strip().rstrip(".!").casefold() != greeting.casefold()
        ):
            raise RuntimeError("The calculator returned an unexpected result.")
        print(result.output)
        print(f"Calculator tool: {number} + 1 = {updated}")
        return updated

    def even_step(state: State) -> dict[str, int]:
        print("even_step reads:", state)
        if state["number"] % 2 != 0:
            raise ValueError("Expected an even number.")
        return {"number": greet_and_add(state, "Good morning")}

    def odd_step(state: State) -> dict[str, int]:
        if args.action == "start":
            print("odd_step: intentionally stopping so the saved odd state can be inspected")
            raise InterruptedError("Demonstration pause")
        print("odd_step reads the state restored from SQLite:", state)
        if state["number"] % 2 != 1:
            raise ValueError("Expected an odd number.")
        return {"number": greet_and_add(state, "Good night")}

    builder = StateGraph(State)
    builder.add_node("even_step", even_step).add_node("odd_step", odd_step)
    builder.add_edge(START, "even_step").add_edge("even_step", "odd_step")
    builder.add_edge("odd_step", END)
    graph = builder.compile(checkpointer=store, version="parity-demo-v1")

    if args.action == "start":
        try:
            graph.invoke({"number": args.number}, execution_id=args.execution_id)
        except StateGraphExecutionError as error:
            if not isinstance(error.__cause__, InterruptedError):
                raise
            show_database(args.db, args.execution_id)
            print("Run 'inspect', then 'resume' to continue in a new process.")
    else:
        print("Before resume:")
        show_database(args.db, args.execution_id)
        result = graph.resume(args.execution_id)
        print("After resume:")
        show_database(args.db, args.execution_id)
        print("Final number:", result["number"])


if __name__ == "__main__":
    main()
