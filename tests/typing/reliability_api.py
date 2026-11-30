"""Static use of the v9.0 public reliability API."""

from pathlib import Path
from typing import TypedDict

from legion import (
    END,
    LLM,
    START,
    RetryPolicy,
    SQLiteCheckpointer,
    StateGraph,
)


class State(TypedDict):
    value: int


policy = RetryPolicy(max_attempts=2)
llm = LLM("m", api_key="local-test", retry=policy)
assert llm.retry == policy
builder = StateGraph(State)
builder.add_node("node", lambda state: {"value": state["value"] + 1})
builder.add_edge(START, "node").add_edge("node", END)
store = SQLiteCheckpointer(Path("run.db"))
graph = builder.compile(checkpointer=store, version="v1")
result: State = graph.invoke({"value": 1}, execution_id="id")
snapshot = store.get("id")
assert snapshot is not None
assert snapshot.state == result
