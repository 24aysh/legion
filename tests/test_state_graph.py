"""S1–S20: offline state graph acceptance checks."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, TypedDict

import pytest
from typing_extensions import NotRequired

import legion
from legion import (
    END,
    START,
    CompiledStateGraph,
    StateGraph,
    StateGraphConfigurationError,
    StateGraphConflictError,
    StateGraphExecutionError,
    StateGraphInputError,
)


class State(TypedDict):
    number: int
    result: str


class OptionalState(TypedDict):
    number: int
    result: NotRequired[str]
    values: NotRequired[list[int]]


class Nested(TypedDict):
    count: int


class NestedState(TypedDict):
    items: list[Nested]


def graph_one(fn: Any, schema: Any = State) -> CompiledStateGraph[Any]:
    builder = StateGraph(schema)
    builder.add_node("one", fn).add_edge(START, "one").add_edge("one", END)
    return builder.compile()


def test_S1_parity_and_join() -> None:
    calls: list[str] = []
    builder = StateGraph(State)
    builder.add_node("classify", lambda state: {})

    def even(state: State) -> dict[str, str]:
        calls.append("even")
        return {"result": "Even"}

    def odd(state: State) -> dict[str, str]:
        calls.append("odd")
        return {"result": "Odd"}

    def answer(state: State) -> dict[str, str]:
        calls.append("answer")
        return {"result": f"{state['number']} is {state['result']}"}

    builder.add_node("even", even).add_node("odd", odd).add_node("answer", answer)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        lambda state: "even" if state["number"] % 2 == 0 else "odd",
        {"even": "even", "odd": "odd"},
    )
    builder.add_edge("even", "answer").add_edge("odd", "answer")
    builder.add_edge("answer", END)
    graph = builder.compile()
    assert graph.invoke({"number": 10}) == {"number": 10, "result": "10 is Even"}
    assert calls == ["even", "answer"]
    calls.clear()
    assert graph.invoke({"number": 7}) == {"number": 7, "result": "7 is Odd"}
    assert calls == ["odd", "answer"]


def test_S2_exports_and_removed_names() -> None:
    for name in ("StateGraph", "CompiledStateGraph", "START", "END", "StateGraphConflictError"):
        assert getattr(legion, name)
    for name in ("Workflow", "WorkflowNode", "WorkflowEdge", "Runner", "RunResult"):
        assert not hasattr(legion, name)


def test_S3_snapshot_and_builder_chaining() -> None:
    builder = StateGraph(OptionalState)
    assert builder.add_node("one", lambda state: {"result": "first"}) is builder
    builder.add_edge(START, "one").add_edge("one", END)
    compiled = builder.compile()
    builder.add_node("later", lambda state: {})
    assert compiled.invoke({"number": 1}) == {"number": 1, "result": "first"}


@pytest.mark.parametrize(
    "setup",
    [
        lambda b: b.add_node("bad space", lambda s: {}),
        lambda b: b.add_node("one", lambda s: {}),
        lambda b: b.add_node("bad", lambda: {}),
        lambda b: b.add_node("bad", lambda s, x: {}),
        lambda b: b.add_edge("one", "missing"),
        lambda b: b.add_edge("one", "one"),
        lambda b: b.add_edge("one", END),
        lambda b: b.add_edge("one", START),
    ],
)
def test_S4_invalid_construction(setup: Any) -> None:
    builder = StateGraph(OptionalState)
    builder.add_node("one", lambda s: {})
    builder.add_edge(START, "one").add_edge("one", END)
    with pytest.raises(StateGraphConfigurationError):
        setup(builder)
        builder.compile()


def test_S4_cycles_unreachable_and_mixed_exits() -> None:
    builder = StateGraph(OptionalState)
    builder.add_node("a", lambda s: {}).add_node("b", lambda s: {})
    builder.add_edge(START, "a").add_edge("a", "b").add_edge("b", "a")
    builder.add_edge("b", END)
    with pytest.raises(StateGraphConfigurationError):
        builder.compile()
    builder = StateGraph(OptionalState)
    builder.add_node("a", lambda s: {}).add_node("b", lambda s: {})
    builder.add_edge(START, "a").add_edge("a", END).add_edge("b", END)
    with pytest.raises(StateGraphConfigurationError):
        builder.compile()
    builder = StateGraph(OptionalState)
    builder.add_node("a", lambda s: {}).add_node("b", lambda s: {})
    builder.add_edge(START, "a").add_edge("a", END)
    builder.add_conditional_edges("a", lambda s: "b", {"b": "b"})
    builder.add_edge("b", END)
    with pytest.raises(StateGraphConfigurationError):
        builder.compile()


def test_S5_initial_and_final_state_validation() -> None:
    calls = 0

    def fn(state: State) -> dict[str, str]:
        nonlocal calls
        calls += 1
        return {}

    graph = graph_one(fn)
    for bad in ({"number": True}, {"number": "5"}, {"number": 1, "unknown": 4}):
        with pytest.raises(StateGraphInputError):
            graph.invoke(bad)
    assert calls == 0
    with pytest.raises(StateGraphExecutionError, match="output") as caught:
        graph.invoke({"number": 1})
    assert caught.value.phase == "output"
    assert graph_one(lambda s: {}, OptionalState).invoke({"number": 2}) == {"number": 2}


def test_S5_nested_typed_dict_validation() -> None:
    graph = graph_one(lambda s: {}, NestedState)
    assert graph.invoke({"items": [{"count": 2}]}) == {"items": [{"count": 2}]}
    with pytest.raises(StateGraphInputError):
        graph.invoke({"items": [{"count": "2"}]})
    with pytest.raises(StateGraphInputError):
        graph.invoke({"items": [{"count": 2, "unknown": "bad"}]})


@pytest.mark.parametrize("value", [None, 4, {"missing": 1}, {4: "bad"}, {"number": True}])
def test_S6_invalid_updates(value: Any) -> None:
    graph = graph_one(lambda state: value, OptionalState)
    with pytest.raises(StateGraphExecutionError) as caught:
        graph.invoke({"number": 1})
    assert caught.value.phase == "update"
    assert caught.value.partial_state == {"number": 1}


def test_S7_isolated_inputs_and_outputs() -> None:
    returned = [2]
    original = {"number": 1, "values": [1]}

    def fn(state: OptionalState) -> dict[str, Any]:
        state["values"].append(99)
        return {"values": returned}

    graph = graph_one(fn, OptionalState)
    result = graph.invoke(original)
    returned.append(3)
    assert result == {"number": 1, "values": [2]}
    assert original == {"number": 1, "values": [1]}


def test_S8_route_post_step_and_failures() -> None:
    seen: list[int] = []
    builder = StateGraph(OptionalState)
    builder.add_node("first", lambda s: {"number": 2})
    builder.add_node("second", lambda s: {"result": "yes"})
    builder.add_edge(START, "first")

    def route(state: OptionalState) -> str:
        seen.append(state["number"])
        return "yes"

    builder.add_conditional_edges("first", route, {"yes": "second"})
    builder.add_edge("second", END)
    assert builder.compile().invoke({"number": 1})["result"] == "yes"
    assert seen == [2]
    for bad in (lambda s: "missing", lambda s: 4):
        other = StateGraph(OptionalState)
        other.add_node("first", lambda s: {}).add_edge(START, "first")
        other.add_conditional_edges("first", bad, {"yes": END})
        with pytest.raises(StateGraphExecutionError) as caught:
            other.compile().invoke({"number": 1})
        assert caught.value.phase == "route"


def test_S10_S11_superstep_reads_and_conflicts() -> None:
    reads: list[int] = []
    builder = StateGraph(OptionalState, max_concurrency=1)
    builder.add_node("root", lambda s: {})
    builder.add_node("left", lambda s: reads.append(s["number"]) or {"number": 2})
    builder.add_node("right", lambda s: reads.append(s["number"]) or {"result": "ok"})
    builder.add_edge(START, "root").add_edge("root", "left").add_edge("root", "right")
    builder.add_edge("left", END).add_edge("right", END)
    assert builder.compile().invoke({"number": 1}) == {"number": 2, "result": "ok"}
    assert reads == [1, 1]
    conflict = StateGraph(OptionalState)
    conflict.add_node("root", lambda s: {})
    conflict.add_node("left", lambda s: {"number": 2})
    conflict.add_node("right", lambda s: {"number": 2})
    conflict.add_edge(START, "root").add_edge("root", "left").add_edge("root", "right")
    conflict.add_edge("left", END).add_edge("right", END)
    with pytest.raises(StateGraphConflictError) as caught:
        conflict.compile().invoke({"number": 1})
    assert caught.value.key == "number"
    assert caught.value.writers == ("left", "right")
    assert caught.value.partial_state == {"number": 1}


def test_S12_bounded_sync_admission() -> None:
    gate = threading.Barrier(2, timeout=2)
    active = 0
    peak = 0
    lock = threading.Lock()

    def member(state: OptionalState) -> dict[str, Any]:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
        gate.wait()
        with lock:
            active -= 1
        return {}

    builder = StateGraph(OptionalState, max_concurrency=2)
    builder.add_node("root", lambda s: {})
    builder.add_edge(START, "root")
    for index in range(4):
        name = f"n{index}"
        builder.add_node(name, member).add_edge("root", name).add_edge(name, END)
    assert builder.compile().invoke({"number": 1}) == {"number": 1}
    assert peak == 2


@pytest.mark.asyncio
async def test_S12_bounded_async_admission() -> None:
    started = 0
    peak = 0
    active = 0
    release = asyncio.Event()
    first_pair = asyncio.Event()

    async def member(state: OptionalState) -> dict[str, Any]:
        nonlocal started, peak, active
        started += 1
        active += 1
        peak = max(active, peak)
        if started == 2:
            first_pair.set()
        await release.wait()
        active -= 1
        return {}

    builder = StateGraph(OptionalState, max_concurrency=2)
    builder.add_node("root", lambda s: {})
    builder.add_edge(START, "root")
    for index in range(4):
        name = f"n{index}"
        builder.add_node(name, member).add_edge("root", name).add_edge(name, END)
    task = asyncio.create_task(builder.compile().ainvoke({"number": 1}))
    await asyncio.wait_for(first_pair.wait(), 2)
    assert started == 2 and peak == 2
    release.set()
    assert await task == {"number": 1}
    assert started == 4 and peak == 2


@pytest.mark.asyncio
async def test_S13_async_nodes_and_sync_bridge() -> None:
    main_thread = threading.get_ident()
    threads: list[int] = []
    builder = StateGraph(OptionalState)

    def sync(state: OptionalState) -> dict[str, int]:
        threads.append(threading.get_ident())
        return {"number": 2}

    async def async_node(state: OptionalState) -> dict[str, str]:
        await asyncio.sleep(0)
        return {"result": "ok"}

    builder.add_node("sync", sync).add_node("async_node", async_node)
    builder.add_edge(START, "sync").add_edge("sync", "async_node")
    builder.add_edge("async_node", END)
    graph = builder.compile()
    with pytest.raises(StateGraphConfigurationError):
        graph.invoke({"number": 1})
    assert await graph.ainvoke({"number": 1}) == {"number": 2, "result": "ok"}
    assert threads[0] != main_thread
    pure = graph_one(lambda s: {"result": "ok"}, OptionalState)
    assert pure.invoke({"number": 1})["result"] == "ok"


def test_S14_node_failure_partial_and_cause() -> None:
    boom = ValueError("secret exception text")
    builder = StateGraph(OptionalState)
    builder.add_node("first", lambda s: {"number": 2})

    def fail(state: OptionalState) -> dict[str, Any]:
        raise boom

    builder.add_node("fail", fail)
    builder.add_edge(START, "first").add_edge("first", "fail").add_edge("fail", END)
    with pytest.raises(StateGraphExecutionError) as caught:
        builder.compile().invoke({"number": 1})
    assert caught.value.phase == "node"
    assert caught.value.node_name == "fail"
    assert caught.value.__cause__ is boom
    assert caught.value.partial_state == {"number": 2}
    assert caught.value.completed_nodes == ("first",)
    assert "secret exception text" not in str(caught.value)


@pytest.mark.asyncio
async def test_S15_cancellation_cleans_up() -> None:
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow(state: OptionalState) -> dict[str, Any]:
        entered.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    graph = graph_one(slow, OptionalState)
    task = asyncio.create_task(graph.ainvoke({"number": 1}))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()


def test_S16_independent_invocations() -> None:
    graph = graph_one(lambda s: {"result": str(s["number"])})
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(graph.invoke, {"number": n}) for n in (1, 2)]
    assert [f.result()["result"] for f in futures] == ["1", "2"]


def test_S17_agent_inside_function_node() -> None:
    raw = SimpleNamespace(
        id="graph-agent",
        model="fake",
        status="completed",
        usage=None,
        output=[
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text="explained")],
            )
        ],
    )
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: raw))
    agent = legion.Agent(llm=legion.LLM("fake", client=client), role="Explainer", goal="Explain")

    def explain(state: OptionalState) -> dict[str, str]:
        return {"result": agent.run(str(state["number"])).output}

    graph = graph_one(explain, OptionalState)
    assert graph.invoke({"number": 17}) == {"number": 17, "result": "explained"}


def test_S18_mermaid_does_not_execute(capsys: Any) -> None:
    called = 0

    def fn(state: OptionalState) -> dict[str, Any]:
        nonlocal called
        called += 1
        return {}

    graph = graph_one(fn, OptionalState)
    expected = "\n".join(
        (
            "flowchart TD",
            '    legion_start(["START"])',
            '    n0["one"]',
            '    legion_end(["END"])',
            "    legion_start --> n0",
            "    n0 --> legion_end",
        )
    )
    assert graph.graph() == expected
    assert capsys.readouterr().out == expected + "\n"
    assert called == 0


def test_S19_no_values_in_repr_or_logs(caplog: Any) -> None:
    marker = "private-state-value"
    graph = graph_one(lambda s: {"result": marker})
    with caplog.at_level("DEBUG", logger="legion"):
        assert graph.invoke({"number": 1})["result"] == marker
    assert marker not in repr(graph)
    assert marker not in caplog.text
