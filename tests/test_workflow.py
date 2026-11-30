"""W1–W15: public workflow behavior, using only injected offline clients."""

import asyncio
import logging
import threading
from dataclasses import FrozenInstanceError

import pytest
from conftest import FakeAsyncClient, FakeClient, response

from legion import (
    LLM,
    Agent,
    OrchestrationInputError,
    Workflow,
    WorkflowConditionError,
    WorkflowConfigurationError,
    WorkflowEdge,
    WorkflowExecutionError,
    WorkflowNode,
    WorkflowNoPathError,
)


def agent(text="hello", *, client=None, async_client=None):
    sync = client or FakeClient(response(choices=[_choice(text)]))
    async_ = async_client or FakeAsyncClient(response(choices=[_choice(text)]))
    return (
        Agent(llm=LLM("fake", client=sync, async_client=async_), role="Test", goal="Reply"),
        sync,
        async_,
    )


def _choice(text):
    from types import SimpleNamespace

    return SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")


def node(name, text="hello"):
    runner, sync, async_ = agent(text)
    return WorkflowNode(name=name, runner=runner), sync, async_


def test_W1_configuration_validation_and_read_only():
    a, _, _ = node("a")
    b, _, _ = node("b")
    edges = [WorkflowEdge(source="a", target="b")]
    source = [a, b]
    graph = Workflow(nodes=source, edges=edges, output="b")
    source.clear()
    edges.clear()
    assert graph.nodes == (a, b) and len(graph.edges) == 1
    with pytest.raises((AttributeError, FrozenInstanceError)):
        a.name = "changed"
    with pytest.raises((AttributeError, FrozenInstanceError)):
        graph.edges[0].label = "changed"
    with pytest.raises(AttributeError):
        graph.output = "a"
    for bad in ("", "1bad", "bad space", "x" * 65):
        with pytest.raises(WorkflowConfigurationError):
            WorkflowNode(name=bad, runner=a.runner)
    with pytest.raises(WorkflowConfigurationError):
        WorkflowNode(name="valid", runner=object())
    for invalid_nodes in ([], "ab", [a, a], [a, WorkflowNode(name="a", runner=b.runner)]):
        with pytest.raises(WorkflowConfigurationError):
            Workflow(nodes=invalid_nodes, edges=[], output="a")
    for invalid_edges in (
        [WorkflowEdge(source="a", target="missing")],
        [WorkflowEdge(source="a", target="a")],
        [WorkflowEdge(source="a", target="b"), WorkflowEdge(source="a", target="b")],
    ):
        with pytest.raises(WorkflowConfigurationError):
            Workflow(nodes=[a, b], edges=invalid_edges, output="b")
    for kwargs in (
        dict(source="a", target="b", condition=True, label="yes"),
        dict(source="a", target="b", condition=lambda _: True),
        dict(source="a", target="b", label="yes"),
        dict(source="a", target="b", condition=lambda _: True, label="bad space"),
    ):
        with pytest.raises(WorkflowConfigurationError):
            WorkflowEdge(**kwargs)

    async def predicate(_):
        return True

    with pytest.raises(WorkflowConfigurationError):
        WorkflowEdge(source="a", target="b", condition=predicate, label="yes")

    class AsyncPredicate:
        async def __call__(self, _):
            return True

    with pytest.raises(WorkflowConfigurationError):
        WorkflowEdge(source="a", target="b", condition=AsyncPredicate(), label="yes")
    c, _, _ = node("c")
    with pytest.raises(WorkflowConfigurationError):
        Workflow(
            nodes=[a, b, c],
            edges=[
                WorkflowEdge(source="a", target="b", condition=lambda _: True, label="yes"),
                WorkflowEdge(source="a", target="c", condition=lambda _: True, label="yes"),
                WorkflowEdge(source="b", target="c"),
            ],
            output="c",
        )


def test_W2_graph_shape_and_runner_reuse():
    a, _, _ = node("a")
    b, _, _ = node("b")
    assert Workflow(nodes=[a], edges=[], output="a").output == "a"
    bad = [
        ([], "missing"),
        ([WorkflowEdge(source="a", target="b")], "a"),
        ([WorkflowEdge(source="a", target="b"), WorkflowEdge(source="b", target="a")], "a"),
    ]
    for edges, output in bad:
        with pytest.raises(WorkflowConfigurationError):
            Workflow(nodes=[a, b], edges=edges, output=output)
    c, _, _ = node("c")
    with pytest.raises(WorkflowConfigurationError):
        Workflow(nodes=[a, b, c], edges=[WorkflowEdge(source="a", target="b")], output="b")
    shared = WorkflowNode(name="shared", runner=a.runner)
    with pytest.raises(WorkflowConfigurationError):
        Workflow(
            nodes=[a, shared, c],
            edges=[WorkflowEdge(source="a", target="c"), WorkflowEdge(source="shared", target="c")],
            output="c",
        )
    assert Workflow(
        nodes=[a, shared], edges=[WorkflowEdge(source="a", target="shared")], output="shared"
    ).run("request").execution_order == ("a", "shared")


def test_W3_invalid_input_and_capacity():
    a, client, _ = node("a")
    for cap in (0, -1, 2.5, True):
        with pytest.raises(WorkflowConfigurationError):
            Workflow(nodes=[a], edges=[], output="a", max_concurrency=cap)
    graph = Workflow(nodes=[a], edges=[], output="a")
    for value in ("", "   ", 12):
        with pytest.raises(OrchestrationInputError):
            graph.run(value)
    assert not client.calls


def test_W4_W5_W6_W7_exact_inputs_branches_joins_and_no_path():
    root, root_client, _ = node("root", "classified")
    left, left_client, _ = node("left", "left {x}\nline")
    right, right_client, _ = node("right", "right")
    join, join_client, _ = node("join", "")
    seen = []

    def yes(item):
        seen.append(item)
        return True

    def no(item):
        seen.append(item)
        return False

    graph = Workflow(
        nodes=[root, left, right, join],
        edges=[
            WorkflowEdge(source="root", target="left", condition=yes, label="left"),
            WorkflowEdge(source="root", target="right", condition=no, label="right"),
            WorkflowEdge(source="left", target="join"),
            WorkflowEdge(source="right", target="join"),
        ],
        output="join",
    )
    result = graph.run("  request {literal}  ")
    assert [entry.status for entry in result.node_results.values()] == [
        "completed",
        "completed",
        "skipped",
        "completed",
    ]
    assert len(seen) == 2 and seen[0] is result["root"] and seen[1] is result["root"]
    assert len(root_client.calls) == len(left_client.calls) == len(join_client.calls) == 1
    assert right_client.calls == []
    assert root_client.calls[0]["messages"][1]["content"] == "  request {literal}  "
    assert left_client.calls[0]["messages"][1]["content"] == (
        "Original request:\n  request {literal}  \n\nUpstream outputs:\n\n## root\nclassified"
    )
    assert join_client.calls[0]["messages"][1]["content"] == (
        "Original request:\n  request {literal}  \n\nUpstream outputs:\n\n## left\nleft {x}\nline"
    )
    assert result.output == "" and result["right"].usage.total_tokens == 0
    assert result.usage.total_tokens == 15 and str(result) == ""
    with pytest.raises(KeyError):
        result["missing"]
    assert result["root"].result is not None
    skipped = Workflow(
        nodes=[root, left],
        edges=[WorkflowEdge(source="root", target="left", condition=no, label="no")],
        output="left",
    )
    with pytest.raises(WorkflowNoPathError) as error:
        skipped.run("request")
    assert list(error.value.partial_result.node_results) == ["root", "left"]
    assert error.value.partial_result.usage.total_tokens == 5


def test_W5_W6_skipped_branch_does_not_evaluate_predicate():
    root, _, _ = node("root", "x")
    inactive, inactive_client, _ = node("inactive")
    leaf, leaf_client, _ = node("leaf")
    active, _, _ = node("active", "yes")
    end, end_client, _ = node("end")
    calls = []

    def forbidden(_):
        calls.append("forbidden")
        return True

    graph = Workflow(
        nodes=[root, inactive, leaf, active, end],
        edges=[
            WorkflowEdge(source="root", target="inactive", condition=lambda _: False, label="no"),
            WorkflowEdge(source="inactive", target="leaf", condition=forbidden, label="never"),
            WorkflowEdge(source="root", target="active", condition=lambda _: True, label="yes"),
            WorkflowEdge(source="leaf", target="end"),
            WorkflowEdge(source="active", target="end"),
        ],
        output="end",
    )
    result = graph.run("request")
    assert not calls and not inactive_client.calls and not leaf_client.calls
    assert result["inactive"].status == result["leaf"].status == "skipped"
    assert end_client.calls[0]["messages"][1]["content"].endswith("## active\nyes")


def test_W8_predicate_errors_are_content_free_and_atomic():
    root, _, _ = node("root", "secret output")
    child, client, _ = node("child")

    def bad(_):
        raise ValueError("sensitive predicate detail")

    for predicate, cause in ((bad, ValueError), (lambda _: 1, type(None))):
        graph = Workflow(
            nodes=[root, child],
            edges=[
                WorkflowEdge(source="root", target="child", condition=predicate, label="branch")
            ],
            output="child",
        )
        with pytest.raises(WorkflowConditionError) as error:
            graph.run("secret request")
        assert error.value.source == "root" and error.value.target == "child"
        assert isinstance(error.value.__cause__, cause)
        assert list(error.value.partial_result.node_results) == ["root"]
        assert "secret" not in str(error.value)
    assert client.calls == []

    earlier, earlier_client, _ = node("earlier")
    later, later_client, _ = node("later")
    join, _, _ = node("join")
    atomic = Workflow(
        nodes=[root, earlier, later, join],
        edges=[
            WorkflowEdge(source="root", target="earlier", condition=lambda _: True, label="yes"),
            WorkflowEdge(source="root", target="later", condition=bad, label="bad"),
            WorkflowEdge(source="earlier", target="join"),
            WorkflowEdge(source="later", target="join"),
        ],
        output="join",
    )
    with pytest.raises(WorkflowConditionError):
        atomic.run("request")
    assert earlier_client.calls == later_client.calls == []


def test_W10_W13_declared_order_and_independent_runs():
    a, a_client, _ = node("a", "A")
    b, b_client, _ = node("b", "B")
    end, end_client, _ = node("end", "done")
    graph = Workflow(
        nodes=[b, a, end],
        edges=[WorkflowEdge(source="a", target="end"), WorkflowEdge(source="b", target="end")],
        output="end",
    )
    first = graph.run("one")
    second = graph.run("two")
    assert list(first.node_results) == ["b", "a", "end"]
    assert first.execution_order == ("b", "a", "end")
    assert end_client.calls[0]["messages"][1]["content"] == (
        "Original request:\none\n\nUpstream outputs:\n\n## a\nA\n\n## b\nB"
    )
    assert end_client.calls[1]["messages"][1]["content"].startswith("Original request:\ntwo")
    assert second.output == "done" and len(a_client.calls) == len(b_client.calls) == 2


@pytest.mark.asyncio
async def test_W13_concurrent_runs_keep_branch_state_separate():
    class EchoClient(FakeAsyncClient):
        async def create(self, **kwargs):
            await asyncio.sleep(0)
            return _raw_text(kwargs["input"][1]["content"])

    classifier, _, _ = agent(async_client=EchoClient())
    left, _, _ = node("left", "left answer")
    right, _, _ = node("right", "right answer")
    end, _, _ = node("end", "done")
    graph = Workflow(
        nodes=[WorkflowNode(name="classify", runner=classifier), left, right, end],
        edges=[
            WorkflowEdge(
                source="classify",
                target="left",
                condition=lambda item: item.output == "left",
                label="left",
            ),
            WorkflowEdge(
                source="classify",
                target="right",
                condition=lambda item: item.output == "right",
                label="right",
            ),
            WorkflowEdge(source="left", target="end"),
            WorkflowEdge(source="right", target="end"),
        ],
        output="end",
    )
    left_run, right_run = await asyncio.gather(graph.arun("left"), graph.arun("right"))
    assert left_run["left"].status == "completed" and left_run["right"].status == "skipped"
    assert right_run["right"].status == "completed" and right_run["left"].status == "skipped"
    assert left_run["classify"].output == "left" and right_run["classify"].output == "right"
    assert left_run.usage.total_tokens == right_run.usage.total_tokens == 15


def test_W12_node_failure_partial_and_no_downstream():
    a, _, _ = node("a")
    b_client = FakeClient(error=RuntimeError("secret failure"))
    b, _, _ = agent(client=b_client)
    b_node = WorkflowNode(name="b", runner=b)
    end, end_client, _ = node("end")
    graph = Workflow(
        nodes=[a, b_node, end],
        edges=[WorkflowEdge(source="a", target="end"), WorkflowEdge(source="b", target="end")],
        output="end",
    )
    with pytest.raises(WorkflowExecutionError) as error:
        graph.run("secret request")
    failure = error.value
    assert failure.node_name == "b" and list(failure.failures) == ["b"]
    assert failure.__cause__ is failure.failures["b"]
    assert failure.partial_result.node_results["a"].status == "completed"
    assert failure.partial_result.usage.total_tokens == 5
    assert not end_client.calls and "secret" not in str(failure)


def test_W12_non_exception_base_error_propagates_unwrapped():
    client = FakeClient(error=KeyboardInterrupt())
    runner, _, _ = agent(client=client)
    graph = Workflow(nodes=[WorkflowNode(name="only", runner=runner)], edges=[], output="only")
    with pytest.raises(KeyboardInterrupt):
        graph.run("request")


def test_W12_multiple_failures_are_reported_in_declared_order():
    barrier = threading.Barrier(2, timeout=2)
    first_error = ValueError("first private detail")
    second_error = RuntimeError("second private detail")

    class FailingClient(FakeClient):
        def create(self, **kwargs):
            barrier.wait()
            raise self.error

    first, _, _ = agent(client=FailingClient(error=first_error))
    second, _, _ = agent(client=FailingClient(error=second_error))
    end, end_client, _ = node("end")
    graph = Workflow(
        nodes=[
            WorkflowNode(name="first", runner=first),
            WorkflowNode(name="second", runner=second),
            end,
        ],
        edges=[
            WorkflowEdge(source="first", target="end"),
            WorkflowEdge(source="second", target="end"),
        ],
        output="end",
        max_concurrency=2,
    )
    with pytest.raises(WorkflowExecutionError) as caught:
        graph.run("request")
    assert list(caught.value.failures) == ["first", "second"]
    assert caught.value.__cause__ is first_error
    assert not end_client.calls


@pytest.mark.asyncio
async def test_W12_async_failure_cancels_owned_sibling():
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    class BlockingClient(FakeAsyncClient):
        async def create(self, **kwargs):
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    class FailingClient(FakeAsyncClient):
        async def create(self, **kwargs):
            await entered.wait()
            raise RuntimeError("secret failure")

    left_runner, _, _ = agent(async_client=BlockingClient())
    right_runner, _, _ = agent(async_client=FailingClient())
    end, end_client, _ = node("end")
    graph = Workflow(
        nodes=[
            WorkflowNode(name="left", runner=left_runner),
            WorkflowNode(name="right", runner=right_runner),
            end,
        ],
        edges=[
            WorkflowEdge(source="left", target="end"),
            WorkflowEdge(source="right", target="end"),
        ],
        output="end",
    )
    with pytest.raises(WorkflowExecutionError) as error:
        await asyncio.wait_for(graph.arun("request"), timeout=2)
    assert error.value.node_name == "right" and cancelled.is_set()
    assert not end_client.calls


def test_W11_published_usage_from_composite_runners():
    from legion import Legion, Route, Router, Task

    worker, _, _ = agent("worker")
    legion = Legion(tasks=[Task(description="Do", expected_output="Text", agent=worker)])
    single = Workflow(nodes=[WorkflowNode(name="team", runner=legion)], edges=[], output="team")
    team_result = single.run("request")
    assert team_result.usage == team_result["team"].result.usage
    router_agent, _, _ = agent('{"route":"first"}')
    other, other_client, _ = agent("other")
    router = Router(
        router=router_agent,
        routes={
            "first": Route(agent=worker, description="First"),
            "second": Route(agent=other, description="Second"),
        },
    )
    routed = Workflow(nodes=[WorkflowNode(name="route", runner=router)], edges=[], output="route")
    result = routed.run("request")
    assert result.usage == result["route"].result.usage
    assert result.usage.total_tokens == 10 and not other_client.calls


def test_W11_agent_worker_usage_is_included_once():
    from types import SimpleNamespace

    calls = iter(
        [
            SimpleNamespace(
                id="delegate",
                model="fake",
                status="completed",
                usage=SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="worker-1",
                        name="delegate",
                        arguments=(
                            '{"role":"Worker","goal":"Answer","instruction":"Check request"}'
                        ),
                    )
                ],
            ),
            _raw_text("worker answer"),
            _raw_text("parent answer"),
        ]
    )
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: next(calls)))
    parent = Agent(llm=LLM("fake", client=client), role="Parent", goal="Answer", delegation=True)
    graph = Workflow(nodes=[WorkflowNode(name="parent", runner=parent)], edges=[], output="parent")
    result = graph.run("request")
    assert result.usage.total_tokens == 15
    assert result["parent"].result.total_usage.total_tokens == 15


def _raw_text(text):
    from types import SimpleNamespace

    return SimpleNamespace(
        id="reply",
        model="fake",
        status="completed",
        usage=SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
        output=[
            SimpleNamespace(
                type="message", content=[SimpleNamespace(type="output_text", text=text)]
            )
        ],
    )


@pytest.mark.asyncio
async def test_W9_W12_async_overlap_and_cancellation():
    entered = 0
    peak = 0
    gate = asyncio.Event()
    cancelled = asyncio.Event()

    class GatedClient(FakeAsyncClient):
        async def create(self, **kwargs):
            nonlocal entered, peak
            entered += 1
            peak = max(peak, entered)
            if entered == 2:
                gate.set()
            try:
                await asyncio.wait_for(gate.wait(), timeout=2)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return await super().create(**kwargs)

    nodes = []
    for name in ("a", "b"):
        runner, _, _ = agent(async_client=GatedClient())
        nodes.append(WorkflowNode(name=name, runner=runner))
    end, _, _ = node("end")
    graph = Workflow(
        nodes=[*nodes, end],
        edges=[WorkflowEdge(source="a", target="end"), WorkflowEdge(source="b", target="end")],
        output="end",
        max_concurrency=2,
    )
    assert (await graph.arun("hello")).output == "hello" and peak == 2

    class BlockingClient(FakeAsyncClient):
        async def create(self, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    started = asyncio.Event()
    runner, _, _ = agent(async_client=BlockingClient())
    blocked = Workflow(
        nodes=[WorkflowNode(name="blocked", runner=runner)], edges=[], output="blocked"
    )
    task = asyncio.create_task(blocked.arun("hello"))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()


def test_W9_sync_overlap_and_cap_one_inside_event_loop():
    barrier = threading.Barrier(2, timeout=2)

    class GatedClient(FakeClient):
        def create(self, **kwargs):
            barrier.wait()
            return super().create(**kwargs)

    a_runner, _, _ = agent(client=GatedClient())
    b_runner, _, _ = agent(client=GatedClient())
    end, _, _ = node("end")
    graph = Workflow(
        nodes=[
            WorkflowNode(name="a", runner=a_runner),
            WorkflowNode(name="b", runner=b_runner),
            end,
        ],
        edges=[WorkflowEdge(source="a", target="end"), WorkflowEdge(source="b", target="end")],
        output="end",
        max_concurrency=2,
    )
    assert graph.run("hi").output == "hello"

    async def inside_loop():
        one, _, _ = node("one")
        return Workflow(nodes=[one], edges=[], output="one", max_concurrency=1).run("hi")

    assert asyncio.run(inside_loop()).output == "hello"


def test_W9_four_sync_roots_admitted_two_at_a_time():
    lock = threading.Lock()
    active = 0
    peak = 0
    started = []
    first_pair = threading.Barrier(2, timeout=2)
    second_pair = threading.Barrier(2, timeout=2)

    class CountingClient(FakeClient):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def create(self, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                started.append(self.name)
            (first_pair if self.name in ("a", "b") else second_pair).wait()
            try:
                return super().create(**kwargs)
            finally:
                with lock:
                    active -= 1

    roots = []
    for name in ("a", "b", "c", "d"):
        runner, _, _ = agent(client=CountingClient(name))
        roots.append(WorkflowNode(name=name, runner=runner))
    end, _, _ = node("end")
    graph = Workflow(
        nodes=[*roots, end],
        edges=[WorkflowEdge(source=root.name, target="end") for root in roots],
        output="end",
        max_concurrency=2,
    )
    result = graph.run("request")
    assert peak == 2 and set(started[:2]) == {"a", "b"} and set(started[2:]) == {"c", "d"}
    assert result.execution_order == ("a", "b", "c", "d", "end")


@pytest.mark.asyncio
async def test_W9_four_async_roots_admitted_two_at_a_time():
    active = 0
    peak = 0
    started = []
    first_pair = asyncio.Event()
    second_pair = asyncio.Event()

    class CountingClient(FakeAsyncClient):
        def __init__(self, name):
            super().__init__()
            self.name = name

        async def create(self, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            started.append(self.name)
            if len(started) == 2:
                first_pair.set()
            if len(started) == 4:
                second_pair.set()
            try:
                await asyncio.wait_for(
                    first_pair.wait() if self.name in ("a", "b") else second_pair.wait(),
                    timeout=2,
                )
                return await super().create(**kwargs)
            finally:
                active -= 1

    roots = []
    for name in ("a", "b", "c", "d"):
        runner, _, _ = agent(async_client=CountingClient(name))
        roots.append(WorkflowNode(name=name, runner=runner))
    end, _, _ = node("end")
    graph = Workflow(
        nodes=[*roots, end],
        edges=[WorkflowEdge(source=root.name, target="end") for root in roots],
        output="end",
        max_concurrency=2,
    )
    result = await graph.arun("request")
    assert peak == 2 and started == ["a", "b", "c", "d"]
    assert result.execution_order == ("a", "b", "c", "d", "end")


def test_W14_exact_mermaid_and_no_side_effects(capsys):
    classify, client, _ = node("classify")
    billing, _, _ = node("billing")
    technical, _, _ = node("technical")
    reply, _, _ = node("reply")
    graph = Workflow(
        nodes=[classify, billing, technical, reply],
        edges=[
            WorkflowEdge(
                source="classify", target="billing", condition=lambda _: True, label="billing"
            ),
            WorkflowEdge(
                source="classify", target="technical", condition=lambda _: False, label="technical"
            ),
            WorkflowEdge(source="billing", target="reply"),
            WorkflowEdge(source="technical", target="reply"),
        ],
        output="reply",
    )
    expected = "\n".join(
        [
            "flowchart TD",
            '    legion_start(["START"])',
            '    n0["classify (Agent)"]',
            '    n1["billing (Agent)"]',
            '    n2["technical (Agent)"]',
            '    n3["reply (Agent)"]',
            '    legion_end(["END"])',
            "    legion_start --> n0",
            "    n0 -.->|billing| n1",
            "    n0 -.->|technical| n2",
            "    n1 --> n3",
            "    n2 --> n3",
            "    n3 --> legion_end",
        ]
    )
    assert graph.graph() == expected
    assert capsys.readouterr().out == expected + "\n"
    assert not client.calls
    graph.run("secret request")
    capsys.readouterr()
    assert graph.graph() == expected
    assert capsys.readouterr().out == expected + "\n"


def test_W14_single_and_multi_root_mermaid(capsys):
    one, _, _ = node("one")
    single = Workflow(nodes=[one], edges=[], output="one")
    source = single.graph()
    assert source == (
        'flowchart TD\n    legion_start(["START"])\n    n0["one (Agent)"]\n'
        '    legion_end(["END"])\n    legion_start --> n0\n    n0 --> legion_end'
    )
    assert capsys.readouterr().out == source + "\n"
    two, _, _ = node("two")
    end, _, _ = node("end")
    multi = Workflow(
        nodes=[one, two, end],
        edges=[WorkflowEdge(source="one", target="end"), WorkflowEdge(source="two", target="end")],
        output="end",
    )
    source = multi.graph()
    assert "    legion_start --> n0\n    legion_start --> n1\n" in source
    assert capsys.readouterr().out == source + "\n"


def test_W15_metadata_logging_and_reprs(caplog):
    root, _, _ = node("root", "private answer")
    graph = Workflow(nodes=[root], edges=[], output="root")
    with caplog.at_level(logging.DEBUG, logger="legion"):
        result = graph.run("private request")
    text = "\n".join(record.getMessage() for record in caplog.records)
    for secret in ("private request", "private answer"):
        assert secret not in text + repr(graph) + repr(root) + repr(result) + repr(result["root"])
    assert "Workflow node admitted" in text and "Workflow node completed" in text
