"""Offline v5.2 fan-out, fan-in, and cleanup contracts."""

import asyncio
import logging
import threading
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
from conftest import FakeAsyncClient, FakeClient, response

from legion import (
    LLM,
    Agent,
    ContextBudgetExceededError,
    ParallelConfigurationError,
    ParallelLegion,
    ParallelMergerError,
    ParallelTaskError,
    Task,
)
from legion.exceptions import OrchestrationInputError


def reply(text: str, prompt: int = 2, completion: int = 3):
    return response(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
    )


def agent(client, role: str) -> Agent:
    return Agent(llm=LLM("m", client=client, async_client=client), role=role, goal="help")


def task(client, name: str | None = None, role: str = "worker") -> Task:
    return Task(
        description=" Find facts. ",
        expected_output=" A line. ",
        agent=agent(client, role),
        name=name,
    )


def test_G1_G2_configuration_and_readonly():
    first, second = task(FakeClient(), "a"), task(FakeClient(), "b")
    merger = agent(FakeClient(), "merger")
    supplied = [first, second]
    runner = ParallelLegion(tasks=supplied, merger=first.agent)
    supplied.clear()
    assert runner.tasks == (first, second)
    assert runner.merger is first.agent
    assert runner.max_concurrency == 4
    with pytest.raises((AttributeError, FrozenInstanceError)):
        runner.tasks = ()
    reused = Task(description="Other", expected_output="Text", agent=first.agent)
    for items in (
        [],
        [first],
        [first, first],
        [first, object()],
        [first, reused],
        [first, task(FakeClient(), "a")],
        "invalid",
        {},
    ):
        with pytest.raises(ParallelConfigurationError):
            ParallelLegion(tasks=items, merger=merger)
    for cap in (0, -1, 2.5, True):
        with pytest.raises(ParallelConfigurationError):
            ParallelLegion(tasks=[first, second], merger=merger, max_concurrency=cap)
    with pytest.raises(ParallelConfigurationError):
        ParallelLegion(tasks=[first, second], merger="invalid")


def test_G3_G7_G8_exact_handoff_ordered_result_and_usage():
    clients = [
        FakeClient(reply(text, i + 1, i + 2))
        for i, text in enumerate(("{literal}\nline", "", "third"))
    ]
    merger_client = FakeClient(reply("combined", 7, 8))
    tasks = [task(client, name) for client, name in zip(clients, ("one", "two", "three"))]
    runner = ParallelLegion(tasks=tasks, merger=agent(merger_client, "merger"), max_concurrency=2)
    for invalid in ("", "   ", 42):
        with pytest.raises(OrchestrationInputError):
            runner.run(invalid)
    assert all(not client.calls for client in clients)
    result = runner.run("Explain {topic}")
    assert [item.task_name for item in result.task_results] == ["one", "two", "three"]
    expected_worker = (
        "Original request:\nExplain {topic}\n\nTask:\nFind facts.\n\nExpected output:\nA line."
    )
    assert [item.input for item in result.task_results] == [expected_worker] * 3
    assert all(client.calls[0]["messages"][1]["content"] == expected_worker for client in clients)
    expected_merge = (
        "Original request:\nExplain {topic}\n\nTask outputs:\n\n"
        "## one\n{literal}\nline\n\n## two\n\n\n## three\nthird\n\nInstruction:\n"
        "Combine the task outputs into one coherent answer to the original request. "
        "Use relevant findings from every task and note disagreements or uncertainty. "
        "Output only the final answer."
    )
    assert merger_client.calls[0]["messages"][1]["content"] == expected_merge
    assert result.output == str(result) == "combined"
    assert result["one"] is result.task_results[0]
    with pytest.raises(KeyError):
        result["missing"]
    assert result.worker_usage.prompt_tokens == 6
    assert result.worker_usage.completion_tokens == 9
    assert result.merger_usage.prompt_tokens == 7
    assert result.usage.total_tokens == 30


def test_G4_G6_sync_overlap_and_active_loop():
    gate = threading.Barrier(3, timeout=5)

    class GatedClient(FakeClient):
        def create(self, **kwargs):
            gate.wait()
            return super().create(**kwargs)

    workers = [task(GatedClient(reply(str(i))), f"t{i}") for i in range(3)]
    runner = ParallelLegion(tasks=workers, merger=agent(FakeClient(), "merger"), max_concurrency=3)
    assert [item.output for item in runner.run("work").task_results] == ["0", "1", "2"]

    async def in_loop():
        return runner.run("again")

    assert len(asyncio.run(in_loop()).task_results) == 3


@pytest.mark.asyncio
async def test_G4_G6_async_overlap_and_order():
    started = 0
    all_started = asyncio.Event()

    class GatedClient(FakeAsyncClient):
        async def create(self, **kwargs):
            nonlocal started
            started += 1
            if started == 3:
                all_started.set()
            await asyncio.wait_for(all_started.wait(), 5)
            return await super().create(**kwargs)

    workers = [task(GatedClient(reply(str(i))), f"t{i}") for i in range(3)]
    runner = ParallelLegion(
        tasks=workers, merger=agent(FakeAsyncClient(), "merger"), max_concurrency=3
    )
    result = await asyncio.wait_for(runner.arun("work"), 6)
    assert [item.output for item in result.task_results] == ["0", "1", "2"]


def test_G9_G10_sync_failure_waits_and_partial():
    gate = threading.Barrier(2, timeout=5)
    second_finished = threading.Event()

    class Failing(FakeClient):
        def create(self, **kwargs):
            gate.wait()
            raise ValueError("private failure")

    class Succeeding(FakeClient):
        def create(self, **kwargs):
            gate.wait()
            try:
                return super().create(**kwargs)
            finally:
                second_finished.set()

    later = FakeClient()
    runner = ParallelLegion(
        tasks=[task(Failing(), "failed"), task(Succeeding(), "good"), task(later, "later")],
        merger=agent(FakeClient(), "merger"),
        max_concurrency=2,
    )
    with pytest.raises(ParallelTaskError) as caught:
        runner.run("private input")
    error = caught.value
    assert second_finished.is_set()
    assert error.task_name == "failed"
    assert error.__cause__ is error.failures["failed"]
    assert error.partial_result.task_results[0].task_name == "good"
    assert error.partial_result.worker_usage.total_tokens >= 5
    assert error.partial_result.output == ""
    assert "private" not in repr(error) + str(error) + repr(error.partial_result)

    first = task(FakeClient(error=ValueError("failed")), "first")
    never = FakeClient()
    # A single slot cannot admit the later worker after observing this failure.
    with pytest.raises(ParallelTaskError):
        ParallelLegion(
            tasks=[first, task(never, "later")],
            merger=agent(FakeClient(), "merger"),
            max_concurrency=1,
        ).run("work")
    assert not never.calls


@pytest.mark.asyncio
async def test_G9_G12_async_failure_cancels_sibling_and_external_cancellation():
    waiting_started = asyncio.Event()
    waiting_cancelled = asyncio.Event()

    class Waiting(FakeAsyncClient):
        async def create(self, **kwargs):
            waiting_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                waiting_cancelled.set()

    class Failing(FakeAsyncClient):
        async def create(self, **kwargs):
            await waiting_started.wait()
            raise ValueError("private failure")

    waiting = Waiting()
    later = FakeAsyncClient()
    merger = FakeAsyncClient()
    runner = ParallelLegion(
        tasks=[task(waiting, "waiting"), task(Failing(), "failed"), task(later, "later")],
        merger=agent(merger, "merger"),
        max_concurrency=2,
    )
    with pytest.raises(ParallelTaskError) as caught:
        await asyncio.wait_for(runner.arun("work"), 5)
    assert waiting_cancelled.is_set()
    assert caught.value.task_name == "failed"
    assert not later.calls and not merger.calls

    waiting_started.clear()
    waiting_cancelled.clear()
    runner = ParallelLegion(
        tasks=[task(waiting, "waiting"), task(FakeAsyncClient(), "other")],
        merger=agent(merger, "merger"),
        max_concurrency=1,
    )
    running = asyncio.create_task(runner.arun("work"))
    await asyncio.wait_for(waiting_started.wait(), 5)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert waiting_cancelled.is_set()
    assert not merger.calls


def test_G11_G14_merger_failure_and_safe_logging(caplog):
    workers = [
        task(FakeClient(reply("secret-output")), "a"),
        task(FakeClient(reply("other-output")), "b"),
    ]
    merger = FakeClient(error=ValueError("secret-error"))
    runner = ParallelLegion(tasks=workers, merger=agent(merger, "merger"))
    with caplog.at_level(logging.DEBUG, logger="legion"):
        with pytest.raises(ParallelMergerError) as caught:
            runner.run("secret-input")
    assert caught.value.__cause__ is merger.error
    assert len(caught.value.partial_result.task_results) == 2
    assert caught.value.partial_result.worker_usage.total_tokens == 10
    assert "Parallel worker started" in caplog.text
    assert "Parallel fan-out finished" in caplog.text
    assert "Parallel merger failed" in caplog.text
    worker_records = [
        record for record in caplog.records if record.getMessage() == "Parallel worker started"
    ]
    assert len(worker_records) == 2
    assert {record.task_name for record in worker_records} == {"a", "b"}
    assert all(record.in_flight in (1, 2) for record in worker_records)
    summary = next(
        record for record in caplog.records if record.getMessage() == "Parallel fan-out finished"
    )
    assert summary.worker_count == 2 and summary.capacity == 2
    assert summary.succeeded == 2 and summary.failed == 0
    assert summary.usage["total_tokens"] == 10
    assert summary.duration >= 0
    for secret in ("secret-input", "secret-output", "other-output", "secret-error"):
        assert secret not in caplog.text + repr(runner) + repr(caught.value)

    class BudgetMerger(Agent):
        def run(self, input):
            raise ContextBudgetExceededError(100, 10)

    budget_merger = BudgetMerger(llm=LLM("m", client=FakeClient()), role="merger", goal="help")
    with pytest.raises(ParallelMergerError) as budget_error:
        ParallelLegion(tasks=workers, merger=budget_merger).run("work")
    assert isinstance(budget_error.value.__cause__, ContextBudgetExceededError)


def test_G12_control_signal_unwrapped():
    class Interrupt(FakeClient):
        def create(self, **kwargs):
            raise KeyboardInterrupt

    later = FakeClient()
    runner = ParallelLegion(
        tasks=[task(Interrupt(), "interrupt"), task(later, "later")],
        merger=agent(FakeClient(), "merger"),
        max_concurrency=1,
    )
    with pytest.raises(KeyboardInterrupt):
        runner.run("work")
    assert not later.calls


def test_G15_public_exports():
    from legion import ParallelPartialResult, ParallelResult

    assert ParallelLegion.__module__ == "legion.parallel"
    assert ParallelResult.__module__ == "legion.parallel"
    assert ParallelPartialResult.__module__ == "legion.parallel"


@pytest.mark.asyncio
async def test_G5_async_capacity_and_fifo():
    started: asyncio.Queue[int] = asyncio.Queue()
    releases = [asyncio.Event() for _ in range(4)]
    active = 0
    peak = 0

    class Gated(FakeAsyncClient):
        def __init__(self, index):
            super().__init__(reply(str(index)))
            self.index = index

        async def create(self, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            await started.put(self.index)
            try:
                await releases[self.index].wait()
                return await super().create(**kwargs)
            finally:
                active -= 1

    clients = [Gated(i) for i in range(4)]
    runner = ParallelLegion(
        tasks=[task(client) for client in clients],
        merger=agent(FakeAsyncClient(), "merger"),
        max_concurrency=2,
    )
    running = asyncio.create_task(runner.arun("work"))
    assert [await asyncio.wait_for(started.get(), 5) for _ in range(2)] == [0, 1]
    assert started.empty()
    releases[1].set()
    assert await asyncio.wait_for(started.get(), 5) == 2
    releases[0].set()
    assert await asyncio.wait_for(started.get(), 5) == 3
    releases[2].set()
    releases[3].set()
    result = await asyncio.wait_for(running, 5)
    assert peak == 2
    assert [item.output for item in result.task_results] == ["0", "1", "2", "3"]


def test_G5_sync_capacity_and_fifo():
    from queue import Queue

    started: Queue[int] = Queue()
    releases = [threading.Event() for _ in range(4)]
    state = {"active": 0, "peak": 0}
    lock = threading.Lock()

    class Gated(FakeClient):
        def __init__(self, index):
            super().__init__(reply(str(index)))
            self.index = index

        def create(self, **kwargs):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            started.put(self.index)
            try:
                assert releases[self.index].wait(5)
                return super().create(**kwargs)
            finally:
                with lock:
                    state["active"] -= 1

    clients = [Gated(i) for i in range(4)]
    runner = ParallelLegion(
        tasks=[task(client) for client in clients],
        merger=agent(FakeClient(), "merger"),
        max_concurrency=2,
    )
    finished = threading.Event()
    outcome = []

    def invoke():
        try:
            outcome.append(runner.run("work"))
        finally:
            finished.set()

    thread = threading.Thread(target=invoke)
    thread.start()
    try:
        assert [started.get(timeout=5) for _ in range(2)] == [0, 1]
        assert started.empty()
        releases[1].set()
        assert started.get(timeout=5) == 2
        releases[0].set()
        assert started.get(timeout=5) == 3
        releases[2].set()
        releases[3].set()
        assert finished.wait(5)
        assert state["peak"] == 2
        assert [item.output for item in outcome[0].task_results] == ["0", "1", "2", "3"]
    finally:
        for release in releases:
            release.set()
        thread.join(timeout=5)


def test_G10_two_failures_sorted_by_definition():
    barrier = threading.Barrier(2, timeout=5)

    class Failing(FakeClient):
        def __init__(self, label):
            super().__init__()
            self.label = label

        def create(self, **kwargs):
            barrier.wait()
            raise ValueError(self.label)

    runner = ParallelLegion(
        tasks=[task(Failing("one"), "one"), task(Failing("two"), "two")],
        merger=agent(FakeClient(), "merger"),
    )
    with pytest.raises(ParallelTaskError) as caught:
        runner.run("work")
    assert list(caught.value.failures) == ["one", "two"]
    assert caught.value.task_name == "one"
    assert caught.value.__cause__ is caught.value.failures["one"]


@pytest.mark.asyncio
async def test_G13_concurrent_runs_isolated():
    clients = [FakeAsyncClient(reply("a")), FakeAsyncClient(reply("b"))]
    runner = ParallelLegion(
        tasks=[task(client) for client in clients],
        merger=agent(FakeAsyncClient(reply("merged")), "merger"),
    )
    first, second = await asyncio.gather(runner.arun("first"), runner.arun("second"))
    assert first.output == second.output == "merged"
    assert [result.input.startswith("Original request:\nfirst") for result in first.task_results]
    assert [result.input.startswith("Original request:\nsecond") for result in second.task_results]
    assert first.task_results is not second.task_results
