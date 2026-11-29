"""Offline v5.0 public orchestration acceptance checks."""

import asyncio
import logging
from types import SimpleNamespace

import pytest
from conftest import FakeAsyncClient, FakeClient, response

from legion import (
    LLM,
    Agent,
    ContextBudgetExceededError,
    Legion,
    OrchestrationConfigurationError,
    OrchestrationInputError,
    Task,
    TaskExecutionError,
)


def agent(client: FakeClient, role: str = "worker") -> Agent:
    return Agent(llm=LLM("m", client=client, async_client=client), role=role, goal="help")


def task(client: FakeClient, name: str | None = None, role: str = "worker") -> Task:
    return Task(
        description=" Do work. ",
        expected_output=" One line. ",
        agent=agent(client, role),
        name=name,
    )


def test_E1_task_validation_readonly_and_literal_braces():
    value = task(FakeClient(), "research")
    assert value.description == " Do work. "
    with pytest.raises((AttributeError, TypeError)):
        value.name = "other"
    for field, invalid in [
        ("description", "  "),
        ("expected_output", 4),
        ("agent", "x"),
        ("name", "a b"),
    ]:
        options = dict(description="{literal}", expected_output="out", agent=value.agent, name=None)
        options[field] = invalid
        with pytest.raises(OrchestrationConfigurationError):
            Task(**options)


def test_E2_E3_E4_configuration_and_names():
    client = FakeClient()
    first = task(client)
    second = Task(description="x", expected_output="y", agent=first.agent)
    value = Legion(tasks=[first, second])
    assert value.tasks == (first, second)
    assert value.agents == (first.agent,)
    assert [r.task_name for r in value.run("hi").task_results] == ["task_1", "task_2"]
    for tasks in ([], [first, first], [first, object()]):
        with pytest.raises(OrchestrationConfigurationError):
            Legion(tasks=tasks)
    with pytest.raises(OrchestrationConfigurationError):
        Legion(tasks=[first, task(client, "task_3"), second])
    with pytest.raises((AttributeError, TypeError)):
        value.tasks = ()


def test_E5_E6_E7_E8_E9_E10_exact_handoff_and_result():
    clients = [
        FakeClient(
            response(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")
                ]
            )
        )
        for text in ("{topic}\nJSON: {}", "", "final")
    ]
    tasks = [task(client, name) for client, name in zip(clients, ("research", "writer", "editor"))]
    legion = Legion(tasks=tasks)
    for bad in ("", " \t", 5):
        with pytest.raises(OrchestrationInputError):
            legion.run(bad)
    assert all(not client.calls for client in clients)
    result = legion.run("Explain {topic}")
    first = "Original request:\nExplain {topic}\n\nTask:\nDo work.\n\nExpected output:\nOne line."
    assert result.task_results[0].input == first
    assert (
        result.task_results[1].input
        == first + "\n\nPrevious task outputs:\n\n## research\n{topic}\nJSON: {}"
    )
    assert (
        result.task_results[2].input
        == first + "\n\nPrevious task outputs:\n\n## research\n{topic}\nJSON: {}\n\n## writer\n"
    )
    assert [len(client.calls) for client in clients] == [1, 1, 1]
    assert clients[0].calls[0]["messages"] == [
        {"role": "system", "content": tasks[0].agent.system_prompt},
        {"role": "user", "content": first},
    ]
    assert result.output == str(result) == "final"
    assert result["research"].task is tasks[0]
    assert result["research"].agent_result.output == "{topic}\nJSON: {}"
    assert result.usage.total_tokens == 15
    with pytest.raises(KeyError):
        result["missing"]


def test_E11_E13_reused_agent_and_independent_runs():
    client = FakeClient()
    worker = agent(client)
    legion = Legion(
        tasks=[
            Task(description="one", expected_output="text", agent=worker),
            Task(description="two", expected_output="text", agent=worker),
        ]
    )
    legion.run("first")
    legion.run("second")
    assert len(client.calls) == 4
    assert all(len(call["messages"]) == 2 for call in client.calls)
    assert "first" not in client.calls[2]["messages"][1]["content"]


@pytest.mark.asyncio
async def test_E12_E13_async_order_and_concurrent_independence():
    started = asyncio.Event()
    release = asyncio.Event()

    class GatedClient(FakeAsyncClient):
        async def create(self, **kwargs):
            started.set()
            await release.wait()
            return await super().create(**kwargs)

    first, second = GatedClient(), FakeAsyncClient()
    legion = Legion(tasks=[task(first), task(second)])
    running = asyncio.create_task(legion.arun("one"))
    await asyncio.wait_for(started.wait(), 5)
    assert second.calls == []
    release.set()
    result = await asyncio.wait_for(running, 5)
    assert len(result.task_results) == 2
    two = await legion.arun("two")
    assert "two" in two.task_results[0].input
    assert "one" not in two.task_results[0].input


def test_E14_E15_failure_partial_and_safe_error():
    first, last = FakeClient(), FakeClient()

    class FailureAgent(Agent):
        def run(self, input):
            raise ValueError("secret-input")

    failed = Task(
        description="fail",
        expected_output="nothing",
        agent=FailureAgent(llm=LLM("m", client=FakeClient()), role="r", goal="g"),
        name="failed",
    )
    legion = Legion(tasks=[task(first), failed, task(last)])
    with pytest.raises(TaskExecutionError) as caught:
        legion.run("private")
    error = caught.value
    assert error.task_name == "failed"
    assert error.partial_result.output == "hello"
    assert len(error.partial_result.task_results) == 1
    assert error.partial_result.usage.total_tokens == 5
    assert error.__cause__.__class__ is ValueError
    assert "secret-input" not in str(error)
    assert last.calls == []
    with pytest.raises(TaskExecutionError) as first_error:
        Legion(tasks=[failed]).run("private")
    assert first_error.value.partial_result.task_results == []
    assert first_error.value.partial_result.usage.total_tokens == 0


def test_E16_keyboard_interrupt_unwrapped():
    class InterruptAgent(Agent):
        def run(self, input):
            raise KeyboardInterrupt

    worker = InterruptAgent(llm=LLM("m", client=FakeClient()), role="r", goal="g")
    with pytest.raises(KeyboardInterrupt):
        Legion(tasks=[Task(description="x", expected_output="y", agent=worker)]).run("hello")


@pytest.mark.asyncio
async def test_E16_async_cancellation_stops_later_tasks():
    started = asyncio.Event()

    class WaitingAgent(Agent):
        async def arun(self, input):
            started.set()
            await asyncio.Event().wait()

    waiting = WaitingAgent(llm=LLM("m", async_client=FakeAsyncClient()), role="r", goal="g")
    later = FakeAsyncClient()
    legion = Legion(
        tasks=[
            Task(description="wait", expected_output="text", agent=waiting),
            task(later),
        ]
    )
    running = asyncio.create_task(legion.arun("hello"))
    await asyncio.wait_for(started.wait(), 5)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert later.calls == []


def test_E17_large_handoff_preserved_in_budget_failure():
    big = "x" * 10000
    first = FakeClient(
        response(
            choices=[SimpleNamespace(message=SimpleNamespace(content=big), finish_reason="stop")]
        )
    )

    class BudgetAgent(Agent):
        def run(self, input):
            assert big in input
            raise ContextBudgetExceededError(10000, 100)

    downstream = BudgetAgent(llm=LLM("m", client=FakeClient()), role="r", goal="g")
    legion = Legion(
        tasks=[
            task(first),
            Task(description="summarize", expected_output="text", agent=downstream),
        ]
    )
    with pytest.raises(TaskExecutionError) as caught:
        legion.run("start")
    assert isinstance(caught.value.__cause__, ContextBudgetExceededError)
    assert caught.value.partial_result.task_results[0].output == big


def test_E18_repr_and_logging_hide_content(caplog):
    client = FakeClient()
    legion = Legion(
        tasks=[
            Task(
                description="secret-description",
                expected_output="secret-expected",
                agent=agent(client),
            )
        ]
    )
    with caplog.at_level(logging.DEBUG, logger="legion"):
        result = legion.run("secret-input")
    rendered = repr(legion) + repr(legion.tasks[0]) + repr(result) + repr(result.task_results[0])
    rendered += "\n".join(record.getMessage() for record in caplog.records)
    for secret in ("secret-description", "secret-expected", "secret-input", "hello"):
        assert secret not in rendered
    assert any(getattr(record, "status", None) == "completed" for record in caplog.records)
