"""Offline v5.1 hierarchical acceptance checks through real Agent and LLM objects."""

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from conftest import FakeAsyncClient, FakeClient, legacy_request, response, responses_view

from legion import (
    LLM,
    Agent,
    HierarchicalLegion,
    HierarchicalTask,
    HierarchyConfigurationError,
    HierarchyLimitError,
    HierarchyTaskError,
    OrchestrationInputError,
    Task,
    tool,
)


def raw(text: str) -> SimpleNamespace:
    return response(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")]
    )


class Scripted(FakeClient):
    def __init__(self, *answers: str | Exception) -> None:
        super().__init__()
        self.answers = list(answers)

    def create(self, **kwargs):
        self.calls.append(legacy_request(kwargs))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return responses_view(raw(answer))


class AsyncScripted(FakeAsyncClient):
    def __init__(self, *answers: str | Exception) -> None:
        super().__init__()
        self.answers = list(answers)

    async def create(self, **kwargs):
        self.calls.append(legacy_request(kwargs))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return responses_view(raw(answer))


def choose(
    task: str = "research", worker: str = "researcher", instruction: str = "Find facts"
) -> str:
    return json.dumps(dict(action="assign", task=task, worker=worker, instruction=instruction))


def revise(feedback: str = "Add an example") -> str:
    return json.dumps(dict(action="revise", feedback=feedback))


def agent(client, role: str = "Worker") -> Agent:
    return Agent(llm=LLM("m", client=client, async_client=client), role=role, goal="Help")


def setup(manager_answers, worker_answers, *, async_mode=False, revisions=2, decisions=32):
    client_type = AsyncScripted if async_mode else Scripted
    manager_client = client_type(*manager_answers)
    worker_client = client_type(*worker_answers)
    manager = agent(manager_client, "Manager")
    worker = agent(worker_client, "Researcher")
    hierarchy = HierarchicalLegion(
        tasks=[
            HierarchicalTask(name="research", description=" Research ", expected_output=" Facts ")
        ],
        manager=manager,
        workers={"researcher": worker},
        max_revisions_per_task=revisions,
        max_manager_decisions=decisions,
    )
    return hierarchy, manager_client, worker_client


def test_F1_F2_F3_configuration_and_v5_compatibility():
    manager = agent(Scripted(), "Manager")
    worker = agent(Scripted(), "Worker")
    item = HierarchicalTask(description=" {literal} ", expected_output=" text ")
    assert item.description == " {literal} "
    with pytest.raises((AttributeError, TypeError)):
        item.name = "x"
    for options in (
        dict(description=" ", expected_output="x"),
        dict(description="x", expected_output=4),
        dict(description="x", expected_output="y", name="bad name"),
    ):
        with pytest.raises(HierarchyConfigurationError):
            HierarchicalTask(**options)
    with pytest.raises(TypeError):
        Task(description="x", expected_output="y")
    config = dict(tasks=[item], manager=manager, workers={"worker": worker})
    hierarchy = HierarchicalLegion(**config)
    assert hierarchy.tasks == (item,) and hierarchy.manager is manager
    assert list(hierarchy.workers) == ["worker"]
    config["workers"]["new"] = agent(Scripted())
    assert list(hierarchy.workers) == ["worker"]
    with pytest.raises(TypeError):
        hierarchy.workers["new"] = worker
    with pytest.raises((AttributeError, TypeError)):
        hierarchy.manager = worker
    invalid = [
        dict(tasks=[]),
        dict(tasks=[item, item]),
        dict(tasks=[object()]),
        dict(manager=worker, workers={"worker": worker}),
        dict(workers={}),
        dict(workers={"bad name": worker}),
        dict(workers={"a": worker, "b": worker}),
        dict(max_manager_decisions=0),
        dict(max_manager_decisions=True),
        dict(max_revisions_per_task=-1),
        dict(max_revisions_per_task=True),
    ]
    for change in invalid:
        with pytest.raises(HierarchyConfigurationError):
            HierarchicalLegion(**(config | change))
    assert hierarchy.max_manager_decisions == 32
    assert hierarchy.max_revisions_per_task == 2

    @tool
    def helper(value: str) -> str:
        """Return text."""
        return value

    tool_manager = Agent(
        llm=LLM("m", client=Scripted()), role="Manager", goal="Help", tools=[helper]
    )
    with pytest.raises(HierarchyConfigurationError):
        HierarchicalLegion(tasks=[item], manager=tool_manager, workers={"worker": worker})
    with pytest.raises(HierarchyConfigurationError):
        HierarchicalLegion(
            tasks=[
                HierarchicalTask(description="x", expected_output="y", name="task_2"),
                item,
            ],
            manager=manager,
            workers={"worker": worker},
        )


def test_F4_F5_F6_F7_F18_assignment_review_and_result():
    hierarchy, manager, worker = setup([choose(), '{"action":"accept"}'], ["findings"])
    for invalid in ("", " ", 7):
        with pytest.raises(OrchestrationInputError):
            hierarchy.run(invalid)
    assert not manager.calls and not worker.calls
    result = hierarchy.run("vector databases")
    first = manager.calls[0]["messages"]
    assert first[0]["content"] == hierarchy.manager.system_prompt
    assert "Original request:\nvector databases" in first[1]["content"]
    assert "- researcher: Researcher — Help" in first[1]["content"]
    assert '"accepted":[]' in first[1]["content"]
    assert first[1]["content"].endswith(
        "Decision required:\nChoose an unaccepted task and an approved worker. Return "
        '{"action":"assign","task":"<name>","worker":"<name>",'
        '"instruction":"<nonblank text>"}.'
    )
    worker_input = worker.calls[0]["messages"][1]["content"]
    assert worker_input == (
        "Original request:\nvector databases\n\nTask:\nResearch\n\n"
        "Expected output:\nFacts\n\nManager instruction:\nFind facts"
    )
    assert "findings" in manager.calls[1]["messages"][1]["content"]
    assert result.output == str(result) == "findings"
    assert result["research"].agent_result is result.attempts[0].agent_result
    assert result.attempts[0].review == "accepted"
    assert len(result.manager_calls) == 2
    assert result.manager_usage.total_tokens == 10
    assert result.worker_usage.total_tokens == 5
    assert result.usage.total_tokens == 15
    with pytest.raises(KeyError):
        result["missing"]


def test_F8_F17_task_order_and_all_prior_outputs():
    manager = Scripted(
        choose("write", "writer", "Draft"),
        '{"action":"accept"}',
        choose("research", "writer", "Research"),
        '{"action":"accept"}',
        choose("check", "writer", "Check"),
        '{"action":"accept"}',
    )
    worker = Scripted("draft", "facts", "checked")
    writer = agent(worker)
    hierarchy = HierarchicalLegion(
        tasks=[
            HierarchicalTask(name="research", description="research", expected_output="facts"),
            HierarchicalTask(name="write", description="write", expected_output="draft"),
            HierarchicalTask(name="check", description="check", expected_output="checked"),
        ],
        manager=agent(manager, "Manager"),
        workers={"writer": writer},
    )
    result = hierarchy.run("topic")
    assert [item.task_name for item in result.task_results] == ["write", "research", "check"]
    assert worker.calls[2]["messages"][1]["content"].endswith(
        "Previous task outputs:\n\n## write\ndraft\n\n## research\nfacts\n\n"
        "Manager instruction:\nCheck"
    )
    assert all(len(call["messages"]) == 2 for call in worker.calls)


def test_F9_F10_revision_and_limit():
    hierarchy, manager, worker = setup(
        [choose(), revise(), '{"action":"accept"}'], ["draft", "better"]
    )
    result = hierarchy.run("topic")
    assert [item.review for item in result.attempts] == ["rejected", "accepted"]
    assert (
        "Previous attempt:\ndraft\n\nReview feedback:\nAdd an example"
        in (worker.calls[1]["messages"][1]["content"])
    )
    assert result.worker_usage.total_tokens == 10
    assert result.manager_usage.total_tokens == 15
    limited, _, worker = setup([choose(), revise()], ["draft"], revisions=0)
    with pytest.raises(HierarchyLimitError) as caught:
        limited.run("topic")
    assert caught.value.reason == "task_revisions"
    assert len(worker.calls) == 1
    assert caught.value.partial_result.attempts[0].review == "rejected"
    limited, _, worker = setup(
        [choose(), revise("first"), revise("second"), revise("third")],
        ["draft", "revision 1", "revision 2"],
        revisions=2,
    )
    with pytest.raises(HierarchyLimitError) as caught:
        limited.run("topic")
    assert caught.value.reason == "task_revisions"
    assert len(worker.calls) == len(caught.value.partial_result.attempts) == 3


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("not json", "invalid_json"),
        (
            '{"action":"assign","task":"research","worker":"researcher","instruction":"x","extra":1}',
            "invalid_shape",
        ),
        (choose(task="unknown"), "invalid_task"),
        (choose(worker="unknown"), "invalid_worker"),
        ('{"action":"accept"}', "invalid_action"),
        (choose(instruction=" "), "invalid_shape"),
    ],
)
def test_F11_F12_invalid_manager_control(bad, reason):
    hierarchy, manager, worker = setup([bad, choose(), '{"action":"accept"}'], ["facts"])
    result = hierarchy.run("topic")
    assert result.output == "facts" and len(worker.calls) == 1
    assert manager.calls[1]["messages"][1]["content"].endswith(
        f"Invalid previous decision: {reason}. Return only a valid JSON object."
    )
    limited, _, worker = setup([bad], [], decisions=1)
    with pytest.raises(HierarchyLimitError) as caught:
        limited.run("topic")
    assert caught.value.reason == "manager_decisions"
    assert caught.value.partial_result.manager_usage.total_tokens == 5
    assert worker.calls == []


def test_F13_F14_failure_and_safe_partial(caplog):
    failure = ValueError("secret-failure")
    hierarchy, _, _ = setup([choose()], [failure])
    with caplog.at_level(logging.DEBUG, logger="legion"):
        with pytest.raises(HierarchyTaskError) as caught:
            hierarchy.run("secret-input")
    error = caught.value
    assert error.task_name == "research" and error.__cause__ is failure
    assert len(error.partial_result.attempts) == 1
    assert error.partial_result.attempts[0].agent_result is None
    assert error.partial_result.worker_usage.total_tokens == 0
    rendered = str(error) + repr(error.partial_result) + repr(error.partial_result.attempts[0])
    rendered += "\n".join(record.getMessage() for record in caplog.records)
    assert "secret-failure" not in rendered and "secret-input" not in rendered
    manager_failure = ValueError("manager boom")
    hierarchy, _, worker = setup([manager_failure], [])
    with pytest.raises(HierarchyTaskError) as caught:
        hierarchy.run("topic")
    assert caught.value.task_name is None and caught.value.__cause__ is manager_failure
    assert worker.calls == []


def test_F11_F12_invalid_review_and_budget_after_worker():
    hierarchy, manager, worker = setup(
        [choose(), '```json\n{"action":"accept"}\n```', '{"action":"accept"}'],
        ["facts"],
    )
    assert hierarchy.run("topic").output == "facts"
    assert len(worker.calls) == 1
    assert manager.calls[2]["messages"][1]["content"].endswith(
        "Invalid previous decision: invalid_json. Return only a valid JSON object."
    )
    limited, _, worker = setup([choose()], ["facts"], decisions=1)
    with pytest.raises(HierarchyLimitError) as caught:
        limited.run("topic")
    assert caught.value.reason == "manager_decisions"
    assert len(caught.value.partial_result.attempts) == len(worker.calls) == 1
    assert caught.value.partial_result.attempts[0].review is None


@pytest.mark.asyncio
async def test_F15_F16_async_parity_and_cancellation():
    hierarchy, manager, worker = setup(
        [choose(), '{"action":"accept"}'], ["facts"], async_mode=True
    )
    result = await hierarchy.arun("topic")
    assert result.output == "facts" and len(manager.calls) == 2 and len(worker.calls) == 1
    assert result.usage.total_tokens == 15

    started = asyncio.Event()

    class Waiting(AsyncScripted):
        async def create(self, **kwargs):
            started.set()
            await asyncio.Event().wait()

    manager_client = Waiting()
    worker_client = AsyncScripted("facts")
    hierarchy = HierarchicalLegion(
        tasks=[HierarchicalTask(description="task", expected_output="text")],
        manager=agent(manager_client),
        workers={"worker": agent(worker_client)},
    )
    running = asyncio.create_task(hierarchy.arun("topic"))
    await asyncio.wait_for(started.wait(), 5)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert worker_client.calls == []

    revised, manager, worker = setup(
        [choose(), revise("clarify"), '{"action":"accept"}'],
        ["draft", "final"],
        async_mode=True,
    )
    revised_result = await revised.arun("topic")
    assert revised_result.output == "final"
    assert [item.review for item in revised_result.attempts] == ["rejected", "accepted"]
    assert "Review feedback:\nclarify" in worker.calls[1]["messages"][1]["content"]
    assert len(manager.calls) == 3


@pytest.mark.asyncio
async def test_F16_concurrent_runs_isolate_handoffs():
    both_started = asyncio.Event()

    class DynamicManager(FakeAsyncClient):
        assignments = 0

        async def create(self, **kwargs):
            self.calls.append(legacy_request(kwargs))
            prompt = kwargs["input"][1]["content"]
            if "Review the latest" in prompt:
                answer = '{"action":"accept"}'
            else:
                self.assignments += 1
                if self.assignments == 2:
                    both_started.set()
                await both_started.wait()
                answer = choose()
            return responses_view(raw(answer))

    class DynamicWorker(FakeAsyncClient):
        async def create(self, **kwargs):
            self.calls.append(legacy_request(kwargs))
            prompt = kwargs["input"][1]["content"]
            answer = "one answer" if "Original request:\none" in prompt else "two answer"
            return responses_view(raw(answer))

    manager, worker = DynamicManager(), DynamicWorker()
    hierarchy = HierarchicalLegion(
        tasks=[HierarchicalTask(name="research", description="research", expected_output="text")],
        manager=agent(manager),
        workers={"researcher": agent(worker)},
    )
    first, second = await asyncio.wait_for(
        asyncio.gather(hierarchy.arun("one"), hierarchy.arun("two")), 5
    )
    assert first.output == "one answer" and second.output == "two answer"
    assert len(first.attempts) == len(second.attempts) == 1
    assert len(manager.calls) == 4 and len(worker.calls) == 2


def test_F19_metadata_logging(caplog):
    hierarchy, _, _ = setup(
        [choose(), revise("private feedback"), '{"action":"accept"}'], ["private output", "done"]
    )
    with caplog.at_level(logging.DEBUG, logger="legion"):
        hierarchy.run("private input")
    records = [
        record for record in caplog.records if record.message == "Hierarchy operation finished"
    ]
    assert len(records) == 5
    assert [record.status for record in records] == [
        "assigned",
        "completed",
        "revision_requested",
        "completed",
        "accepted",
    ]
    assert records[0].worker_name == records[2].worker_name == "researcher"
    assert all(hasattr(record, "usage") and hasattr(record, "status") for record in records)
    rendered = "\n".join(record.getMessage() for record in caplog.records)
    assert all(
        secret not in rendered for secret in ("private feedback", "private output", "private input")
    )
