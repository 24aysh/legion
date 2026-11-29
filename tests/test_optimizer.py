"""Offline v5.3 evaluator–optimizer acceptance checks."""

import asyncio
import logging
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
from conftest import legacy_request, response, responses_view

from legion import (
    LLM,
    Agent,
    ContextBudgetExceededError,
    EvaluatorOptimizer,
    LLMError,
    MaxIterationsError,
    OptimizationConfigurationError,
    OptimizationExecutionError,
    OptimizationLimitError,
    OptimizationProtocolError,
    OrchestrationInputError,
    Task,
    ToolExecutionError,
    tool,
)


def reply(text: str, prompt: int = 2, completion: int = 3):
    return response(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
    )


class ScriptedClient:
    def __init__(self, *events):
        self.events = list(events)
        self.calls = []
        self.responses = SimpleNamespace(create=self.create)

    def next(self, **kwargs):
        self.calls.append(legacy_request(kwargs))
        item = self.events.pop(0)
        if isinstance(item, BaseException):
            raise item
        return responses_view(item)

    def create(self, **kwargs):
        return self.next(**kwargs)


class AsyncScriptedClient(ScriptedClient):
    async def create(self, **kwargs):
        return self.next(**kwargs)


def make_optimizer(writer_client, critic_client, *, max_rounds=3, named=False):
    writer = Agent(
        llm=LLM("m", client=writer_client, async_client=writer_client),
        role="Writer",
        goal="Write well",
    )
    critic = Agent(
        llm=LLM("m", client=critic_client, async_client=critic_client),
        role="Critic",
        goal="Review well",
    )
    task = Task(
        name="article" if named else None,
        description=" Write an answer. ",
        expected_output=" One clear sentence. ",
        agent=writer,
    )
    return EvaluatorOptimizer(task=task, critic=critic, max_rounds=max_rounds)


def user_input(call):
    return call["messages"][1]["content"]


BASE = (
    "Original request:\nExplain vector databases"
    "\n\nTask:\nWrite an answer."
    "\n\nExpected output:\nOne clear sentence."
)
CRITIC_INSTRUCTION = (
    "Review the draft against the original request, task, and expected output. "
    'Reply with only one JSON object with exactly these fields: "accepted" (a boolean) '
    'and "feedback" (a string). If revision is needed, set "accepted" to false and '
    "give specific, actionable feedback. If the draft meets the expected output, "
    'set "accepted" to true; feedback may be empty.'
)
REVISION = (
    "Revise the previous draft to address the feedback. Return the complete revised answer only."
)


def test_I1_configuration_and_readonly():
    writer_client, critic_client = ScriptedClient(reply("draft")), ScriptedClient(reply("{}"))
    value = make_optimizer(writer_client, critic_client)
    assert value.max_rounds == 3
    assert value.task.agent is not value.critic
    with pytest.raises((AttributeError, FrozenInstanceError)):
        value.max_rounds = 4
    for limit in (0, -1, 2.5, True):
        with pytest.raises(OptimizationConfigurationError):
            EvaluatorOptimizer(task=value.task, critic=value.critic, max_rounds=limit)
    for task, critic in (
        ("bad", value.critic),
        (value.task, "bad"),
        (value.task, value.task.agent),
    ):
        with pytest.raises(OptimizationConfigurationError):
            EvaluatorOptimizer(task=task, critic=critic)
    assert not writer_client.calls and not critic_client.calls


def test_I2_I3_I4_I5_first_round_exact_prompts_result_and_usage():
    writer_client = ScriptedClient(reply("draft {x}", 4, 5))
    critic_client = ScriptedClient(reply(' {"accepted": true, "feedback": ""} ', 6, 7))
    optimizer = make_optimizer(writer_client, critic_client)
    for bad in ("", "  ", 3):
        with pytest.raises(OrchestrationInputError):
            optimizer.run(bad)
    assert not writer_client.calls and not critic_client.calls
    result = optimizer.run("Explain vector databases")
    assert user_input(writer_client.calls[0]) == BASE
    critic_expected = "\n\n".join(
        (
            CRITIC_INSTRUCTION,
            "Original request:\nExplain vector databases",
            "Task:\nWrite an answer.",
            "Expected output:\nOne clear sentence.",
            "Draft:\ndraft {x}",
        )
    )
    assert user_input(critic_client.calls[0]) == critic_expected
    assert writer_client.calls[0]["messages"][0]["content"] == optimizer.task.agent.system_prompt
    assert critic_client.calls[0]["messages"][0]["content"] == optimizer.critic.system_prompt
    assert result.output == str(result) == "draft {x}"
    assert len(result.rounds) == 1
    item = result.rounds[0]
    assert item.number == 1 and item.accepted is True and item.feedback == ""
    assert item.writer.task is optimizer.task and item.writer.task_name == "task_1"
    assert item.writer.input == BASE and item.writer.output == result.output
    assert item.critic_input == critic_expected
    assert item.writer.agent_result.output == "draft {x}"
    assert item.critic_result.output.strip().startswith('{"accepted": true')
    assert result.writer_usage.total_tokens == 9
    assert result.critic_usage.total_tokens == 13
    assert result.usage.total_tokens == 22


def test_I6_I14_revisions_only_latest_and_component_usage():
    writer = ScriptedClient(reply("first", 1, 2), reply("second", 3, 4), reply("final", 5, 6))
    critic = ScriptedClient(
        reply('{"accepted":false,"feedback":"change {a}"}', 7, 8),
        reply('{"accepted":false,"feedback":"shorten"}', 9, 10),
        reply('{"accepted":true,"feedback":"looks good"}', 11, 12),
    )
    result = make_optimizer(writer, critic).run("Explain vector databases")
    assert len(result.rounds) == 3 and result.output == "final"
    assert user_input(writer.calls[1]) == "\n\n".join(
        (
            BASE,
            "Previous draft:\nfirst",
            "Critic feedback:\nchange {a}",
            REVISION,
        )
    )
    assert user_input(writer.calls[2]) == "\n\n".join(
        (
            BASE,
            "Previous draft:\nsecond",
            "Critic feedback:\nshorten",
            REVISION,
        )
    )
    assert "change {a}" not in user_input(writer.calls[2])
    assert "first" not in user_input(critic.calls[2])
    assert all(len(call["messages"]) == 2 for call in writer.calls + critic.calls)
    assert result.writer_usage.prompt_tokens == 9
    assert result.writer_usage.completion_tokens == 12
    assert result.critic_usage.prompt_tokens == 27
    assert result.critic_usage.completion_tokens == 30
    assert result.usage.total_tokens == 78


@pytest.mark.parametrize(
    "invalid",
    [
        '```json\n{"accepted":true,"feedback":""}\n```',
        'Here: {"accepted":true,"feedback":""}',
        "[]",
        '{"accepted":true,"feedback":""} {"accepted":true,"feedback":""}',
        "{}",
        '{"accepted":true,"feedback":"","extra":1}',
        '{"accepted":true,"accepted":false,"feedback":"x"}',
        '{"accepted":1,"feedback":""}',
        '{"accepted":"true","feedback":""}',
        '{"accepted":true,"feedback":1}',
        '{"accepted":false,"feedback":"  "}',
    ],
)
def test_I7_I12_invalid_verdict_is_protocol_error(invalid):
    writer, critic = ScriptedClient(reply("draft")), ScriptedClient(reply(invalid))
    with pytest.raises(OptimizationProtocolError) as caught:
        make_optimizer(writer, critic).run("request")
    partial = caught.value.partial_result
    assert caught.value.round_number == 1
    assert partial.rounds == [] and partial.current_writer is not None
    assert partial.current_critic_result is not None
    assert partial.current_critic_input == user_input(critic.calls[0])
    assert partial.output == "draft" and partial.usage.total_tokens == 10
    assert len(writer.calls) == len(critic.calls) == 1


def test_I8_I9_empty_draft_and_limit():
    writer = ScriptedClient(reply(""), reply("second"))
    critic = ScriptedClient(
        reply('{"accepted":false,"feedback":"Add content"}'),
        reply('{"accepted":false,"feedback":"More detail"}'),
    )
    with pytest.raises(OptimizationLimitError) as caught:
        make_optimizer(writer, critic, max_rounds=2).run("request")
    partial = caught.value.partial_result
    assert "Draft:\n" in user_input(critic.calls[0])
    assert len(writer.calls) == len(critic.calls) == 2
    assert len(partial.rounds) == 2 and partial.output == "second"
    assert partial.current_writer is None and partial.current_critic_result is None
    assert partial.usage.total_tokens == 20


def test_I10_I11_I13_execution_errors_keep_cause_and_partial():
    failure = LLMError("hidden")
    writer = ScriptedClient(reply("first"), failure)
    critic = ScriptedClient(reply('{"accepted":false,"feedback":"change"}'))
    with pytest.raises(OptimizationExecutionError) as caught:
        make_optimizer(writer, critic).run("request")
    error = caught.value
    assert error.phase == "writer" and error.round_number == 2
    assert error.__cause__ is failure
    assert len(error.partial_result.rounds) == 1
    assert error.partial_result.output == "first"
    assert error.partial_result.current_writer is None
    assert len(critic.calls) == 1

    failure = ContextBudgetExceededError(20, 10)
    writer, critic = ScriptedClient(reply("draft")), ScriptedClient(failure)
    with pytest.raises(OptimizationExecutionError) as caught:
        make_optimizer(writer, critic).run("request")
    error = caught.value
    assert error.phase == "critic" and error.round_number == 1
    assert error.__cause__ is failure
    assert error.partial_result.current_writer.output == "draft"
    assert error.partial_result.current_critic_input == user_input(critic.calls[0])
    assert error.partial_result.usage.total_tokens == 5


def test_I13_agent_error_subclasses_and_control_signals():
    seed = make_optimizer(
        ScriptedClient(reply("seed")),
        ScriptedClient(reply('{"accepted":true,"feedback":""}')),
    ).task.agent.run("seed")
    failures = (
        LLMError("private"),
        ContextBudgetExceededError(20, 10),
        MaxIterationsError(seed),
        ToolExecutionError("call-1", response=seed.response),
    )
    for failure in failures:
        writer = ScriptedClient(failure)
        critic = ScriptedClient(reply('{"accepted":true,"feedback":""}'))
        with pytest.raises(OptimizationExecutionError) as caught:
            make_optimizer(writer, critic).run("request")
        assert caught.value.__cause__ is failure
        assert caught.value.phase == "writer"
        assert not critic.calls
    for signal in (KeyboardInterrupt(), SystemExit()):
        writer = ScriptedClient(signal)
        critic = ScriptedClient(reply('{"accepted":true,"feedback":""}'))
        with pytest.raises(type(signal)):
            make_optimizer(writer, critic).run("request")
        assert not critic.calls


@pytest.mark.asyncio
async def test_I15_async_parity_and_order():
    writer = AsyncScriptedClient(reply("first"), reply("final"))
    critic = AsyncScriptedClient(
        reply('{"accepted":false,"feedback":"revise"}'),
        reply('{"accepted":true,"feedback":""}'),
    )
    result = await make_optimizer(writer, critic).arun("Explain vector databases")
    sync_writer = ScriptedClient(reply("first"), reply("final"))
    sync_critic = ScriptedClient(
        reply('{"accepted":false,"feedback":"revise"}'),
        reply('{"accepted":true,"feedback":""}'),
    )
    sync_result = make_optimizer(sync_writer, sync_critic).run("Explain vector databases")
    assert result.output == "final" and len(result.rounds) == 2
    assert result.output == sync_result.output
    assert result.usage == sync_result.usage
    assert [(item.accepted, item.feedback) for item in result.rounds] == [
        (item.accepted, item.feedback) for item in sync_result.rounds
    ]
    assert [user_input(call) for call in writer.calls] == [
        user_input(call) for call in sync_writer.calls
    ]
    assert [user_input(call) for call in critic.calls] == [
        user_input(call) for call in sync_critic.calls
    ]
    assert user_input(writer.calls[0]) == BASE
    assert user_input(writer.calls[1]) == "\n\n".join(
        (
            BASE,
            "Previous draft:\nfirst",
            "Critic feedback:\nrevise",
            REVISION,
        )
    )
    assert result.usage.total_tokens == 20


@pytest.mark.asyncio
async def test_I13_async_cancellation_stops_critic():
    started = asyncio.Event()

    class WaitingClient(AsyncScriptedClient):
        async def create(self, **kwargs):
            started.set()
            await asyncio.Event().wait()

    writer, critic = WaitingClient(), AsyncScriptedClient(reply('{"accepted":true,"feedback":""}'))
    running = asyncio.create_task(make_optimizer(writer, critic).arun("request"))
    await asyncio.wait_for(started.wait(), 5)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert not critic.calls


@pytest.mark.asyncio
async def test_I16_concurrent_runs_keep_inputs_and_results_separate():
    class EchoClient:
        def __init__(self, *, critic=False):
            self.critic = critic
            self.responses = SimpleNamespace(create=self.create)

        async def create(self, **kwargs):
            await asyncio.sleep(0)
            text = (
                '{"accepted":true,"feedback":""}' if self.critic else kwargs["input"][1]["content"]
            )
            return responses_view(reply(text))

    writer_client, critic_client = EchoClient(), EchoClient(critic=True)
    optimizer = make_optimizer(writer_client, critic_client)
    first, second = await asyncio.gather(
        optimizer.arun("request one"), optimizer.arun("request two")
    )
    assert "request one" in first.output and "request two" not in first.output
    assert "request two" in second.output and "request one" not in second.output
    assert first.rounds is not second.rounds
    assert first.usage.total_tokens == second.usage.total_tokens == 10


def test_I18_logging_and_repr_are_content_free(caplog):
    writer = ScriptedClient(reply("private draft"))
    critic = ScriptedClient(reply('{"accepted":true,"feedback":"private feedback"}'))
    optimizer = make_optimizer(writer, critic, named=True)
    with caplog.at_level(logging.DEBUG, logger="legion"):
        result = optimizer.run("private request")
    assert any(record.getMessage() == "Optimization round completed" for record in caplog.records)
    assert any(record.getMessage() == "Optimization run finished" for record in caplog.records)
    rendered = caplog.text + repr(optimizer) + repr(result) + repr(result.rounds[0])
    for secret in ("private request", "private draft", "private feedback"):
        assert secret not in rendered


def test_I17_configured_tools_are_preserved():
    @tool
    def inspect(text: str) -> str:
        """Inspect text."""
        return text

    writer = Agent(llm=LLM("m", client=ScriptedClient(reply("draft"))), role="Writer", goal="Write")
    critic_client = ScriptedClient(reply('{"accepted":true,"feedback":""}'))
    critic = Agent(
        llm=LLM("m", client=critic_client), role="Critic", goal="Review", tools=[inspect]
    )
    optimizer = EvaluatorOptimizer(
        task=Task(description="write", expected_output="text", agent=writer), critic=critic
    )
    optimizer.run("request")
    assert len(critic_client.calls[0]["tools"]) == 1
    assert critic_client.calls[0]["tools"][0]["function"]["name"] == "inspect"


def test_I19_public_exports():
    from legion import OptimizationPartialResult, OptimizationResult, OptimizationRound

    assert EvaluatorOptimizer.__module__ == "legion.optimizer"
    assert OptimizationRound.__module__ == "legion.optimizer"
    assert OptimizationResult.__module__ == "legion.optimizer"
    assert OptimizationPartialResult.__module__ == "legion.optimizer"
