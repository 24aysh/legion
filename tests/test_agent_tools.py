"""C7-C28: offline tool loops through the public Agent and LLM boundaries."""

import asyncio
import logging
from types import SimpleNamespace

import openai
import pytest
from conftest import FakeAsyncClient, FakeClient, legacy_request, response, responses_view
from pydantic import BaseModel
from test_errors import sdk_error

from legion import (
    LLM,
    Agent,
    AgentConfigurationError,
    InvalidMessageError,
    MaxIterationsError,
    MaxToolCallsError,
    Message,
    RateLimitError,
    ToolCall,
    ToolCallError,
    ToolExecutionError,
    tool,
)


def tool_reply(*calls):
    wire = [
        SimpleNamespace(
            id=call_id,
            type="function",
            function=SimpleNamespace(name=name, arguments=arguments),
        )
        for call_id, name, arguments in calls
    ]
    return response(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=wire),
                finish_reason="tool_calls",
            )
        ]
    )


def final(text="done"):
    return response(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")]
    )


class ScriptedClient(FakeClient):
    def __init__(self, *replies):
        super().__init__()
        self.replies = list(replies)

    def create(self, **kwargs):
        self.calls.append(legacy_request(kwargs))
        result = self.replies.pop(0)
        if isinstance(result, Exception):
            raise result
        return responses_view(result)


class ScriptedAsyncClient(FakeAsyncClient):
    def __init__(self, *replies):
        super().__init__()
        self.replies = list(replies)

    async def create(self, **kwargs):
        self.calls.append(legacy_request(kwargs))
        return responses_view(self.replies.pop(0))


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def agent(client, tools=(add,), **config):
    return Agent(
        llm=LLM("m", client=client, async_client=client),
        role="Analyst",
        goal="Help",
        tools=tools,
        **config,
    )


def test_C7_C8_C9_configuration_and_no_tools():
    client = ScriptedClient(final())
    plain = agent(client, tools=None)
    assert plain.tools == ()
    assert plain.max_iterations == 8 and plain.max_tool_calls == 32
    assert plain.run("hi").iterations == 1
    assert "tools" not in client.calls[0]
    assert "Persona:" not in plain.system_prompt
    for invalid in (0, -1, 2.5, True, "2"):
        with pytest.raises(AgentConfigurationError):
            agent(client, max_iterations=invalid)
        with pytest.raises(AgentConfigurationError):
            agent(client, max_tool_calls=invalid)
    for invalid_tools in ([add, add], [lambda: None]):
        with pytest.raises(AgentConfigurationError):
            agent(client, tools=invalid_tools)


def test_C10_C11_C20_round_trip():
    client = ScriptedClient(tool_reply(("c1", "add", '{"a":2,"b":3}')), final("five"))
    result = agent(client).run("2+3?")
    assert result.output == "five"
    assert result.iterations == 2 and len(result.steps) == 2
    assert result.usage.total_tokens == 10
    assert result.response.raw is client.result or result.response.content == "five"
    assert len(result.steps[0].tool_executions) == 1
    assert result.steps[0].tool_executions[0].output == "5"
    assert result.steps[1].tool_executions == []
    assert result.messages == [
        Message(role="system", content="You are Analyst.\n\nYour goal: Help"),
        Message(role="user", content="2+3?"),
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="c1", name="add", arguments='{"a":2,"b":3}')],
            response_items=result.steps[0].response.output_items,
        ),
        Message(role="tool", tool_call_id="c1", content="5"),
    ]
    assert client.calls[1]["messages"][2] == {
        "type": "function_call",
        "call_id": "c1",
        "name": "add",
        "arguments": '{"a":2,"b":3}',
    }
    assert client.calls[1]["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "5"}
    assert client.calls[0]["tools"] == client.calls[1]["tools"]
    assert client.calls[0]["tools"][0]["function"]["name"] == "add"


def test_C12_sequential_batch_and_c14_coercion():
    seen = []

    @tool
    def record(x: int) -> int:
        """Record an integer."""
        seen.append(x)
        return x

    client = ScriptedClient(
        tool_reply(
            ("a", "record", '{"x":"5"}'),
            ("b", "record", '{"x":6}'),
            ("c", "record", '{"x":7}'),
        ),
        final(),
    )
    result = agent(client, tools=[record]).run("go")
    assert seen == [5, 6, 7]
    assert [item.tool_call_id for item in result.steps[0].tool_executions] == ["a", "b", "c"]
    assert [
        item["tool_call_id"] for item in client.calls[1]["messages"] if item.get("role") == "tool"
    ] == ["a", "b", "c"]


def test_C3_nested_model_reaches_tool_as_model():
    class Item(BaseModel):
        count: int

    received = []

    @tool
    def inspect_item(item: Item) -> int:
        """Inspect a validated item."""
        received.append(item)
        return item.count

    client = ScriptedClient(
        tool_reply(("id", "inspect_item", '{"item":{"count":"5"}}')),
        final(),
    )
    result = agent(client, tools=[inspect_item]).run("go")
    assert received == [Item(count=5)]
    assert result.steps[0].tool_executions[0].output == "5"


@pytest.mark.parametrize(
    "arguments", ["{", "[]", '{"x":1}', '{"a":1,"b":2,"extra":3}', '{"a":"no","b":2}']
)
def test_C14_invalid_batch_has_no_effect(arguments):
    touched = []

    @tool
    def mark(a: int, b: int) -> int:
        """Mark a value."""
        touched.append(a)
        return a + b

    client = ScriptedClient(
        tool_reply(
            ("first", "mark", '{"a":1,"b":2}'),
            ("bad", "mark", arguments),
        )
    )
    with pytest.raises(ToolCallError) as caught:
        agent(client, tools=[mark]).run("go")
    assert caught.value.tool_call_id == "bad"
    assert caught.value.reason == "invalid_arguments"
    assert touched == [] and len(client.calls) == 1


def test_C15_unknown_and_duplicate_ids():
    client = ScriptedClient(tool_reply(("id", "missing", "{}")))
    with pytest.raises(ToolCallError) as caught:
        agent(client).run("go")
    assert caught.value.reason == "unknown_tool"
    client = ScriptedClient(
        tool_reply(("id", "add", '{"a":1,"b":2}'), ("id", "add", '{"a":3,"b":4}'))
    )
    with pytest.raises(ToolCallError):
        agent(client).run("go")


def test_C16_C17_tool_failure_and_outputs():
    failure = ValueError("boom")

    @tool
    def fail() -> str:
        """Fail deliberately."""
        raise failure

    client = ScriptedClient(tool_reply(("id", "fail", "{}")))
    with pytest.raises(ToolExecutionError) as caught:
        agent(client, tools=[fail]).run("go")
    assert caught.value.__cause__ is failure and len(client.calls) == 1
    assert "boom" not in str(caught.value)

    @tool
    def wrong() -> object:
        """Return an unsupported object."""
        return object()

    client = ScriptedClient(tool_reply(("id", "wrong", "{}")))
    with pytest.raises(ToolExecutionError):
        agent(client, tools=[wrong]).run("go")


@pytest.mark.parametrize(
    "value,expected",
    [
        ("plain", "plain"),
        (7, "7"),
        ({"b": 2, "a": 1}, '{"a":1,"b":2}'),
        (None, "null"),
    ],
)
def test_C17_serialized_outputs(value, expected):
    @tool
    def produce() -> object:
        """Produce one value."""
        return value

    client = ScriptedClient(tool_reply(("id", "produce", "{}")), final())
    result = agent(client, tools=[produce]).run("go")
    assert result.steps[0].tool_executions[0].output == expected


def test_C17_pydantic_output():
    class Value(BaseModel):
        number: int

    @tool
    def produce() -> Value:
        """Produce a model."""
        return Value(number=5)

    client = ScriptedClient(tool_reply(("id", "produce", "{}")), final())
    assert agent(client, tools=[produce]).run("go").steps[0].tool_executions[0].output == (
        '{"number":5}'
    )


def test_C21_later_provider_error_propagates():
    error = sdk_error(openai.RateLimitError, 429)
    client = ScriptedClient(tool_reply(("id", "add", '{"a":2,"b":3}')), error)
    with pytest.raises(RateLimitError) as caught:
        agent(client).run("go")
    assert caught.value.__cause__ is error
    assert len(client.calls) == 2


def test_C18_C19_C26_limits():
    calls = []

    @tool
    def mark(x: int) -> int:
        """Mark an integer."""
        calls.append(x)
        return x

    client = ScriptedClient(
        tool_reply(("1", "mark", '{"x":1}')),
        tool_reply(("2", "mark", '{"x":2}')),
        tool_reply(("3", "mark", '{"x":3}')),
    )
    with pytest.raises(MaxIterationsError) as caught:
        agent(client, tools=[mark], max_iterations=10).run("go", max_iterations=3)
    assert len(client.calls) == 3 and calls == [1, 2]
    assert caught.value.result.iterations == 3
    assert caught.value.result.usage.total_tokens == 15
    assert caught.value.result.steps[-1].tool_executions == []
    client = ScriptedClient(tool_reply(("a", "mark", '{"x":1}'), ("b", "mark", '{"x":2}')))
    with pytest.raises(MaxToolCallsError) as limited:
        agent(client, tools=[mark]).run("go", max_tool_calls=1)
    assert len(client.calls) == 1 and calls == [1, 2]
    assert limited.value.result.iterations == 1


def test_C18_final_answer_on_last_allowed_request():
    client = ScriptedClient(tool_reply(("id", "add", '{"a":2,"b":3}')), final("five"))
    result = agent(client, max_iterations=2).run("go")
    assert result.output == "five" and result.iterations == 2
    assert len(client.calls) == 2


def test_C22_C23_message_and_response_contract():
    client = ScriptedClient(final())
    with pytest.raises(InvalidMessageError):
        LLM("m", client=client).complete([{"role": "tool", "content": "x"}])
    assert client.calls == []
    result = LLM("m", client=client).complete([Message(role="user", content="hi")])
    assert result.tool_calls == [] and result.finish_reason == "stop"
    assert client.calls[0]["messages"] == [{"role": "user", "content": "hi"}]


def test_C24_safe_logging(caplog):
    client = ScriptedClient(tool_reply(("id", "add", '{"a":2,"b":3}')), final("private output"))
    with caplog.at_level(logging.DEBUG, logger="legion"):
        result = agent(client).run("private question")
    rendered = repr(result) + caplog.text
    for secret in ("private question", "private output", '{"a":2,"b":3}', "id"):
        assert secret not in rendered


async def test_C13_C27_async_path_and_mode_validation():
    @tool
    async def async_add(a: int, b: int) -> int:
        """Add asynchronously."""
        return a + b

    client = ScriptedAsyncClient(tool_reply(("id", "async_add", '{"a":2,"b":3}')), final())
    runner = agent(client, tools=[async_add])
    with pytest.raises(AgentConfigurationError):
        runner.run("hi")
    assert client.calls == []
    assert (await runner.arun("hi")).steps[0].tool_executions[0].output == "5"
    with pytest.raises(AgentConfigurationError):
        await agent(ScriptedClient(final())).arun("hi", max_iterations=0)


async def test_C27_async_tool_cancellation():
    started = asyncio.Event()

    @tool
    async def wait() -> str:
        """Wait until cancelled."""
        started.set()
        await asyncio.Event().wait()
        return "unreachable"

    client = ScriptedAsyncClient(tool_reply(("id", "wait", "{}")))
    task = asyncio.create_task(agent(client, tools=[wait]).arun("go"))
    try:
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(client.calls) == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_C27_async_model_cancellation():
    started = asyncio.Event()
    client = FakeAsyncClient()

    async def create(**kwargs):
        client.calls.append(kwargs)
        started.set()
        await asyncio.Event().wait()

    client.responses.create = create
    task = asyncio.create_task(agent(client, tools=None).arun("go"))
    try:
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(client.calls) == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_C27_concurrent_runs_isolated():
    @tool
    async def echo(value: str) -> str:
        """Echo text."""
        await asyncio.sleep(0)
        return value

    class ConcurrentClient(FakeAsyncClient):
        async def create(self, **kwargs):
            self.calls.append(legacy_request(kwargs))
            user = kwargs["input"][1]["content"]
            if len(kwargs["input"]) == 2:
                return responses_view(tool_reply((user, "echo", '{"value":"' + user + '"}')))
            return responses_view(final(user))

    client = ConcurrentClient()
    runner = agent(client, tools=[echo])
    first, second = await asyncio.gather(runner.arun("first"), runner.arun("second"))
    assert first.output == "first" and second.output == "second"
    assert first.messages[-1].content == "first"
    assert second.messages[-1].content == "second"
    assert first.iterations == second.iterations == 2


def test_C25_old_exports_and_new_models():
    from legion import AgentResult, FinishReason, Message, Role, Usage

    assert AgentResult is not None and Message is not None and Usage is not None
    role: Role = "tool"
    reason: FinishReason = "tool_calls"
    assert role == "tool" and reason == "tool_calls"
