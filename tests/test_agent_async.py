"""One-shot execution and failure behavior through the public Agent API."""

import asyncio

import httpx
import openai
import pytest
from conftest import FakeAsyncClient, FakeClient, legacy_request, response, responses_view
from test_errors import sdk_error

from legion import (
    LLM,
    Agent,
    AgentError,
    AuthenticationError,
    BadRequestError,
    ConfigurationError,
    InvalidMessageError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    RateLimitError,
)


def make_agent(*, client=None, async_client=None) -> Agent:
    return Agent(
        llm=LLM("m", client=client, async_client=async_client), role="Analyst", goal="Help"
    )


async def test_B7_sync_async_parity():
    sync, asynchronous = FakeClient(), FakeAsyncClient()
    agent = make_agent(client=sync, async_client=asynchronous)
    sync_result = agent.run("hi")
    async_result = await agent.arun("hi")
    assert sync_result.model_dump() == async_result.model_dump()
    assert sync.calls == asynchronous.calls
    assert len(sync.calls) == len(asynchronous.calls) == 1


def test_B8_B9_stateless_and_single_call():
    client = FakeClient()
    agent = make_agent(client=client)
    assert agent.run("first").messages[1].content == "first"
    assert agent.run("second").messages[1].content == "second"
    assert len(client.calls) == 2
    assert client.calls[0]["messages"][1]["content"] == "first"
    assert client.calls[1]["messages"] == [
        {"role": "system", "content": agent.system_prompt},
        {"role": "user", "content": "second"},
    ]


@pytest.mark.parametrize("reason", ["length", "content_filter", "tool_calls"])
def test_B9_B12_nonfinal_sync(reason: str):
    raw = response()
    raw.choices[0].finish_reason = reason
    raw.choices[0].message.content = "partial"
    client = FakeClient(raw)
    with pytest.raises(
        AgentError, match="^Agent did not produce a complete response\\.$"
    ) as caught:
        make_agent(client=client).run("hi")
    assert caught.value.response is not None
    assert caught.value.response.raw is raw
    assert caught.value.response.content == "partial"
    assert caught.value.response.finish_reason == ("other" if reason == "tool_calls" else reason)
    assert len(client.calls) == 1


@pytest.mark.parametrize("reason", ["length", "content_filter", "tool_calls"])
async def test_B9_B12_nonfinal_async(reason: str):
    raw = response()
    raw.choices[0].finish_reason = reason
    client = FakeAsyncClient(raw)
    with pytest.raises(AgentError) as caught:
        await make_agent(async_client=client).arun("hi")
    assert caught.value.response is not None
    assert caught.value.response.raw is raw
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "error,expected",
    [
        (sdk_error(openai.AuthenticationError, 401), AuthenticationError),
        (sdk_error(openai.RateLimitError, 429), RateLimitError),
        (
            openai.APITimeoutError(request=httpx.Request("POST", "https://example.invalid")),
            LLMTimeoutError,
        ),
        (
            openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid")),
            LLMConnectionError,
        ),
        (sdk_error(openai.BadRequestError), BadRequestError),
        (sdk_error(openai.InternalServerError, 500), LLMError),
    ],
)
def test_B9_B13_llm_errors_pass_through(error, expected):
    client = FakeClient(error=error)
    with pytest.raises(expected) as direct:
        LLM("m", client=FakeClient(error=error)).complete([{"role": "user", "content": "hi"}])
    with pytest.raises(expected) as via_agent:
        make_agent(client=client).run("hi")
    assert type(via_agent.value) is expected
    assert via_agent.value.__cause__ is error
    assert str(via_agent.value) == str(direct.value)
    assert len(client.calls) == 1


def test_B13_configuration_error_passes_through():
    agent = make_agent(async_client=FakeAsyncClient())
    with pytest.raises(ConfigurationError) as caught:
        agent.run("hi")
    assert type(caught.value) is ConfigurationError


@pytest.mark.parametrize("invalid", [None, 1, "", "  \n"])
async def test_B7_B9_B10_async_invalid_input(invalid: object):
    client = FakeAsyncClient()
    with pytest.raises(InvalidMessageError):
        await make_agent(async_client=client).arun(invalid)
    assert client.calls == []


async def test_B14_async_cancellation():
    started = asyncio.Event()
    client = FakeAsyncClient()

    async def create(**kwargs):
        client.calls.append(kwargs)
        started.set()
        await asyncio.Event().wait()

    client.responses.create = create
    task = asyncio.create_task(make_agent(async_client=client).arun("hi"))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.done()
        assert len(client.calls) == 1
        assert not client.closed
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_B15_concurrent_async_runs_are_isolated():
    entered = {key: asyncio.Event() for key in ("first", "second")}
    release = asyncio.Event()
    client = FakeAsyncClient()

    async def create(**kwargs):
        client.calls.append(legacy_request(kwargs))
        user_input = kwargs["input"][1]["content"]
        entered[user_input].set()
        await release.wait()
        raw = response()
        raw.choices[0].message.content = f"answer to {user_input}"
        return responses_view(raw)

    client.responses.create = create
    agent = make_agent(async_client=client)
    first = asyncio.create_task(agent.arun("first"))
    second = asyncio.create_task(agent.arun("second"))
    try:
        await asyncio.wait_for(
            asyncio.gather(*(event.wait() for event in entered.values())), timeout=5
        )
        release.set()
        first_result, second_result = await asyncio.wait_for(
            asyncio.gather(first, second), timeout=5
        )
        assert first_result.output == "answer to first"
        assert second_result.output == "answer to second"
        assert first_result.messages[1].content == "first"
        assert second_result.messages[1].content == "second"
        assert len(client.calls) == 2
    finally:
        first.cancel()
        second.cancel()
        await asyncio.gather(first, second, return_exceptions=True)
