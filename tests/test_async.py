import asyncio

import httpx
import openai
import pytest
from conftest import FakeAsyncClient, FakeClient, response
from test_errors import sdk_error
from test_transport import MESSAGES, PAYLOAD

from legion import LLM, ConfigurationError, InvalidMessageError, LLMError


async def test_A13_partial_injection():
    with pytest.raises(ConfigurationError):
        await LLM("m", client=FakeClient()).acomplete(MESSAGES)
    with pytest.raises(ConfigurationError):
        LLM("m", async_client=FakeAsyncClient()).complete(MESSAGES)


@pytest.mark.parametrize("status", [200, 400, 429, 500])
async def test_A2_A12_A16_A17_A20_async_transport(monkeypatch, status):
    original = openai.AsyncOpenAI
    settings, clients, requests = [], [], []

    async def handler(request):
        requests.append(request)
        return httpx.Response(
            status, json=PAYLOAD if status == 200 else {"error": {"message": "x"}}
        )

    def factory(**kwargs):
        settings.append(kwargs)
        client = original(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        clients.append(client)
        return client

    monkeypatch.setattr(openai, "AsyncOpenAI", factory)
    llm = LLM("m", api_key="sentinel", base_url="https://example.invalid/v1")
    if status == 200:
        assert (await llm.acomplete(MESSAGES)).content == "hello"
    else:
        with pytest.raises(LLMError):
            await llm.acomplete(MESSAGES)
    assert len(requests) == 1
    assert settings == [
        {"api_key": "sentinel", "max_retries": 0, "base_url": "https://example.invalid/v1"}
    ]
    assert clients[0].is_closed()


async def test_A20_owned_cancellation(monkeypatch):
    original = openai.AsyncOpenAI
    started = asyncio.Event()
    clients = []

    async def handler(request):
        started.set()
        await asyncio.Event().wait()

    def factory(**kwargs):
        client = original(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        clients.append(client)
        return client

    monkeypatch.setattr(openai, "AsyncOpenAI", factory)
    task = asyncio.create_task(LLM("m", api_key="sentinel").acomplete(MESSAGES))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert clients[0].is_closed()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_A20_borrowed_cancellation():
    started = asyncio.Event()
    client = FakeAsyncClient()

    async def create(**kwargs):
        started.set()
        await asyncio.Event().wait()

    client.chat.completions.create = create
    task = asyncio.create_task(LLM("m", async_client=client).acomplete(MESSAGES))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not client.closed
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize(
    "invalid", [[], [{"role": "tool", "content": "x"}], [{"role": "user", "content": 1}]]
)
async def test_A4_async_validation(invalid):
    client = FakeAsyncClient()
    with pytest.raises(InvalidMessageError):
        await LLM("m", async_client=client).acomplete(invalid)
    assert not client.calls


async def test_A5_A6_A7_A8_A18_A23_async_configuration(caplog):
    import logging

    client = FakeAsyncClient()
    llm = LLM("m", async_client=client, temperature=0.2, max_tokens=10, user="first")
    with caplog.at_level(logging.DEBUG, logger="legion"):
        await llm.acomplete(MESSAGES, temperature=None, user="second", timeout=2)
    assert client.calls[0] == {
        "model": "m",
        "max_completion_tokens": 10,
        "user": "second",
        "timeout": 2,
        "messages": MESSAGES,
    }
    await llm.acomplete(MESSAGES)
    assert client.calls[1]["temperature"] == 0.2 and client.calls[1]["user"] == "first"
    assert caplog.records[0].message_count == 1
    assert caplog.records[0].usage["total_tokens"] == 5
    assert not client.closed


@pytest.mark.parametrize("reason", ["stop", "length", "content_filter", "tool_calls", None])
async def test_A9_A10_A11_async_normalization(reason):
    raw = response(usage=None)
    raw.choices[0].message.content = None
    raw.choices[0].finish_reason = reason
    result = await LLM("m", async_client=FakeAsyncClient(raw)).acomplete(MESSAGES)
    assert result.content == "" and result.usage.total_tokens == 0
    assert result.finish_reason == (
        reason if reason in ("stop", "length", "content_filter", "tool_calls") else "other"
    )


async def test_A22_async_malformed():
    with pytest.raises(LLMError):
        await LLM("m", async_client=FakeAsyncClient(response(choices=[]))).acomplete(MESSAGES)


@pytest.mark.parametrize(
    "error",
    [
        sdk_error(openai.AuthenticationError, 401),
        sdk_error(openai.PermissionDeniedError, 403),
        sdk_error(openai.RateLimitError, 429),
        sdk_error(openai.BadRequestError),
        sdk_error(openai.NotFoundError, 404),
        sdk_error(openai.UnprocessableEntityError, 422),
        sdk_error(openai.InternalServerError, 500),
        sdk_error(openai.BadRequestError, code="context_length_exceeded"),
        openai.APITimeoutError(request=httpx.Request("POST", "https://example.invalid")),
        openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid")),
    ],
)
async def test_A12_A15_async_errors(error):
    with pytest.raises(LLMError) as synchronous:
        LLM("m", client=FakeClient(error=error)).complete(MESSAGES)
    with pytest.raises(type(synchronous.value)) as asynchronous:
        await LLM("m", async_client=FakeAsyncClient(error=error)).acomplete(MESSAGES)
    assert asynchronous.value.__cause__ is error
    assert str(asynchronous.value) == str(synchronous.value)
