"""D8-D10/D13: count and compact through the official SDK's HTTP transport."""

import json

import httpx
import openai
import pytest

from legion import LLM, Agent, ContextPolicy, Conversation, Message, RateLimitError


def test_D8_D10_D13_real_sdk_transport(monkeypatch):
    requests = []
    clients = []
    original = openai.OpenAI

    def handler(request):
        requests.append(request)
        path = request.url.path
        if path.endswith("/input_tokens"):
            return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 5})
        if path.endswith("/compact"):
            return httpx.Response(
                200,
                json={
                    "id": "compact-1",
                    "object": "response.compaction",
                    "output": [{"type": "compaction", "encrypted_content": "cipher", "id": "co-1"}],
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "resp-1",
                "object": "response",
                "created_at": 1,
                "model": "m",
                "status": "completed",
                "output": [
                    {
                        "id": "msg-1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "done", "annotations": []}],
                    }
                ],
                "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
            },
        )

    def factory(**kwargs):
        client = original(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler))
        )
        clients.append(client)
        return client

    monkeypatch.setattr(openai, "OpenAI", factory)
    llm = LLM("m", api_key="secret", base_url="https://example.invalid/v1")
    assert llm.count_input_tokens([Message(role="user", content="hi")]) == 5
    agent = Agent(llm=llm, role="Helper", goal="Answer", context=ContextPolicy(100, 10))
    result = agent.run("hi", conversation=Conversation())
    assert result.conversation is not None
    compacted = agent.compact(result.conversation)
    assert compacted.conversation.items[0]["type"] == "compaction"
    paths = [request.url.path for request in requests]
    assert paths == [
        "/v1/responses/input_tokens",
        "/v1/responses/input_tokens",
        "/v1/responses",
        "/v1/responses/input_tokens",
        "/v1/responses/compact",
        "/v1/responses/input_tokens",
    ]
    assert json.loads(requests[4].content)["input"] == list(result.conversation.items)
    assert all(client.is_closed() for client in clients)


@pytest.mark.asyncio
async def test_D8_D10_D18_async_sdk_transport(monkeypatch):
    requests = []
    clients = []
    original = openai.AsyncOpenAI

    async def handler(request):
        requests.append(request)
        if request.url.path.endswith("/input_tokens"):
            return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 7})
        if request.url.path == "/v1/responses":
            return httpx.Response(
                200,
                json={
                    "id": "async-response",
                    "object": "response",
                    "created_at": 1,
                    "model": "m",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "done", "annotations": []}],
                        }
                    ],
                    "usage": {"input_tokens": 7, "output_tokens": 1, "total_tokens": 8},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "compact-async",
                "object": "response.compaction",
                "output": [{"type": "compaction", "encrypted_content": "cipher", "id": "co-2"}],
            },
        )

    def factory(**kwargs):
        client = original(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        clients.append(client)
        return client

    monkeypatch.setattr(openai, "AsyncOpenAI", factory)
    llm = LLM("m", api_key="secret", base_url="https://example.invalid/v1")
    assert await llm.acount_input_tokens([Message(role="user", content="hi")]) == 7
    agent = Agent(llm=llm, role="Helper", goal="Answer", context=ContextPolicy(100, 10))
    run = await agent.arun("hi", conversation=Conversation())
    assert run.conversation is not None
    compacted = await agent.acompact(run.conversation)
    assert compacted.conversation.items == (
        {"type": "compaction", "encrypted_content": "cipher", "id": "co-2"},
    )
    assert [request.url.path for request in requests] == [
        "/v1/responses/input_tokens",
        "/v1/responses/input_tokens",
        "/v1/responses",
        "/v1/responses/input_tokens",
        "/v1/responses/compact",
        "/v1/responses/input_tokens",
    ]
    assert all(client.is_closed() for client in clients)


def test_D10_count_endpoint_maps_sdk_error(monkeypatch):
    original = openai.OpenAI
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(429, json={"error": {"message": "private-provider-text"}})

    def factory(**kwargs):
        return original(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    monkeypatch.setattr(openai, "OpenAI", factory)
    with pytest.raises(RateLimitError) as caught:
        LLM("m", api_key="secret").count_input_tokens([Message(role="user", content="hi")])
    assert isinstance(caught.value.__cause__, openai.RateLimitError)
    assert "private-provider-text" not in str(caught.value)
    assert len(requests) == 1
