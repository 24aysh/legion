"""C22-C23: real SDK wire translation through a local HTTP transport."""

import json

import httpx
import openai
import pytest

from legion import LLM, Agent, ConfigurationError, InvalidMessageError, Message, ToolCall, tool


@tool
def add(a: int, b: int) -> int:
    """Add integers."""
    return a + b


TOOL_RESPONSE = {
    "id": "resp-tools",
    "object": "response",
    "created_at": 1,
    "model": "reported",
    "status": "completed",
    "output": [
        {
            "id": "fc-1",
            "type": "function_call",
            "status": "completed",
            "call_id": "call-1",
            "name": "add",
            "arguments": '{"a":2,"b":3}',
        }
    ],
    "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5},
}
FINAL_RESPONSE = {
    **TOOL_RESPONSE,
    "output": [
        {
            "id": "msg-1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "five", "annotations": []}],
        }
    ],
}


def expected_tools():
    return [
        {
            "type": "function",
            "name": "add",
            "description": "Add integers.",
            "parameters": add.parameters,
            "strict": False,
        }
    ]


def tool_messages():
    return [
        Message(role="system", content="Help"),
        Message(role="user", content="2+3"),
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(id="call-1", name="add", arguments='{"a":2,"b":3}')],
        ),
        Message(role="tool", content="5", tool_call_id="call-1"),
    ]


def test_C22_C23_sync_wire(monkeypatch):
    original = openai.OpenAI
    requests, clients = [], []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=TOOL_RESPONSE if len(requests) == 1 else FINAL_RESPONSE)

    def factory(**kwargs):
        client = original(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler))
        )
        clients.append(client)
        return client

    monkeypatch.setattr(openai, "OpenAI", factory)
    llm = LLM("m", api_key="sentinel", base_url="https://example.invalid/v1")
    first = llm.complete([Message(role="user", content="2+3")], tools=[add])
    assert first.finish_reason == "tool_calls"
    assert first.tool_calls == [ToolCall(id="call-1", name="add", arguments='{"a":2,"b":3}')]
    second = llm.complete(tool_messages(), tools=[add])
    assert second.content == "five"
    assert requests[0]["tools"] == requests[1]["tools"] == expected_tools()
    assert requests[1]["input"] == [
        {"role": "system", "content": "Help"},
        {"role": "user", "content": "2+3"},
        {"type": "function_call", "call_id": "call-1", "name": "add", "arguments": '{"a":2,"b":3}'},
        {"type": "function_call_output", "call_id": "call-1", "output": "5"},
    ]
    assert len(clients) == 2 and all(client.is_closed() for client in clients)


def test_responses_reasoning_items_replayed_for_tool_turn(monkeypatch):
    original = openai.OpenAI
    requests = []
    first = {
        **TOOL_RESPONSE,
        "output": [{"id": "rs-1", "type": "reasoning", "summary": []}, *TOOL_RESPONSE["output"]],
    }

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=first if len(requests) == 1 else FINAL_RESPONSE)

    def factory(**kwargs):
        return original(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    monkeypatch.setattr(openai, "OpenAI", factory)
    result = Agent(
        llm=LLM("m", api_key="sentinel"), role="Calculator", goal="Add", tools=[add]
    ).run("2+3")
    assert result.output == "five" and result.iterations == 2
    assert requests[0]["store"] is False and requests[1]["store"] is False
    assert [item["type"] for item in requests[1]["input"][2:]] == [
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    assert requests[1]["input"][-1] == {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": "5",
    }


async def test_C23_async_wire(monkeypatch):
    original = openai.AsyncOpenAI
    requests, clients = [], []

    async def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=TOOL_RESPONSE)

    def factory(**kwargs):
        client = original(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        clients.append(client)
        return client

    monkeypatch.setattr(openai, "AsyncOpenAI", factory)
    result = await LLM("m", api_key="sentinel").acomplete(tool_messages(), tools=[add])
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls[0].id == "call-1"
    assert requests[0]["tools"] == expected_tools()
    assert requests[0]["input"][-1] == {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": "5",
    }
    assert clients[0].is_closed()


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "tool", "content": "x"}],
        [{"role": "user", "content": "x", "tool_calls": []}],
        [{"role": "assistant", "content": "", "tool_call_id": "id"}],
    ],
)
def test_C22_invalid_combinations(messages):
    with pytest.raises(InvalidMessageError):
        LLM("m", client=object()).complete(messages)


def test_C11_invalid_tool_declarations_fail_before_client_call():
    class Client:
        def __init__(self):
            self.calls = 0

        @property
        def chat(self):
            self.calls += 1
            raise AssertionError("Client must not be accessed")

    client = Client()
    llm = LLM("m", client=client)
    for invalid in (0, "add", [object()], [add, add]):
        with pytest.raises(ConfigurationError):
            llm.complete([Message(role="user", content="hi")], tools=invalid)
    assert client.calls == 0


@pytest.mark.parametrize(
    "option", [{"stop": "x"}, {"seed": 1}, {"n": 2}, {"max_completion_tokens": 5}, {"store": True}]
)
def test_responses_rejects_legacy_or_stateful_options(option):
    with pytest.raises(ConfigurationError):
        LLM("m", client=object(), **option)
