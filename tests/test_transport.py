import json

import httpx
import openai
import pytest

from legion import LLM, ConfigurationError, InvalidMessageError, LLMError

PAYLOAD = {
    "id": "chatcmpl-wire",
    "object": "chat.completion",
    "created": 1,
    "model": "wire-model",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "hello"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
}
MESSAGES = [{"role": "user", "content": "hi"}]


def install_transport(monkeypatch, handler):
    original = openai.OpenAI
    settings, clients = [], []

    def factory(**kwargs):
        settings.append(kwargs)
        client = original(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler))
        )
        clients.append(client)
        return client

    monkeypatch.setattr(openai, "OpenAI", factory)
    return settings, clients


def test_A14_A16_A17_A20_A21_wire(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=PAYLOAD)

    settings, clients = install_transport(monkeypatch, handler)
    monkeypatch.setenv("OPENAI_API_KEY", "environment-sentinel")
    llm = LLM("m", base_url="https://example.invalid/v1", max_tokens=32, timeout=3)
    result = llm.complete(MESSAGES)
    assert result.content == "hello"
    assert settings == [
        {
            "api_key": "environment-sentinel",
            "max_retries": 0,
            "base_url": "https://example.invalid/v1",
        }
    ]
    assert str(requests[0].url) == "https://example.invalid/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer environment-sentinel"
    assert json.loads(requests[0].content) == {
        "model": "m",
        "messages": MESSAGES,
        "max_completion_tokens": 32,
    }
    assert requests[0].extensions["timeout"]["read"] == 3
    assert clients[0].is_closed()
    LLM("m", api_key="explicit-sentinel").complete(MESSAGES)
    assert settings[1]["api_key"] == "explicit-sentinel"
    assert clients[1].is_closed()


def test_A4_invalid_before_client_creation(monkeypatch):
    def forbidden(**kwargs):
        pytest.fail("client must not be constructed")

    monkeypatch.setattr(openai, "OpenAI", forbidden)
    with pytest.raises(InvalidMessageError):
        LLM("m", api_key="sentinel").complete([])


@pytest.mark.parametrize("key", ["", " "])
def test_A14_empty_explicit_key(key, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "valid")
    with pytest.raises(ConfigurationError):
        LLM("m", api_key=key)


@pytest.mark.parametrize("status", [429, 500])
def test_A17_A20_retryable_error_single_attempt(monkeypatch, status):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(status, json={"error": {"message": "retryable"}})

    settings, clients = install_transport(monkeypatch, handler)
    with pytest.raises(LLMError):
        LLM("m", api_key="sentinel").complete(MESSAGES)
    assert len(requests) == 1 and settings[0]["max_retries"] == 0
    assert clients[0].is_closed()
