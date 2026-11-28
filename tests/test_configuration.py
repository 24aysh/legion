from copy import deepcopy

import pytest
from conftest import FakeClient

from legion import LLM, ConfigurationError, InvalidMessageError, Message

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "messages",
    [
        [],
        "hi",
        b"hi",
        [3],
        [{"role": "tool", "content": "x"}],
        [{"role": "user", "content": 1}],
        [{"role": "user"}],
        [{"role": "user", "content": "x", "extra": 1}],
    ],
)
def test_A4_invalid_messages(messages):
    client = FakeClient()
    with pytest.raises(InvalidMessageError):
        LLM("m", client=client).complete(messages)
    assert client.calls == []


def test_A4_mutated_message():
    message = Message(role="user", content="hi")
    message.content = 4
    with pytest.raises(InvalidMessageError):
        LLM("m", client=FakeClient()).complete([message])


def test_A5_A6_A7_A8_A23_merging():
    client = FakeClient()
    messages = deepcopy(MESSAGES)
    extras = {"metadata": {"nested": None}}
    llm = LLM("m", client=client, temperature=0.2, max_tokens=100, user="u1", **extras)
    llm.complete(messages, temperature=0.9, user="u2", top_p=None)
    first = client.calls[0]
    assert first["temperature"] == 0.9
    assert first["user"] == "u2"
    assert first["max_completion_tokens"] == 100
    assert "max_tokens" not in first and "top_p" not in first
    assert first["metadata"] == {"nested": None}
    llm.complete(messages, temperature=None, max_tokens=None)
    assert "temperature" not in client.calls[1]
    assert "max_completion_tokens" not in client.calls[1]
    llm.complete(messages)
    assert client.calls[2]["temperature"] == 0.2
    assert client.calls[2]["user"] == "u1"
    assert messages == MESSAGES and extras == {"metadata": {"nested": None}}
    with pytest.raises(ConfigurationError):
        llm.complete(messages, max_completion_tokens=3)


def test_A13_missing_key():
    with pytest.raises(ConfigurationError):
        LLM("m")


@pytest.mark.parametrize("model", ["", "  ", None, 3])
def test_A21_model(model):
    with pytest.raises(ConfigurationError):
        LLM(model, client=FakeClient())


@pytest.mark.parametrize(
    "options",
    [
        {"tools": []},
        {"response_format": {}},
        {"stream": True},
        {"stream": 0},
        {"n": 2},
        {"n": True},
        {"max_retries": 2},
        {"audio": {}},
        {"max_tokens": 1, "max_completion_tokens": 2},
    ],
)
def test_A21_unsupported_options(options):
    client = FakeClient()
    with pytest.raises(ConfigurationError):
        LLM("m", client=client, **options)
    assert not client.calls


@pytest.mark.parametrize("name", ["api_key", "base_url", "client", "async_client", "max_retries"])
def test_A21_transport_override(name):
    client = FakeClient()
    with pytest.raises(ConfigurationError):
        LLM("m", client=client).complete(MESSAGES, **{name: None})
    assert not client.calls


def test_A21_model_override_and_timeout():
    client = FakeClient()
    llm = LLM("m", client=client, timeout=2)
    llm.complete(MESSAGES, model="other", timeout=3)
    assert client.calls[0]["model"] == "other"
    assert client.calls[0]["timeout"] == 3
    with pytest.raises(ConfigurationError):
        llm.complete(MESSAGES, model=None)


@pytest.mark.parametrize(
    "body",
    [
        {"stream": True},
        {"messages": []},
        {"model": "other"},
        {"tools": []},
        {"max_completion_tokens": 10},
        {"temperature": 0.9},
    ],
)
def test_A21_extra_body_cannot_bypass_contract(body):
    with pytest.raises(ConfigurationError):
        LLM("m", client=FakeClient(), extra_body=body)


def test_A8_extra_body_extension_preserved():
    client = FakeClient()
    body = {"extension": {"nested": None}}
    LLM("m", client=client, extra_body=body).complete(MESSAGES)
    assert client.calls[0]["extra_body"] == body
