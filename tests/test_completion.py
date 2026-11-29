from types import SimpleNamespace

import pytest
from conftest import FakeAsyncClient, FakeClient, response

from legion import LLM, LLMError, Message


def test_A1_A3_sync_completion():
    client = FakeClient()
    llm = LLM("requested-model", client=client)
    result = llm.complete(
        [Message(role="system", content="help"), {"role": "user", "content": "hi"}]
    )
    assert result.content == "hello"
    assert result.model == "reported-model"
    assert result.id == "chatcmpl-test"
    assert result.finish_reason == "stop"
    assert result.usage.total_tokens == 5
    assert result.raw is client.result
    assert "raw" not in result.model_dump()
    assert client.calls == [
        {
            "model": "requested-model",
            "messages": [{"role": "system", "content": "help"}, {"role": "user", "content": "hi"}],
        }
    ]


@pytest.mark.parametrize(
    "reason,expected",
    [
        ("stop", "stop"),
        ("length", "length"),
        ("content_filter", "content_filter"),
        ("tool_calls", "other"),
        ("function_call", "other"),
        (None, "other"),
        ("new_reason", "other"),
    ],
)
@pytest.mark.parametrize("content", [None, "", "  héllo 世界\n"])
def test_A9_A10_A11_normalization(reason, expected, content):
    raw = response(
        usage=None,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, refusal="refused"), finish_reason=reason
            )
        ],
    )
    result = LLM("m", client=FakeClient(raw)).complete([{"role": "user", "content": "hi"}])
    assert result.content == (content if content is not None else "")
    assert result.finish_reason == expected
    assert result.usage.model_dump() == dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
    assert result.raw is raw
    assert "refused" not in repr(result)


@pytest.mark.parametrize(
    "changes",
    [
        {"model": None},
        {"id": 1},
        {"usage": SimpleNamespace(prompt_tokens=1)},
        {"usage": SimpleNamespace(prompt_tokens=-1, completion_tokens=2, total_tokens=1)},
        {"choices": [SimpleNamespace(message=SimpleNamespace(content=[]), finish_reason="stop")]},
    ],
)
def test_A22_malformed(changes):
    with pytest.raises(LLMError, match="Invalid provider response"):
        LLM("m", client=FakeClient(response(**changes))).complete(
            [{"role": "user", "content": "hi"}]
        )


def test_A22_empty_completed_output_is_empty_text():
    result = LLM("m", client=FakeClient(response(choices=[]))).complete(
        [{"role": "user", "content": "hi"}]
    )
    assert result.content == "" and result.finish_reason == "stop"


async def test_A2_async_parity():
    sync, asynchronous = FakeClient(), FakeAsyncClient()
    messages = [Message(role="user", content="hi")]
    llm = LLM("m", client=sync, async_client=asynchronous)
    assert llm.complete(messages).model_dump() == (await llm.acomplete(messages)).model_dump()
    assert sync.calls == asynchronous.calls
    assert not sync.closed and not asynchronous.closed
