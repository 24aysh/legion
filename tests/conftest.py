from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)


def response(**changes):
    values = dict(
        id="chatcmpl-test",
        model="reported-model",
        choices=[SimpleNamespace(message=SimpleNamespace(content="hello"), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3, total_tokens=5),
    )
    values.update(changes)
    return SimpleNamespace(**values)


def responses_view(raw):
    """Adapt older semantic fixtures to Responses output items at the fake boundary."""
    if hasattr(raw, "output"):
        return raw
    choice = raw.choices[0] if raw.choices else None
    reason = choice.finish_reason if choice else None
    has_calls = bool(getattr(choice.message, "tool_calls", None)) if choice else False
    raw.status = (
        "incomplete" if choice and reason not in ("stop",) and not has_calls else "completed"
    )
    raw.incomplete_details = SimpleNamespace(
        reason="max_output_tokens" if reason == "length" else reason
    )
    output = []
    if choice is not None:
        for call in getattr(choice.message, "tool_calls", None) or []:
            output.append(
                SimpleNamespace(
                    type="function_call",
                    call_id=call.id,
                    name=call.function.name,
                    arguments=call.function.arguments,
                )
            )
        content = choice.message.content
        if content is not None:
            output.append(
                SimpleNamespace(
                    type="message", content=[SimpleNamespace(type="output_text", text=content)]
                )
            )
    raw.output = output
    if raw.usage is not None:
        raw.usage.input_tokens = getattr(raw.usage, "prompt_tokens", None)
        raw.usage.output_tokens = getattr(raw.usage, "completion_tokens", None)
    return raw


def legacy_request(kwargs):
    """Keep pre-migration semantic assertions readable for injected fake clients."""
    seen = dict(kwargs)
    messages = []
    for item in kwargs.get("input", []):
        if item.get("type") == "function_call_output":
            messages.append(
                {"role": "tool", "tool_call_id": item["call_id"], "content": item["output"]}
            )
        elif item.get("type") == "function_call":
            messages.append(item)
        else:
            messages.append(item)
    seen["messages"] = messages
    if "tools" in kwargs:
        seen["tools"] = [
            {
                "type": "function",
                "function": {
                    key: value for key, value in tool.items() if key not in ("type", "strict")
                },
            }
            for tool in kwargs["tools"]
        ]
    if "max_output_tokens" in kwargs:
        seen["max_completion_tokens"] = kwargs["max_output_tokens"]
        seen.pop("max_output_tokens")
    seen.pop("input", None)
    seen.pop("store", None)
    return seen


class FakeClient:
    def __init__(self, result=None, error=None):
        self.result = result if result is not None else response()
        self.error = error
        self.calls = []
        self.closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls.append(legacy_request(kwargs))
        if self.error:
            raise self.error
        return responses_view(self.result)

    def close(self):
        self.closed = True


class FakeAsyncClient(FakeClient):
    async def create(self, **kwargs):
        return super().create(**kwargs)

    async def close(self):
        self.closed = True
