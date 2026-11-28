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


class FakeClient:
    def __init__(self, result=None, error=None):
        self.result = result if result is not None else response()
        self.error = error
        self.calls = []
        self.closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result

    def close(self):
        self.closed = True


class FakeAsyncClient(FakeClient):
    async def create(self, **kwargs):
        return super().create(**kwargs)

    async def close(self):
        self.closed = True
