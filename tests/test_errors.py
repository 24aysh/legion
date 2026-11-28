import httpx
import openai
import pytest
from conftest import FakeClient

from legion import (
    LLM,
    AuthenticationError,
    BadRequestError,
    ConfigurationError,
    ContextLengthExceededError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    RateLimitError,
)


def sdk_error(cls, status=400, code=None):
    request = httpx.Request("POST", "https://example.invalid")
    return cls(
        "secret-key prompt-text context_length_exceeded",
        response=httpx.Response(status, request=request),
        body={"error": {"code": code}},
    )


@pytest.mark.parametrize(
    "error,expected",
    [
        (sdk_error(openai.AuthenticationError, 401), AuthenticationError),
        (sdk_error(openai.PermissionDeniedError, 403), AuthenticationError),
        (sdk_error(openai.RateLimitError, 429), RateLimitError),
        (
            openai.APITimeoutError(request=httpx.Request("POST", "https://example.invalid")),
            LLMTimeoutError,
        ),
        (
            openai.APIConnectionError(request=httpx.Request("POST", "https://example.invalid")),
            LLMConnectionError,
        ),
        (
            sdk_error(openai.BadRequestError, code="context_length_exceeded"),
            ContextLengthExceededError,
        ),
        (sdk_error(openai.BadRequestError), BadRequestError),
        (sdk_error(openai.NotFoundError, 404), BadRequestError),
        (sdk_error(openai.UnprocessableEntityError, 422), BadRequestError),
        (sdk_error(openai.InternalServerError, 500), LLMError),
    ],
)
def test_A12_A15_mapping(error, expected):
    with pytest.raises(expected) as raised:
        LLM("m", client=FakeClient(error=error)).complete([{"role": "user", "content": "hi"}])
    assert type(raised.value) is expected
    assert raised.value.__cause__ is error
    assert "secret-key" not in str(raised.value)
    assert "prompt-text" not in str(raised.value)


def test_A21_unknown_keyword():
    client = openai.OpenAI(api_key="sentinel")
    try:
        with pytest.raises(ConfigurationError):
            LLM("m", client=client).complete([{"role": "user", "content": "hi"}], misspelled=1)
    finally:
        client.close()


def test_unrelated_errors_propagate():
    error = RuntimeError("programmer error")
    with pytest.raises(RuntimeError) as raised:
        LLM("m", client=FakeClient(error=error)).complete([{"role": "user", "content": "hi"}])
    assert raised.value is error


def test_unrelated_type_errors_propagate():
    error = TypeError("implementation defect")
    with pytest.raises(TypeError) as raised:
        LLM("m", client=FakeClient(error=error)).complete([{"role": "user", "content": "hi"}])
    assert raised.value is error
