import importlib.util
from importlib.resources import files

import pytest
from pydantic import ValidationError

import legion
from legion import InvalidMessageError, Message, Usage


def test_A24_exports_and_marker():
    names = {
        "LLM",
        "Message",
        "Usage",
        "LLMResponse",
        "Role",
        "FinishReason",
        "LegionError",
        "ConfigurationError",
        "InvalidMessageError",
        "LLMError",
        "AuthenticationError",
        "RateLimitError",
        "LLMTimeoutError",
        "LLMConnectionError",
        "BadRequestError",
        "ContextLengthExceededError",
    }
    for name in names:
        assert getattr(legion, name) is not None
    assert files("legion").joinpath("py.typed").is_file()
    assert issubclass(InvalidMessageError, ValueError)


@pytest.mark.parametrize(
    "model,kwargs",
    [
        (Message, {"role": "user", "content": 1}),
        (Message, {"role": "user", "content": "hi", "extra": True}),
        (Usage, {"prompt_tokens": True, "completion_tokens": 1, "total_tokens": 2}),
        (Usage, {"prompt_tokens": -1, "completion_tokens": 1, "total_tokens": 2}),
    ],
)
def test_models_strict(model, kwargs):
    with pytest.raises(ValidationError):
        model(**kwargs)


def test_A23_demo_import_has_no_side_effects():
    spec = importlib.util.spec_from_file_location("completion_demo", "examples/completion.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
