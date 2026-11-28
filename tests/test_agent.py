"""Offline acceptance tests for the single-agent public API."""

import importlib.util
import logging

import pytest
from conftest import FakeClient, response

from legion import (
    LLM,
    Agent,
    AgentConfigurationError,
    AgentResult,
    InvalidMessageError,
    Message,
)


def make_agent(
    client: FakeClient | None = None, **agent_options: object
) -> tuple[Agent, FakeClient]:
    client = client or FakeClient()
    agent = Agent(
        llm=LLM("requested-model", client=client),
        role="Research analyst",
        goal="Explain clearly",
        **agent_options,
    )
    return agent, client


def test_B1_default_prompt_and_no_request():
    agent, client = make_agent()
    assert agent.system_prompt == "You are Research analyst.\n\nYour goal: Explain clearly"
    assert client.calls == []


def test_B2_persona_prompt():
    agent, _ = make_agent(persona="Be concise")
    assert agent.system_prompt == (
        "You are Research analyst.\n\nYour goal: Explain clearly\n\nPersona: Be concise"
    )


def test_B3_literal_configuration():
    agent = Agent(
        llm=LLM("m", client=FakeClient()),
        role=" {role} ",
        goal="\n{goal}!\n",
        persona=" {persona} ",
    )
    assert agent.system_prompt == (
        "You are  {role} .\n\nYour goal: \n{goal}!\n\n\nPersona:  {persona} "
    )
    assert agent.persona == " {persona} "


@pytest.mark.parametrize(
    "field,value",
    [
        ("llm", "gpt-4o-mini"),
        ("llm", object()),
        ("role", ""),
        ("role", " \t"),
        ("role", None),
        ("goal", ""),
        ("goal", "\n"),
        ("goal", 12),
        ("persona", ""),
        ("persona", " \n"),
        ("persona", 12),
    ],
)
def test_B4_invalid_configuration(field: str, value: object):
    client = FakeClient()
    options = {
        "llm": LLM("m", client=client),
        "role": "role",
        "goal": "goal",
        "persona": None,
    }
    options[field] = value
    with pytest.raises(AgentConfigurationError) as caught:
        Agent(**options)
    if isinstance(value, str) and value.strip():
        assert value not in str(caught.value)
    assert caught.value.response is None
    assert client.calls == []


@pytest.mark.parametrize("missing", ["llm", "role", "goal"])
def test_B4_missing_required_keyword(missing: str):
    options = {"llm": LLM("m", client=FakeClient()), "role": "role", "goal": "goal"}
    options.pop(missing)
    with pytest.raises(TypeError):
        Agent(**options)


def test_B5_read_only_configuration():
    llm = LLM("m", client=FakeClient())
    agent = Agent(llm=llm, role="Research analyst", goal="Explain clearly", persona="Be concise")
    assert agent.llm is llm
    assert agent.role == "Research analyst"
    assert agent.goal == "Explain clearly"
    for field in ("llm", "role", "goal", "persona", "system_prompt"):
        with pytest.raises(AttributeError):
            setattr(agent, field, "changed")
        with pytest.raises(AttributeError):
            delattr(agent, field)


def test_B6_sync_result_and_messages():
    raw = response()
    agent, client = make_agent(FakeClient(raw))
    result = agent.run("hi")
    assert isinstance(result, AgentResult)
    assert result.output == "hello"
    assert result.response.raw is raw
    assert result.messages == [
        Message(role="system", content=agent.system_prompt),
        Message(role="user", content="hi"),
    ]
    assert result.usage == result.response.usage
    assert str(result) == "hello"
    assert client.calls == [
        {
            "model": "requested-model",
            "messages": [
                {"role": "system", "content": agent.system_prompt},
                {"role": "user", "content": "hi"},
            ],
        }
    ]


@pytest.mark.parametrize("invalid", [None, 1, "", " \t\n"])
def test_B10_invalid_input(invalid: object):
    agent, client = make_agent()
    with pytest.raises(InvalidMessageError):
        agent.run(invalid)
    assert client.calls == []


def test_B10_preserves_valid_input():
    agent, client = make_agent()
    result = agent.run("  hi  ")
    assert result.messages[1].content == "  hi  "
    assert client.calls[0]["messages"][1]["content"] == "  hi  "


def test_B11_empty_stop_is_a_result():
    raw = response()
    raw.choices[0].message.content = None
    agent, client = make_agent(FakeClient(raw))
    result = agent.run("hi")
    assert result.output == ""
    assert str(result) == ""
    assert len(client.calls) == 1


def test_B16_secret_safe_diagnostics(caplog):
    secret = "sentinel-api-key-123"
    prompt = "private persona text"
    user_input = "private input text"
    output = "private output text"
    raw = response()
    raw.choices[0].message.content = output
    client = FakeClient(raw)
    agent = Agent(
        llm=LLM("m", api_key=secret, client=client),
        role="Research analyst",
        goal="Explain clearly",
        persona=prompt,
    )
    with caplog.at_level(logging.DEBUG, logger="legion"):
        result = agent.run(user_input)
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.model == "reported-model"
    assert record.message_count == 2
    assert record.latency >= 0
    assert record.usage == result.usage.model_dump()
    rendered = repr(agent) + repr(result) + caplog.text + str(record.__dict__)
    for sensitive in (secret, prompt, user_input, output, agent.system_prompt):
        assert sensitive not in rendered
    assert result.model_dump()["output"] == output


def test_B17_B18_public_exports_and_demo_import():
    import legion

    for name in (
        "LLM",
        "Message",
        "LLMResponse",
        "Usage",
        "LegionError",
        "Agent",
        "AgentResult",
        "AgentError",
        "AgentConfigurationError",
    ):
        assert getattr(legion, name) is not None
    spec = importlib.util.spec_from_file_location("agent_demo", "examples/agent.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
