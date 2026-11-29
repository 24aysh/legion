"""V1-V18: routing and bounded worker delegation through scripted Responses clients."""

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from test_agent_tools import ScriptedAsyncClient, ScriptedClient, final, tool_reply

from legion import (
    LLM,
    Agent,
    AgentConfigurationError,
    ContextPolicy,
    Conversation,
    DelegationError,
    DelegationLimitError,
    Route,
    RoutedAgentError,
    Router,
    RoutingConfigurationError,
    RoutingError,
    ToolCallError,
    tool,
)


def raw_text(text):
    return SimpleNamespace(
        id="script",
        model="m",
        status="completed",
        usage=SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
        output=[
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text=text)],
            )
        ],
    )


def raw_delegate(call_id, instruction):
    return SimpleNamespace(
        id="script",
        model="m",
        status="completed",
        usage=SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
        output=[
            SimpleNamespace(
                type="function_call",
                call_id=call_id,
                name="delegate",
                arguments=json.dumps(
                    {"role": "Worker", "goal": "Help", "instruction": instruction}
                ),
            )
        ],
    )


def make_agent(client, *, delegation=False, max_workers=2, tools=None):
    return Agent(
        llm=LLM("m", client=client, async_client=client),
        role="Lead",
        goal="Answer",
        delegation=delegation,
        max_workers=max_workers,
        tools=tools,
    )


def delegate_call(call_id="d1", *, role="Researcher", goal="Find facts", instruction="Find it"):
    return (
        call_id,
        "delegate",
        json.dumps({"role": role, "goal": goal, "instruction": instruction}),
    )


def test_V1_V2_configuration_and_effective_tool():
    client = ScriptedClient(final())
    parent = make_agent(client, delegation=True)
    assert parent.delegation is True and parent.max_workers == 2 and parent.tools == ()
    assert parent.run("hi").delegations == []
    assert client.calls[0]["tools"][0]["function"]["name"] == "delegate"
    assert make_agent(ScriptedClient(final())).run("hi").worker_usage.total_tokens == 0
    for bad in (0, -1, 2.5, True):
        with pytest.raises(AgentConfigurationError):
            make_agent(client, max_workers=bad)
    with pytest.raises(AgentConfigurationError):
        make_agent(client, delegation=1)

    @tool(name="delegate", description="A user tool")
    def user_delegate() -> str:
        return "x"

    with pytest.raises(AgentConfigurationError):
        make_agent(client, delegation=True, tools=[user_delegate])


def test_V2_context_counter_receives_delegate_schema():
    client = ScriptedClient(final())
    counted = []

    def count(**kwargs):
        counted.append(kwargs)
        return SimpleNamespace(input_tokens=12)

    client.responses.input_tokens = SimpleNamespace(count=count)
    agent = Agent(
        llm=LLM("m", client=client),
        role="Lead",
        goal="Answer",
        delegation=True,
        context=ContextPolicy(max_context_tokens=100, output_reserve=10),
    )
    agent.run("hello")
    assert counted[0]["tools"][0]["name"] == "delegate"


def test_V3_invalid_arguments_do_not_spawn_worker():
    client = ScriptedClient(tool_reply(delegate_call(instruction="   ")))
    with pytest.raises(ToolCallError) as caught:
        make_agent(client, delegation=True).run("go")
    assert caught.value.reason == "invalid_arguments"
    assert len(client.calls) == 1


def test_V4_V8_delegate_round_trip_and_usage():
    client = ScriptedClient(tool_reply(delegate_call()), final("worker answer"), final("done"))
    parent = make_agent(client, delegation=True)
    result = parent.run("question")
    assert result.output == "done"
    assert result.iterations == 2
    assert result.usage.total_tokens == 10
    assert result.worker_usage.total_tokens == 5
    assert result.total_usage.total_tokens == 15
    assert len(result.delegations) == 1
    record = result.delegations[0]
    assert record.tool_call_id == "d1"
    assert record.output == "worker answer"
    assert record.result is not None and record.result.delegations == []
    assert client.calls[1]["messages"] == [
        {"role": "system", "content": "You are Researcher.\n\nYour goal: Find facts"},
        {"role": "user", "content": "Find it"},
    ]
    assert "tools" not in client.calls[1]
    assert client.calls[2]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "d1",
        "content": "worker answer",
    }


def test_V10_parent_conversation_keeps_delegation_items():
    replies = iter((raw_delegate("d1", "Find it"), raw_text("worker"), raw_text("parent")))
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: next(replies)))
    source = Conversation()
    result = make_agent(client, delegation=True).run("go", conversation=source)
    assert source.items == ()
    assert result.conversation is not None
    assert any(item.get("type") == "function_call" for item in result.conversation.items)
    assert any(item.get("type") == "function_call_output" for item in result.conversation.items)


def test_V17_delegation_logs_omit_content(caplog):
    client = ScriptedClient(
        tool_reply(delegate_call(instruction="SECRET instruction")),
        final("SECRET worker output"),
        final("SECRET final output"),
    )
    with caplog.at_level(logging.DEBUG, logger="legion"):
        make_agent(client, delegation=True).run("SECRET input")
    assert any(hasattr(record, "worker_ordinal") for record in caplog.records)
    assert any(getattr(record, "delegation_count", None) == 1 for record in caplog.records)
    assert all("SECRET" not in str(record.__dict__) for record in caplog.records)


def test_V5_limit_preserves_two_completed_workers():
    client = ScriptedClient(
        tool_reply(delegate_call("d1"), delegate_call("d2"), delegate_call("d3")),
        final("one"),
        final("two"),
    )
    with pytest.raises(DelegationLimitError) as caught:
        make_agent(client, delegation=True).run("go")
    assert len(client.calls) == 3
    assert [record.output for record in caught.value.partial_result.delegations] == ["one", "two"]
    assert caught.value.partial_result.worker_usage.total_tokens == 10


def test_V7_worker_failure_keeps_cause_and_record():
    failure = ValueError("private failure text")
    client = ScriptedClient(tool_reply(delegate_call()), failure)
    with pytest.raises(DelegationError) as caught:
        make_agent(client, delegation=True).run("go")
    assert caught.value.__cause__ is failure
    assert caught.value.partial_result.delegations[0].result is None
    assert "private failure text" not in str(caught.value)


@pytest.mark.asyncio
async def test_V9_async_delegation():
    client = ScriptedAsyncClient(tool_reply(delegate_call()), final("worker answer"), final("done"))
    result = await make_agent(client, delegation=True).arun("go")
    assert result.output == "done"
    assert result.delegations[0].result is not None
    assert client.calls[1]["messages"][1]["content"] == "Find it"


@pytest.mark.asyncio
async def test_V7_worker_cancellation_propagates_without_parent_continuation():
    calls = 0

    async def create(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return raw_delegate("d1", "work")
        raise asyncio.CancelledError()

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with pytest.raises(asyncio.CancelledError):
        await make_agent(client, delegation=True).arun("go")
    assert calls == 2


def make_router(router_client, left_client, right_client, *, max_decisions=2):
    return Router(
        router=make_agent(router_client),
        routes={
            "billing": Route(agent=make_agent(left_client), description="Charges and invoices"),
            "technical": Route(agent=make_agent(right_client), description="Product faults"),
        },
        max_decisions=max_decisions,
    )


def test_V11_router_validation():
    with pytest.raises(RoutingConfigurationError):
        Route(agent="bad", description="x")
    with pytest.raises(RoutingConfigurationError):
        make_router(ScriptedClient(), ScriptedClient(), ScriptedClient(), max_decisions=0)
    with pytest.raises(RoutingConfigurationError):
        Router(router=make_agent(ScriptedClient(), delegation=True), routes={})


def test_V12_router_selects_one_agent_with_original_input():
    router_client = ScriptedClient(final('{"route":"billing"}'))
    billing_client = ScriptedClient(final("refund"))
    technical_client = ScriptedClient()
    result = make_router(router_client, billing_client, technical_client).run("charged twice")
    assert result.route_name == "billing" and result.output == "refund"
    assert result.usage.total_tokens == 10
    assert len(technical_client.calls) == 0
    assert billing_client.calls[0]["messages"][1]["content"] == "charged twice"
    assert "- billing: Charges and invoices" in router_client.calls[0]["messages"][1]["content"]


@pytest.mark.parametrize(
    "invalid,code",
    [
        ("```json", "invalid_json"),
        ('{"route":"unknown"}', "unknown_route"),
        ('{"route":"billing","route":"technical"}', "invalid_shape"),
        ('{"route":"billing","extra":1}', "invalid_shape"),
    ],
)
def test_V13_correction_then_choice(invalid, code):
    router_client = ScriptedClient(final(invalid), final('{"route":"billing"}'))
    result = make_router(router_client, ScriptedClient(final("ok")), ScriptedClient()).run("hi")
    assert len(result.router_calls) == 2
    assert f"Invalid previous decision: {code}." in router_client.calls[1]["messages"][1]["content"]


def test_V13_exhaustion_and_V14_target_failure():
    router = make_router(
        ScriptedClient(final("bad"), final("bad")), ScriptedClient(), ScriptedClient()
    )
    with pytest.raises(RoutingError) as caught:
        router.run("go")
    assert len(caught.value.router_calls) == 2

    failure = ValueError("private")
    router = make_router(
        ScriptedClient(final('{"route":"billing"}')),
        ScriptedClient(failure),
        ScriptedClient(),
    )
    with pytest.raises(RoutedAgentError) as caught:
        router.run("go")
    assert caught.value.__cause__ is failure
    assert caught.value.route_name == "billing"


def test_V13_router_failure_preserves_cause():
    failure = ValueError("private router detail")
    router = make_router(ScriptedClient(failure), ScriptedClient(), ScriptedClient())
    with pytest.raises(RoutingError) as caught:
        router.run("go")
    assert caught.value.__cause__ is failure
    assert caught.value.router_calls == []
    assert "private router detail" not in str(caught.value)


def test_V15_routed_agent_can_delegate():
    parent_client = ScriptedClient(tool_reply(delegate_call()), final("research"), final("ok"))
    route = Router(
        router=make_agent(ScriptedClient(final('{"route":"research"}'))),
        routes={
            "research": Route(
                agent=make_agent(parent_client, delegation=True), description="Find facts"
            ),
            "other": Route(agent=make_agent(ScriptedClient()), description="Other"),
        },
    )
    result = route.run("find something")
    assert result.route_name == "research"
    assert result.agent_result.delegations[0].result is not None
    assert result.usage.total_tokens == 20


def test_V17_routing_logs_omit_request_and_descriptions(caplog):
    router = make_router(
        ScriptedClient(final('{"route":"billing"}')),
        ScriptedClient(final("SECRET output")),
        ScriptedClient(),
    )
    with caplog.at_level(logging.DEBUG, logger="legion"):
        router.run("SECRET request")
    assert any(getattr(record, "route_name", None) == "billing" for record in caplog.records)
    assert all("SECRET" not in str(record.__dict__) for record in caplog.records)


@pytest.mark.asyncio
async def test_V12_async_router():
    router = make_router(
        ScriptedAsyncClient(final('{"route":"technical"}')),
        ScriptedAsyncClient(),
        ScriptedAsyncClient(final("fixed")),
    )
    result = await router.arun("broken")
    assert result.route_name == "technical" and result.output == "fixed"


@pytest.mark.asyncio
async def test_V16_concurrent_parent_runs_have_independent_worker_limits():
    entered = 0
    both_started = asyncio.Event()

    async def create(**kwargs):
        nonlocal entered
        items = kwargs["input"]
        if items[0]["content"].startswith("You are Worker"):
            return raw_text("worker " + items[1]["content"])
        if any(item.get("type") == "function_call_output" for item in items):
            return raw_text("parent finished")
        instruction = items[1]["content"]
        entered += 1
        if entered == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), 5)
        return raw_delegate("call-" + instruction, instruction)

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    parent = make_agent(client, delegation=True, max_workers=1)
    left, right = await asyncio.gather(parent.arun("A"), parent.arun("B"))
    assert [left.delegations[0].instruction, right.delegations[0].instruction] == ["A", "B"]
    assert left.worker_usage.total_tokens == right.worker_usage.total_tokens == 5
