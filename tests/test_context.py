"""D1-D23: offline conversation, count, and compaction contracts."""

import asyncio
import logging
from copy import deepcopy
from types import SimpleNamespace

import pytest

from legion import (
    LLM,
    Agent,
    AgentConfigurationError,
    AgentError,
    ContextBudgetExceededError,
    ContextPolicy,
    Conversation,
    LLMError,
    tool,
)


class Item(SimpleNamespace):
    def model_dump(self, **kwargs):
        return deepcopy(self.wire)


def reply(text, *, reasoning=False):
    wire = {
        "type": "message",
        "role": "assistant",
        "phase": "final_answer",
        "content": [{"type": "output_text", "text": text}],
    }
    output = []
    if reasoning:
        output.append(
            Item(type="reasoning", wire={"type": "reasoning", "encrypted_content": "cipher"})
        )
    output.append(
        Item(
            type="message",
            content=[SimpleNamespace(type="output_text", text=text)],
            wire=wire,
        )
    )
    return SimpleNamespace(id="resp", model="m", status="completed", usage=None, output=output)


class Responses:
    def __init__(self, replies, counts=(), compacted=None):
        self.replies = list(replies)
        self.counts = list(counts)
        self.compacted = compacted or [{"type": "compaction", "encrypted_content": "packed"}]
        self.created = []
        self.counted = []
        self.compacted_requests = []
        self.input_tokens = SimpleNamespace(count=self.count)

    def create(self, **kwargs):
        self.created.append(deepcopy(kwargs))
        return self.replies.pop(0)

    def count(self, **kwargs):
        self.counted.append(deepcopy(kwargs))
        return SimpleNamespace(input_tokens=self.counts.pop(0))

    def compact(self, **kwargs):
        self.compacted_requests.append(deepcopy(kwargs))
        return SimpleNamespace(output=deepcopy(self.compacted))


class AsyncResponses(Responses):
    def __init__(self, replies, counts=(), compacted=None):
        super().__init__(replies, counts, compacted)
        self.input_tokens = SimpleNamespace(count=self.acount)

    async def create(self, **kwargs):
        return super().create(**kwargs)

    async def acount(self, **kwargs):
        return super().count(**kwargs)

    async def compact(self, **kwargs):
        return super().compact(**kwargs)


def agent(responses, context=None):
    client = SimpleNamespace(responses=responses)
    return Agent(
        llm=LLM("m", client=client, async_client=client),
        role="Helper",
        goal="Answer",
        context=context,
    )


def test_D1_D2_D4_D21_continuation_and_branching():
    responses = Responses([reply("one", reasoning=True), reply("two"), reply("branch")])
    subject = agent(responses)
    initial = Conversation()
    first = subject.run("first", conversation=initial)
    assert initial.items == () and first.conversation is not initial
    assert first.conversation is not None
    assert first.conversation.items[-1]["phase"] == "final_answer"
    second = subject.run("second", conversation=first.conversation)
    assert responses.created[1]["input"] == [
        {"role": "system", "content": subject.system_prompt},
        {"role": "user", "content": "first"},
        {"type": "reasoning", "encrypted_content": "cipher"},
        first.conversation.items[-1],
        {"role": "user", "content": "second"},
    ]
    assert second.request_items == responses.created[1]["input"]
    assert second.conversation is not None
    assert second.conversation.items[-1]["content"][0]["text"] == "two"
    branch = subject.run("other", conversation=first.conversation)
    assert branch.conversation is not second.conversation
    assert first.conversation.items[-1]["content"][0]["text"] == "one"


def test_D5_D6_binding_and_defensive_copies():
    responses = Responses([reply("one")])
    subject = agent(responses)
    first = subject.run("hi", conversation=Conversation()).conversation
    assert first is not None
    copied = first.items
    copied[0]["content"] = "altered"
    assert first.items[0]["content"] == "hi"
    assert first.clear().items == () and first.model == "m"
    different = Agent(llm=subject.llm, role="Other", goal="Answer")
    with pytest.raises(AgentConfigurationError):
        different.run("hi", conversation=first)
    with pytest.raises(AgentConfigurationError):
        subject.run("hi", conversation=object())
    other_model = Agent(
        llm=LLM("other", client=SimpleNamespace(responses=responses)), role="Helper", goal="Answer"
    )
    with pytest.raises(AgentConfigurationError):
        other_model.run("hi", conversation=first)
    assert len(responses.created) == 1


def test_D8_D9_D12_count_and_compact_payload():
    responses = Responses([reply("one"), reply("two")], counts=[5, 90, 20, 30])
    subject = agent(responses, ContextPolicy(100, output_reserve=10))
    first = subject.run("first", conversation=Conversation())
    assert first.input_token_counts == [5]
    assert first.conversation is not None
    second = subject.run("second", conversation=first.conversation)
    assert second.input_token_counts == [90, 30]
    assert len(second.compactions) == 1
    assert second.compactions[0].input_tokens_before == 90
    assert second.compactions[0].input_tokens_after == 30
    assert responses.compacted_requests == [{"model": "m", "input": list(first.conversation.items)}]
    assert responses.created[1]["input"][1] == responses.compacted[0]
    assert responses.counted[1]["input"] == [
        {"role": "system", "content": subject.system_prompt},
        *first.conversation.items,
        {"role": "user", "content": "second"},
    ]
    assert second.iterations == 1 and second.usage.total_tokens == 0
    assert subject.llm.model == "m"
    with pytest.raises(AttributeError):
        subject.llm.model = "changed"


def test_D15_D16_failure_is_atomic():
    responses = Responses([reply("one")], counts=[5, 100, 20, 95])
    subject = agent(responses, ContextPolicy(100, output_reserve=10))
    original = subject.run("first", conversation=Conversation()).conversation
    assert original is not None
    with pytest.raises(ContextBudgetExceededError) as caught:
        subject.run("too long", conversation=original)
    assert caught.value.input_tokens == 95 and caught.value.budget == 90
    assert original.items[0]["content"] == "first"
    assert len(responses.created) == 1


def test_D14_D19_retained_compaction_items_and_threshold():
    retained = {"role": "user", "content": "retained"}
    compressed = {"type": "compaction", "encrypted_content": "packed"}
    responses = Responses(
        [reply("one"), reply("two")],
        counts=[5, 72, 20, 80],
        compacted=[retained, compressed],
    )
    subject = agent(responses, ContextPolicy(100, output_reserve=10))
    first = subject.run("first", conversation=Conversation())
    assert first.conversation is not None
    second = subject.run("second", conversation=first.conversation)
    assert second.compactions[0].items_after == 2
    assert responses.created[1]["input"][1:3] == [retained, compressed]
    assert responses.created[1]["input"][0]["role"] == "system"
    assert len(responses.compacted_requests) == 1


def test_D7_D20_oversized_history_and_count_failure_are_atomic():
    responses = Responses([reply("one")], counts=[5, 90, 101])
    subject = agent(responses, ContextPolicy(100, output_reserve=10))
    original = subject.run("first", conversation=Conversation()).conversation
    assert original is not None
    with pytest.raises(ContextBudgetExceededError) as caught:
        subject.run("second", conversation=original)
    assert caught.value.input_tokens == 101
    assert responses.compacted_requests == []
    assert len(responses.created) == 1 and original.items[0]["content"] == "first"

    responses.counts = [-1]
    with pytest.raises(LLMError):
        subject.run("second", conversation=original)
    assert original.items[0]["content"] == "first"


def test_D7_malformed_compaction_is_rejected_before_recount():
    responses = Responses(
        [reply("one")],
        counts=[5, 90, 20],
        compacted=[{"type": "unrecognized", "content": "unsafe"}],
    )
    subject = agent(responses, ContextPolicy(100, output_reserve=10))
    original = subject.run("first", conversation=Conversation()).conversation
    assert original is not None
    with pytest.raises(AgentError):
        subject.run("second", conversation=original)
    assert len(responses.counted) == 3
    assert len(responses.created) == 1
    assert original.items[0]["content"] == "first"


def test_D22_count_and_compaction_logs_exclude_sensitive_values(caplog):
    responses = Responses([reply("private-answer"), reply("final-answer")], counts=[5, 90, 20, 30])
    client = SimpleNamespace(responses=responses)
    subject = Agent(
        llm=LLM("private-key", api_key="private-key", client=client),
        role="Private role",
        goal="Keep secrets",
        context=ContextPolicy(100, output_reserve=10),
    )
    with caplog.at_level(logging.DEBUG, logger="legion"):
        first = subject.run("private-input", conversation=Conversation())
        assert first.conversation is not None
        result = subject.run("private-followup", conversation=first.conversation)
    rendered = caplog.text + " ".join(str(record.__dict__) for record in caplog.records)
    rendered += repr(subject) + repr(result) + repr(first.conversation)
    for secret in (
        "private-key",
        "Private role",
        "Keep secrets",
        "private-input",
        "private-followup",
        "private-answer",
        "final-answer",
        "packed",
    ):
        assert secret not in rendered
    assert len(result.compactions) == 1


def test_D18_explicit_compact():
    responses = Responses([reply("one")], counts=[5, 20, 10])
    subject = agent(responses, ContextPolicy(100, output_reserve=10))
    original = subject.run("first", conversation=Conversation()).conversation
    assert original is not None
    result = subject.compact(original)
    assert result.conversation.items == ({"type": "compaction", "encrypted_content": "packed"},)
    assert original.items != result.conversation.items
    assert result.event.input_tokens_before == 20
    assert result.event.input_tokens_after == 10
    assert len(responses.created) == 1


@pytest.mark.asyncio
async def test_D4_D7_D22_async_branches_and_cancellation(caplog):
    responses = AsyncResponses([reply("one"), reply("two")], counts=[5, 5])
    subject = agent(responses, ContextPolicy(100, output_reserve=10))
    initial = Conversation()
    with caplog.at_level(logging.DEBUG, logger="legion"):
        first, second = await asyncio.gather(
            subject.arun("secret-one", conversation=initial),
            subject.arun("secret-two", conversation=initial),
        )
    assert initial.items == ()
    assert first.conversation is not second.conversation
    assert "secret-one" not in caplog.text and "secret-two" not in caplog.text
    assert len(responses.created) == 2


def test_D11_policy_validation_and_bad_count():
    for kwargs in (
        {"max_context_tokens": 0},
        {"max_context_tokens": True},
        {"max_context_tokens": 100, "output_reserve": 100},
        {"max_context_tokens": 100, "output_reserve": 0},
        {"max_context_tokens": 100, "output_reserve": 5, "compact_at_ratio": 1},
    ):
        with pytest.raises(AgentConfigurationError):
            ContextPolicy(**kwargs)
    responses = Responses([reply("unused")], counts=[-1])
    with pytest.raises(LLMError):
        agent(responses).llm.count_input_tokens([{"role": "user", "content": "hi"}])


def test_D3_D17_tool_history_replays_complete_items():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    call = Item(
        type="function_call",
        call_id="call-1",
        name="add",
        arguments='{"a":2,"b":3}',
        wire={
            "type": "function_call",
            "call_id": "call-1",
            "name": "add",
            "arguments": '{"a":2,"b":3}',
        },
    )
    first_response = SimpleNamespace(
        id="call-response",
        model="m",
        status="completed",
        usage=None,
        output=[Item(type="reasoning", wire={"type": "reasoning", "encrypted_content": "r"}), call],
    )
    responses = Responses([first_response, reply("five"), reply("again")])
    client = SimpleNamespace(responses=responses)
    subject = Agent(llm=LLM("m", client=client), role="Helper", goal="Answer", tools=[add])
    first = subject.run("2+3?", conversation=Conversation())
    assert first.conversation is not None
    items = first.conversation.items
    assert [item.get("type") for item in items] == [
        None,
        "reasoning",
        "function_call",
        "function_call_output",
        "message",
    ]
    assert items[3] == {"type": "function_call_output", "call_id": "call-1", "output": "5"}
    subject.run("Again?", conversation=first.conversation)
    assert responses.created[2]["input"][1:6] == list(items)


def test_D17_later_tool_request_compacts_only_completed_history():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    call = Item(
        type="function_call",
        call_id="call-2",
        name="add",
        arguments='{"a":2,"b":3}',
        wire={
            "type": "function_call",
            "call_id": "call-2",
            "name": "add",
            "arguments": '{"a":2,"b":3}',
        },
    )
    tool_response = SimpleNamespace(
        id="call-response", model="m", status="completed", usage=None, output=[call]
    )
    responses = Responses([reply("old"), tool_response, reply("done")], counts=[5, 60, 90, 20, 40])
    client = SimpleNamespace(responses=responses)
    subject = Agent(
        llm=LLM("m", client=client),
        role="Helper",
        goal="Answer",
        tools=[add],
        context=ContextPolicy(100, output_reserve=10),
    )
    first = subject.run("old user", conversation=Conversation())
    assert first.conversation is not None
    result = subject.run("new user", conversation=first.conversation)
    assert result.output == "done" and result.input_token_counts == [60, 90, 40]
    assert len(result.compactions) == 1
    assert responses.compacted_requests[0]["input"] == list(first.conversation.items)
    assert responses.created[2]["input"] == [
        {"role": "system", "content": subject.system_prompt},
        {"type": "compaction", "encrypted_content": "packed"},
        {"role": "user", "content": "new user"},
        call.wire,
        {"type": "function_call_output", "call_id": "call-2", "output": "5"},
    ]
    assert responses.counted[2]["tools"] == responses.created[2]["tools"]


def test_D16_current_run_tool_output_is_not_trimmed():
    @tool
    def large() -> str:
        """Return a large result."""
        return "x" * 200

    call = Item(
        type="function_call",
        call_id="big-call",
        name="large",
        arguments="{}",
        wire={"type": "function_call", "call_id": "big-call", "name": "large", "arguments": "{}"},
    )
    responses = Responses(
        [SimpleNamespace(id="tool", model="m", status="completed", usage=None, output=[call])],
        counts=[5, 200],
    )
    client = SimpleNamespace(responses=responses)
    subject = Agent(
        llm=LLM("m", client=client),
        role="Helper",
        goal="Answer",
        tools=[large],
        context=ContextPolicy(100, output_reserve=10),
    )
    original = Conversation()
    with pytest.raises(ContextBudgetExceededError) as caught:
        subject.run("Need output", conversation=original)
    assert caught.value.input_tokens == 200
    assert len(responses.created) == 1
    assert responses.counted[-1]["input"][-1]["output"] == "x" * 200
    assert original.items == ()


@pytest.mark.asyncio
async def test_D8_D18_async_count_and_explicit_compact():
    responses = AsyncResponses([reply("one")], counts=[5, 20, 10])
    subject = agent(responses, ContextPolicy(100, output_reserve=10))
    first = await subject.arun("hi", conversation=Conversation())
    assert first.conversation is not None
    compacted = await subject.acompact(first.conversation)
    assert compacted.event.input_tokens_before == 20
    assert compacted.event.input_tokens_after == 10
    assert compacted.conversation.items[0]["type"] == "compaction"
    assert responses.compacted_requests[0]["input"] == list(first.conversation.items)


@pytest.mark.asyncio
async def test_D7_async_count_cancellation_preserves_conversation():
    responses = AsyncResponses([reply("one")], counts=[5])
    subject = agent(responses, ContextPolicy(100, output_reserve=10))
    first = await subject.arun("first", conversation=Conversation())
    assert first.conversation is not None
    started = asyncio.Event()

    async def blocked_count(**_kwargs):
        started.set()
        await asyncio.Event().wait()

    responses.input_tokens.count = blocked_count
    task = asyncio.create_task(subject.arun("second", conversation=first.conversation))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert first.conversation.items[0]["content"] == "first"
    assert len(responses.created) == 1
