"""D23: public v4.0 API remains usable under strict typing."""

from legion import (
    LLM,
    Agent,
    CompactionEvent,
    CompactionResult,
    ContextBudgetExceededError,
    ContextPolicy,
    Conversation,
    Message,
)


def continue_chat(llm: LLM, prior: Conversation) -> Conversation:
    model: str = llm.model
    count: int = llm.count_input_tokens([Message(role="user", content=model)])
    policy = ContextPolicy(max_context_tokens=max(count + 2048, 4096))
    agent = Agent(llm=llm, role="Helper", goal="Answer", context=policy)
    result = agent.run("Continue", conversation=prior)
    counts: list[int] = result.input_token_counts
    items: list[dict[str, object]] = result.request_items
    events: list[CompactionEvent] = result.compactions
    compacted: CompactionResult = agent.compact(result.conversation or prior)
    return compacted.conversation if counts or items or events else prior


async def continue_async(agent: Agent, prior: Conversation) -> Conversation | None:
    count: int = await agent.llm.acount_input_tokens([Message(role="user", content="hi")])
    result = await agent.arun(str(count), conversation=prior)
    if result.conversation is not None and agent.context is not None:
        return (await agent.acompact(result.conversation)).conversation
    return result.conversation


def inspect_error(error: ContextBudgetExceededError) -> tuple[int, int]:
    return error.input_tokens, error.budget
