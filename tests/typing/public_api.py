"""A24: type-check a caller without leaking provider types into application code."""

from legion import LLM, FinishReason, LLMResponse, Message, Role, Usage


def sync_example(llm: LLM) -> str:
    role: Role = "user"
    result: LLMResponse = llm.complete([Message(role=role, content="hi")])
    reason: FinishReason = result.finish_reason
    usage: Usage = result.usage
    return f"{result.content}: {reason} ({usage.total_tokens})"


async def async_example(llm: LLM) -> LLMResponse:
    return await llm.acomplete([{"role": "user", "content": "hi"}], temperature=None)
