"""Run with: uv run --env-file .env python examples/context_compaction_live.py"""

import json
import logging
import os
from typing import Any

from legion import LLM, Agent, ContextPolicy, Conversation

logger = logging.getLogger("legion.context-example")


def item_view(index: int, item: dict[str, Any]) -> dict[str, Any]:
    """Return a readable view without printing opaque encrypted context."""
    view: dict[str, Any] = {
        "index": index,
        "type": item.get("type", "message"),
    }
    for key in ("role", "call_id", "name"):
        if key in item:
            view[key] = item[key]

    content = item.get("content")
    if isinstance(content, str):
        view["content"] = content[:120]
    elif isinstance(content, list):
        texts = [
            part.get("text", "")[:120]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        if texts:
            view["content"] = texts

    encrypted = item.get("encrypted_content")
    if isinstance(encrypted, str):
        view["encrypted_content"] = f"<redacted: {len(encrypted)} characters>"
    return view


def log_conversation(label: str, conversation: Conversation) -> None:
    items = conversation.items
    snapshot = [item_view(index, item) for index, item in enumerate(items)]
    logger.info(
        "%s | object=%r model=%r item_count=%d\n%s",
        label,
        conversation,
        conversation.model,
        len(items),
        json.dumps(snapshot, indent=2, ensure_ascii=False),
    )


def continue_conversation(agent: Agent, conversation: Conversation, prompt: str) -> Conversation:
    log_conversation("before generation", conversation)
    result = agent.run(prompt, conversation=conversation)
    print(f"User: {prompt}")
    print(f"Agent: {result.output}\n")
    if result.conversation is None:
        raise RuntimeError("The agent did not return a conversation continuation.")
    log_conversation("after generation", result.conversation)
    return result.conversation


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model = os.getenv("LEGION_MODEL", "gpt-6-luna")
    context_tokens = int(os.getenv("LEGION_CONTEXT_TOKENS", "128000"))
    output_reserve = int(os.getenv("LEGION_OUTPUT_RESERVE", "4096"))

    agent = Agent(
        llm=LLM(model, max_tokens=512, timeout=60),
        role="Conversation assistant",
        goal="Remember details across turns and answer accurately",
        context=ContextPolicy(
            max_context_tokens=context_tokens,
            output_reserve=output_reserve,
        ),
    )

    conversation = Conversation()
    conversation = continue_conversation(
        agent,
        conversation,
        "Remember that my project is named Legion and its mascot is an eagle.",
    )
    conversation = continue_conversation(
        agent,
        conversation,
        "Also remember that its first public release is version 1.0.",
    )

    log_conversation("before explicit compaction", conversation)
    compacted = agent.compact(conversation)
    print(
        "Compaction event: "
        f"{compacted.event.input_tokens_before} -> "
        f"{compacted.event.input_tokens_after} input tokens; "
        f"{compacted.event.items_before} -> {compacted.event.items_after} items\n"
    )
    conversation = compacted.conversation
    log_conversation("after explicit compaction", conversation)

    continue_conversation(
        agent,
        conversation,
        "What is the project called, what is its mascot, and what was its first release?",
    )


if __name__ == "__main__":
    main()
