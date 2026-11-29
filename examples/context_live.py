"""Run with: uv run --env-file .env python examples/context_live.py"""

import os

from legion import LLM, Agent, ContextPolicy, Conversation


def main() -> None:
    model = os.getenv("LEGION_MODEL", "gpt-6-luna")
    context_tokens = int(os.getenv("LEGION_CONTEXT_TOKENS", "128000"))
    output_reserve = int(os.getenv("LEGION_OUTPUT_RESERVE", "4096"))

    agent = Agent(
        llm=LLM(model, max_tokens=512, timeout=60),
        role="Conversation assistant",
        goal="Remember details from earlier turns and answer clearly",
        context=ContextPolicy(
            max_context_tokens=context_tokens,
            output_reserve=output_reserve,
        ),
    )

    conversation = Conversation()
    prompts = (
        "Remember that my project is named Legion and its mascot is an eagle.",
        "What is my project called, and what is its mascot?",
        "My girlfriend name is Anna",
        "What's my girlfriend name?",
    )

    for prompt in prompts:
        result = agent.run(prompt, conversation=conversation)
        print(f"User: {prompt}")
        print(f"Agent: {result.output}\n")
        for event in result.compactions:
            print(
                "Context compacted: "
                f"{event.input_tokens_before} -> {event.input_tokens_after} input tokens"
            )
        if result.conversation is None:
            raise RuntimeError("The agent did not return a conversation continuation.")
        conversation = result.conversation


if __name__ == "__main__":
    main()
