"""Live two-run memory demo. Requires an OpenAI key; run manually."""

from __future__ import annotations

import os
from pathlib import Path

from legion import LLM, Agent, Memory, MemoryPolicy, OpenAIEmbedder


def main() -> None:
    path = Path(os.getenv("LEGION_MEMORY_DB", ".legion-memory-live.db"))
    model = os.getenv("LEGION_MODEL", "gpt-6-luna")
    namespace = "ayush-live-example"

    memory = Memory(
        path,
        namespace=namespace,
        embedder=OpenAIEmbedder(),
        search_mode="hybrid",
    )
    first_agent = Agent(
        llm=LLM(model, max_tokens=1024),
        role="Personal assistant",
        goal="Answer accurately and retain durable user facts",
        memory=MemoryPolicy(memory),
    )

    print("First run: introducing Ayush")
    first = first_agent.run(
        "Remember these facts about me for future conversations: "
        "My name is Ayush. My girlfriend's name is Dhruvi. I love biryani. "
        "Please acknowledge these facts briefly."
    )
    print("Agent answer:", first.output)
    if first.memory_update is not None:
        print("Memory write decisions:", [write.status for write in first.memory_update.writes])
    print("Stored facts:", [record.text for record in memory.list()])

    # Reopen the same SQLite file and use a new agent, without passing a Conversation.
    reopened = Memory(
        path,
        namespace=namespace,
        embedder=OpenAIEmbedder(),
        search_mode="hybrid",
    )
    second_agent = Agent(
        llm=LLM(model, max_tokens=512),
        role="Personal assistant",
        goal="Answer accurately from relevant memories",
        memory=MemoryPolicy(reopened, auto_update=False),
    )

    print("\nSecond run: asking the new agent")
    second = second_agent.run("What is my name, who is my girlfriend, and what food do I love?")
    print("Recalled facts:", [hit.record.text for hit in second.recalled])
    print("Agent answer:", second.output)


if __name__ == "__main__":
    main()
