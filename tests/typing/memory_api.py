"""Public v6.0 memory typing fixture for strict mypy."""

from pathlib import Path

from legion import (
    LLM,
    Agent,
    AgentResult,
    Conversation,
    ConversationStore,
    EmbeddingUsage,
    Memory,
    MemoryHit,
    MemoryPolicy,
    MemoryRecord,
    MemoryUpdateResult,
    MemoryWrite,
    OpenAIEmbedder,
)


def use_memory(path: Path, llm: LLM, conversation: Conversation) -> str:
    embedder = OpenAIEmbedder()
    memory = Memory(path, namespace="user", embedder=embedder, search_mode="hybrid")
    saved: MemoryRecord = memory.add("A fact")
    write: MemoryWrite = memory.remember("A fact")
    hits: list[MemoryHit] = memory.search("fact", k=2)
    policy = MemoryPolicy(memory, auto_recall=True, auto_update=False)
    agent = Agent(llm=llm, role="Assistant", goal="Answer", memory=policy)
    result: AgentResult = agent.run("What fact?", conversation=conversation)
    recalled: list[MemoryHit] = result.recalled
    usage: EmbeddingUsage = result.memory_embedding_usage
    update: MemoryUpdateResult | None = result.memory_update
    store = ConversationStore(path, namespace="user")
    if result.conversation is not None:
        store.save("session", result.conversation)
    loaded: Conversation | None = store.load("session")
    assert saved and write and hits and recalled and usage and update is None and loaded
    return result.output


async def use_memory_async(memory: Memory) -> list[MemoryHit]:
    await memory.aadd("A fact")
    await memory.aremember("A fact")
    return await memory.asearch("fact")
