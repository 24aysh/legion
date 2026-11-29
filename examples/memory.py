"""Offline v6.0 memory demo: save in one run, reopen, and recall in another."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

from legion import LLM, Agent, Memory, MemoryPolicy, OpenAIEmbedder


def text_reply(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="demo",
        model="demo-model",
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


def remember_reply() -> SimpleNamespace:
    return SimpleNamespace(
        id="demo-tool",
        model="demo-model",
        status="completed",
        usage=SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
        output=[
            SimpleNamespace(
                type="function_call",
                call_id="save-1",
                name="remember",
                arguments='{"text":"Ada prefers teal."}',
            )
        ],
    )


class FakeResponses:
    def __init__(self, *replies: SimpleNamespace) -> None:
        self._replies = list(replies)
        self.input_tokens = SimpleNamespace(count=self.count)

    def create(self, **kwargs: Any) -> SimpleNamespace:
        return self._replies.pop(0)

    def count(self, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(input_tokens=20)


class FakeEmbeddings:
    def create(self, **kwargs: Any) -> SimpleNamespace:
        texts = kwargs["input"]
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=index, embedding=[1.0, 0.0]) for index, _ in enumerate(texts)
            ],
            usage=SimpleNamespace(prompt_tokens=len(texts)),
        )


def main() -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "memory.db"
        embedding_client = SimpleNamespace(embeddings=FakeEmbeddings())
        first_memory = Memory(
            path,
            namespace="demo-user",
            embedder=OpenAIEmbedder(client=embedding_client),
        )
        first_client = SimpleNamespace(
            responses=FakeResponses(
                text_reply("I'll remember that."), remember_reply(), text_reply("Done.")
            )
        )
        first_agent = Agent(
            llm=LLM("demo-model", client=first_client),
            role="Assistant",
            goal="Answer clearly",
            memory=MemoryPolicy(first_memory),
        )
        first = first_agent.run("My preference is teal. Remember it for later.")
        print("First answer:", first.output)
        print(
            "Memory writes:",
            [write.status for write in first.memory_update.writes] if first.memory_update else [],
        )
        print("Primary tokens:", first.usage.total_tokens)
        print(
            "Memory-agent tokens:",
            first.memory_update.usage.total_tokens if first.memory_update else 0,
        )

        reopened = Memory(
            path,
            namespace="demo-user",
            embedder=OpenAIEmbedder(client=embedding_client),
        )
        second_client = SimpleNamespace(responses=FakeResponses(text_reply("Ada prefers teal.")))
        second_agent = Agent(
            llm=LLM("demo-model", client=second_client),
            role="Assistant",
            goal="Answer clearly",
            memory=MemoryPolicy(reopened, auto_update=False),
        )
        second = second_agent.run("What color does Ada prefer?")
        print("Recalled:", [hit.record.text for hit in second.recalled])
        print("Second answer:", second.output)


if __name__ == "__main__":
    main()
