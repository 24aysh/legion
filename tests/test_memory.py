"""M1-M24: offline persistent memory, recall, extraction, and regression seams."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest
from conftest import response, responses_view

from legion import (
    LLM,
    MEMORY_EXTRACTION_PREFIX,
    MEMORY_SUMMARY_PROMPT,
    RECALL_HEADER,
    Agent,
    AgentConfigurationError,
    ContextBudgetExceededError,
    ContextPolicy,
    Conversation,
    ConversationStore,
    EmbeddingMismatchError,
    InvalidMemoryError,
    Legion,
    LLMError,
    Memory,
    MemoryPolicy,
    MemoryStoreError,
    MemoryTranscriptTooLongError,
    MemoryUpdateError,
    OpenAIEmbedder,
    Task,
)


def final(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="reply",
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


def call(text: str, *, resolution: str = "auto", replace_id: str | None = None) -> SimpleNamespace:
    arguments = {"text": text, "resolution": resolution}
    if replace_id is not None:
        arguments["replace_id"] = replace_id
    wire = [
        SimpleNamespace(
            id="call-1",
            type="function",
            function=SimpleNamespace(name="remember", arguments=json.dumps(arguments)),
        )
    ]
    return response(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=None, tool_calls=wire),
                finish_reason="tool_calls",
            )
        ]
    )


class Embeddings:
    def __init__(self, vectors: dict[str, tuple[float, ...]] | None = None) -> None:
        self.vectors = vectors or {}
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        texts = kwargs["input"]
        assert isinstance(texts, list)
        data = [
            SimpleNamespace(index=i, embedding=self.vectors.get(text, (1.0, 0.0)))
            for i, text in enumerate(texts)
        ]
        return SimpleNamespace(data=data, usage=SimpleNamespace(prompt_tokens=3))


class AsyncEmbeddings(Embeddings):
    async def create(self, **kwargs: object) -> SimpleNamespace:
        return super().create(**kwargs)


class Responses:
    def __init__(self, *replies: SimpleNamespace, count: int = 20) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, object]] = []
        self.counts: list[dict[str, object]] = []
        self.count_value = count
        self.input_tokens = SimpleNamespace(count=self.count)

    def create(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        return responses_view(self.replies.pop(0))

    def count(self, **kwargs: object) -> SimpleNamespace:
        self.counts.append(kwargs)
        return SimpleNamespace(input_tokens=self.count_value)


class AsyncResponses(Responses):
    def __init__(self, *replies: SimpleNamespace, count: int = 20) -> None:
        super().__init__(*replies, count=count)
        self.input_tokens = SimpleNamespace(count=self.acount)

    async def create(self, **kwargs: object) -> SimpleNamespace:
        return super().create(**kwargs)

    async def acount(self, **kwargs: object) -> SimpleNamespace:
        return super().count(**kwargs)


def memory(
    path: Path, *, namespace: str = "person", mode: str = "cosine", vectors=None
) -> tuple[Memory, Embeddings]:
    embeddings = Embeddings(vectors)
    client = SimpleNamespace(embeddings=embeddings)
    return (
        Memory(path, namespace=namespace, embedder=OpenAIEmbedder(client=client), search_mode=mode),
        embeddings,
    )


def test_M1_M2_M3_persistence_crud_and_namespaces(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    subject, _ = memory(path)
    record = subject.add("Ada prefers teal", metadata={"source": "user", "active": True})
    assert record.created_at.tzinfo is not None
    reopened, _ = memory(path)
    assert reopened.get(record.id).text == "Ada prefers teal"
    assert reopened.list()[0].metadata == {"source": "user", "active": True}
    other, _ = memory(path, namespace="other")
    assert other.get(record.id) is None and other.delete(record.id) is False
    changed = reopened.update(record.id, "Ada prefers blue")
    assert changed.created_at == record.created_at and changed.updated_at >= record.updated_at
    assert reopened.search("blue")[0].record.text == "Ada prefers blue"
    assert reopened.delete(record.id) is True and reopened.delete(record.id) is False
    assert reopened.list() == [] and reopened.clear() == 0


@pytest.mark.parametrize("bad", ["", "  ", 42, None])
def test_M1_invalid_namespace_before_db(tmp_path: Path, bad: object) -> None:
    embedder = OpenAIEmbedder(client=SimpleNamespace(embeddings=Embeddings()))
    with pytest.raises(InvalidMemoryError):
        Memory(tmp_path / "m.db", namespace=bad, embedder=embedder)
    assert not (tmp_path / "m.db").exists()


def test_M1_invalid_operations_do_not_embed(tmp_path: Path) -> None:
    subject, fake = memory(tmp_path / "m.db")
    for text in ("", "  ", 3):
        with pytest.raises(InvalidMemoryError):
            subject.add(text)
    for metadata in ({"": "x"}, {"nested": [1]}, {"n": math.nan}):
        with pytest.raises(InvalidMemoryError):
            subject.add("valid", metadata=metadata)
    for k in (0, -1, True, 2.5):
        with pytest.raises(InvalidMemoryError):
            subject.search("valid", k=k)
    assert fake.calls == []


def test_M1_invalid_policy(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")
    for kwargs in ({"recall_k": True}, {"max_transcript_tokens": 0}, {"auto_update": 1}):
        with pytest.raises(AgentConfigurationError):
            MemoryPolicy(subject, **kwargs)


def test_M2_M7_bad_schema_and_hybrid_index_update(tmp_path: Path) -> None:
    path = tmp_path / "foreign.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE other (value TEXT)")
    with pytest.raises(MemoryStoreError):
        memory(path)
    subject, _ = memory(tmp_path / "m.db", mode="hybrid")
    original = subject.add("silver star")
    assert subject.search("silver")[0].record.id == original.id
    subject.update(original.id, "green moon")
    assert subject.search("silver")[0].bm25_rank is None
    assert subject.search("green")[0].bm25_rank == 1
    subject.delete(original.id)
    assert subject.search("green") == []


def test_M4_embedding_order_and_options() -> None:
    class Reversed:
        def create(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs == {"model": "custom", "input": ["one", "two"], "dimensions": 2}
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=1, embedding=[0.0, 1.0]),
                    SimpleNamespace(index=0, embedding=[1.0, 0.0]),
                ],
                usage=SimpleNamespace(prompt_tokens=7),
            )

    embedder = OpenAIEmbedder(
        "custom",
        dimensions=2,
        api_key="never-log-this-key",
        client=SimpleNamespace(embeddings=Reversed()),
    )
    assert embedder.name == "custom:2"
    assert embedder.embed(["one", "two"]) == [(1.0, 0.0), (0.0, 1.0)]
    assert "never-log-this-key" not in repr(embedder)


def test_M4_key_precedence_and_owned_client(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, object]] = []

    class Owned:
        embeddings = Embeddings()

        def __init__(self, **kwargs: object) -> None:
            seen.append(kwargs)

        def __enter__(self) -> Owned:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    monkeypatch.setattr(openai, "OpenAI", Owned)
    embedder = OpenAIEmbedder(api_key="explicit-key", base_url="https://example.test", timeout=5)
    assert embedder.embed(["fact"])
    assert seen[0]["api_key"] == "explicit-key"
    assert seen[0]["max_retries"] == 0
    assert seen[0]["base_url"] == "https://example.test"
    assert seen[0]["timeout"] == 5


def test_M5_invalid_embedding_response(tmp_path: Path) -> None:
    class Bad:
        def create(self, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[float("nan")])])

    subject = Memory(
        tmp_path / "m.db",
        namespace="person",
        embedder=OpenAIEmbedder(client=SimpleNamespace(embeddings=Bad())),
    )
    with pytest.raises(Exception, match="Invalid embedding response"):
        subject.add("fact")
    assert subject.list() == []


def test_M5_M6_cosine_order_filter_and_mismatch(tmp_path: Path) -> None:
    vectors = {"red": (1.0, 0.0), "blue": (0.0, 1.0), "query": (1.0, 0.0)}
    subject, _ = memory(tmp_path / "m.db", vectors=vectors)
    subject.add("red", metadata={"active": True})
    subject.add("blue", metadata={"active": 1})
    hits = subject.search("query", k=2)
    assert [hit.record.text for hit in hits] == ["red", "blue"]
    assert hits[0].cosine == pytest.approx(1) and hits[1].cosine == pytest.approx(0)
    assert [hit.record.text for hit in subject.search("query", filter={"active": True})] == ["red"]
    assert subject.search("query", min_score=0.5)[0].record.text == "red"
    different = OpenAIEmbedder(model="another", client=SimpleNamespace(embeddings=Embeddings()))
    mismatch = Memory(tmp_path / "m.db", namespace="person", embedder=different)
    with pytest.raises(EmbeddingMismatchError):
        mismatch.search("query")


def test_M7_M8_hybrid_and_similarity_resolution(tmp_path: Path) -> None:
    vectors = {
        "Ada likes teal": (1.0, 0.0),
        "Ada likes blue": (0.98, 0.2),
        "orchid garden": (0.0, 1.0),
        "teal": (0.0, 1.0),
    }
    subject, _ = memory(tmp_path / "m.db", mode="hybrid", vectors=vectors)
    first = subject.remember("Ada likes teal")
    assert first.status == "added"
    assert subject.remember("Ada likes teal").status == "duplicate"
    near = subject.remember("Ada likes blue")
    assert near.status == "similar" and len(subject.list()) == 1
    assert first.record is not None
    updated = subject.remember("Ada likes blue", resolution="replace", replace_id=first.record.id)
    assert updated.status == "updated" and len(subject.list()) == 1
    subject.add("orchid garden")
    assert subject.search("teal")
    subject.remember("Ada likes teal", resolution="keep_both")
    assert len(subject.list()) == 3
    assert subject.remember("Ada likes teal", resolution="skip").status == "duplicate"
    with pytest.raises(InvalidMemoryError):
        subject.remember("a different fact", resolution="replace", replace_id="foreign")
    assert subject.search('" OR silver: (')[0].record


def test_M8_skip_near_match_and_keep_both(tmp_path: Path) -> None:
    vectors = {"old preference": (1.0, 0.0), "new preference": (0.99, 0.1)}
    subject, _ = memory(tmp_path / "m.db", vectors=vectors)
    subject.add("old preference")
    assert subject.remember("new preference").status == "similar"
    assert subject.remember("new preference", resolution="skip").status == "skipped"
    assert len(subject.list()) == 1
    assert subject.remember("new preference", resolution="keep_both").status == "kept_both"
    assert len(subject.list()) == 2


def test_M9_threaded_and_async_writes(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda i: subject.add(f"fact {i}"), range(16)))
    assert len(subject.list()) == 16


def test_M8_concurrent_dedup(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")
    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(
            executor.map(lambda _: subject.remember("Ada likes teal").status, range(16))
        )
    assert outcomes.count("added") == 1
    assert outcomes.count("duplicate") == 15
    assert len(subject.list()) == 1


def test_M10_snapshot_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "m.db"
    store = ConversationStore(path, namespace="person")
    store.save("empty", Conversation())
    loaded = ConversationStore(path, namespace="person").load("empty")
    assert loaded is not None and loaded.items == ()
    assert store.delete("empty") is True
    assert store.load("empty") is None


def test_M10_bound_snapshot_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "m.db"
    responses = Responses(final("hello"))
    llm = LLM("m", client=SimpleNamespace(responses=responses))
    agent = Agent(llm=llm, role="Assistant", goal="Answer")
    original = agent.run("hi", conversation=Conversation()).conversation
    assert original is not None
    store = ConversationStore(path, namespace="person")
    store.save("chat", original)
    restored = ConversationStore(path, namespace="person").load("chat")
    assert restored is not original and restored is not None
    assert restored.items == original.items and restored.model == original.model
    other = ConversationStore(path, namespace="other")
    assert other.load("chat") is None and other.delete("chat") is False


def test_M10_corrupt_snapshot_rejected(tmp_path: Path) -> None:
    path = tmp_path / "m.db"
    store = ConversationStore(path, namespace="person")
    with sqlite3.connect(path) as db:
        db.execute(
            "INSERT INTO conversation_snapshots(namespace,key,payload) VALUES (?,?,?)",
            (
                "person",
                "bad",
                '{"items":[{"role":"system","content":"x"}],"model":"m","digest":"d"}',
            ),
        )
    with pytest.raises(MemoryStoreError):
        store.load("bad")


def test_M11_M12_M15_M18_auto_recall_and_memory_agent(tmp_path: Path) -> None:
    subject, embeddings = memory(tmp_path / "m.db")
    subject.add("Ada likes teal")
    responses = Responses(final("Got it"), call("Ada likes blue"), final("done"))
    client = SimpleNamespace(responses=responses)
    agent = Agent(
        llm=LLM("m", client=client),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(subject),
    )
    with pytest.raises(MemoryUpdateError) as caught:
        agent.run("Ada likes blue", conversation=Conversation())
    assert caught.value.primary_result.output == "Got it"
    assert caught.value.writes[0].status == "similar"
    assert RECALL_HEADER in responses.calls[0]["input"][1]["content"]
    assert responses.calls[1]["tools"][0]["name"] == "remember"
    assert len(embeddings.calls) >= 2


def test_M13_original_input_in_continuation(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")
    subject.add("Ada likes teal")
    responses = Responses(final("blue"))
    agent = Agent(
        llm=LLM("m", client=SimpleNamespace(responses=responses)),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(subject, auto_update=False),
    )
    result = agent.run("What does Ada like?", conversation=Conversation())
    assert result.conversation is not None
    assert result.conversation.items[0]["content"] == "What does Ada like?"
    assert RECALL_HEADER in result.request_items[1]["content"]
    assert result.memory_embedding_usage.calls == 1


def test_M13_M14_recall_budget_and_failure_before_generation(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")
    subject.add("Ada likes teal")
    responses = Responses(count=300)
    client = SimpleNamespace(responses=responses)
    agent = Agent(
        llm=LLM("m", client=client),
        role="Assistant",
        goal="Answer",
        context=ContextPolicy(100, output_reserve=10),
        memory=MemoryPolicy(subject, auto_update=False),
    )
    with pytest.raises(ContextBudgetExceededError):
        agent.run("What does Ada like?", conversation=Conversation())
    assert responses.calls == [] and responses.counts


def test_M14_recall_failure_before_primary_call(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")
    subject.add("fact")
    responses = Responses(final("unused"))
    agent = Agent(
        llm=LLM("m", client=SimpleNamespace(responses=responses)),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(subject, auto_update=False),
    )
    subject.embedder._client.embeddings.create = lambda **kwargs: (_ for _ in ()).throw(
        LLMError("embedding failed")
    )
    with pytest.raises(LLMError):
        agent.run("question")
    assert responses.calls == []


def test_M19_primary_failure_never_extracts(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")
    responses = Responses()
    agent = Agent(
        llm=LLM("m", client=SimpleNamespace(responses=responses)),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(subject),
    )
    with pytest.raises(IndexError):
        agent.run("question")
    assert subject.list() == [] and responses.counts == []


def test_M21_orchestration_uses_configured_memory(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")
    subject.add("Ada likes teal")
    responses = Responses(final("teal"))
    agent = Agent(
        llm=LLM("m", client=SimpleNamespace(responses=responses)),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(subject, auto_update=False),
    )
    workflow = Legion(tasks=[Task(description="Answer", expected_output="One word", agent=agent)])
    assert workflow.run("What does Ada like?").output == "teal"
    assert RECALL_HEADER in responses.calls[0]["input"][1]["content"]


def test_M18_successful_sync_write_and_reopen(tmp_path: Path) -> None:
    path = tmp_path / "m.db"
    subject, _ = memory(path)
    responses = Responses(final("Understood"), call("Ada likes teal"), final("done"))
    client = SimpleNamespace(responses=responses)
    agent = Agent(
        llm=LLM("m", client=client),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(subject),
    )
    result = agent.run("Remember that Ada likes teal")
    assert result.output == "Understood" and result.memory_update is not None
    assert [write.status for write in result.memory_update.writes] == ["added"]
    assert result.usage.total_tokens == 5
    assert result.memory_update.usage.total_tokens == 10
    assert result.memory_embedding_usage.calls == 1
    assert result.memory_embedding_usage.input_tokens == 3
    assert result.model_dump()["memory_update"]["writes"][0]["status"] == "added"
    reopened, _ = memory(path)
    assert reopened.search("teal")[0].record.text == "Ada likes teal"


def test_M16_chunk_summary_is_ordered(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")

    class LengthResponses(Responses):
        def __init__(self) -> None:
            super().__init__()
            self.input_tokens = SimpleNamespace(count=self.count)

        def count(self, **kwargs: object) -> SimpleNamespace:
            self.counts.append(kwargs)
            items = kwargs["input"]
            assert isinstance(items, list)
            length = sum(len(item.get("content", "")) for item in items)
            return SimpleNamespace(input_tokens=length)

        def create(self, **kwargs: object) -> SimpleNamespace:
            self.calls.append(kwargs)
            items = kwargs["input"]
            assert isinstance(items, list)
            if items[0]["content"] == MEMORY_SUMMARY_PROMPT:
                return final("short summary")
            if "tools" in kwargs:
                return final("done")
            return final("primary answer")

    responses = LengthResponses()
    agent = Agent(
        llm=LLM("m", client=SimpleNamespace(responses=responses)),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(
            subject,
            max_transcript_tokens=950,
            summary_chunk_tokens=400,
            max_chunks_per_pass=32,
        ),
    )
    result = agent.run("A" * 1000)
    assert result.memory_update is not None
    assert result.memory_update.summary_calls >= 2
    summaries = [
        request
        for request in responses.calls
        if request["input"][0]["content"] == MEMORY_SUMMARY_PROMPT
    ]
    assert len(summaries) == result.memory_update.summary_calls
    extractor = next(request for request in responses.calls if "tools" in request)
    assert extractor["input"][1]["content"].startswith(MEMORY_EXTRACTION_PREFIX)
    assert "Summary 1:" in extractor["input"][1]["content"]


@pytest.mark.asyncio
async def test_M16_async_chunk_summary(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")

    class AsyncLengthResponses(AsyncResponses):
        async def acount(self, **kwargs: object) -> SimpleNamespace:
            items = kwargs["input"]
            assert isinstance(items, list)
            self.counts.append(kwargs)
            return SimpleNamespace(input_tokens=sum(len(item.get("content", "")) for item in items))

        async def create(self, **kwargs: object) -> SimpleNamespace:
            self.calls.append(kwargs)
            items = kwargs["input"]
            assert isinstance(items, list)
            if items[0]["content"] == MEMORY_SUMMARY_PROMPT:
                return final("short summary")
            if "tools" in kwargs:
                return final("done")
            return final("primary answer")

    responses = AsyncLengthResponses()
    client = SimpleNamespace(responses=responses)
    agent = Agent(
        llm=LLM("m", client=client, async_client=client),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(
            subject,
            max_transcript_tokens=950,
            summary_chunk_tokens=400,
            max_chunks_per_pass=32,
        ),
    )
    result = await agent.arun("A" * 1000)
    assert result.memory_update is not None
    assert result.memory_update.summary_calls >= 2
    assert result.memory_update.usage.total_tokens > result.usage.total_tokens


def test_M22_metadata_only_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    subject, _ = memory(tmp_path / "m.db")
    caplog.set_level(logging.DEBUG, logger="legion")
    secret = "private fact marker"
    subject.add(secret, metadata={"private": secret})
    subject.search(secret)
    assert any(getattr(record, "operation", None) == "add" for record in caplog.records)
    assert any(getattr(record, "operation", None) == "search" for record in caplog.records)
    assert secret not in caplog.text


def test_M22_api_key_redacted_from_memory_metadata_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    key = "test-private-key"
    embedder = OpenAIEmbedder(api_key=key, client=SimpleNamespace(embeddings=Embeddings()))
    subject = Memory(tmp_path / "m.db", namespace=f"user-{key}", embedder=embedder)
    caplog.set_level(logging.DEBUG, logger="legion")
    subject.add("a fact")
    assert key not in caplog.text


@pytest.mark.asyncio
async def test_M20_async_recall_and_update(tmp_path: Path) -> None:
    async_embeddings = AsyncEmbeddings()
    embedder = OpenAIEmbedder(
        client=SimpleNamespace(embeddings=Embeddings()),
        async_client=SimpleNamespace(embeddings=async_embeddings),
    )
    subject = Memory(tmp_path / "m.db", namespace="person", embedder=embedder)
    responses = AsyncResponses(final("Got it"), call("Ada likes teal"), final("done"))
    client = SimpleNamespace(responses=responses)
    agent = Agent(
        llm=LLM("m", client=client, async_client=client),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(subject),
    )
    result = await agent.arun("Remember that Ada likes teal")
    assert result.output == "Got it"
    assert result.memory_update is not None
    assert result.memory_update.writes[0].status == "added"
    assert subject.list()[0].text == "Ada likes teal"
    assert async_embeddings.calls


@pytest.mark.asyncio
async def test_M20_async_cancel_waits_for_sqlite_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sync = Embeddings()
    async_embed = AsyncEmbeddings()
    subject = Memory(
        tmp_path / "m.db",
        namespace="person",
        embedder=OpenAIEmbedder(
            client=SimpleNamespace(embeddings=sync),
            async_client=SimpleNamespace(embeddings=async_embed),
        ),
    )
    started = threading.Event()
    release = threading.Event()
    original = subject._add_embedded

    def delayed(*args: object) -> object:
        started.set()
        assert release.wait(timeout=3)
        return original(*args)

    monkeypatch.setattr(subject, "_add_embedded", delayed)
    pending = asyncio.create_task(subject.aadd("Ada likes teal"))
    assert await asyncio.to_thread(started.wait, 3)
    pending.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert len(subject.list()) == 1


def test_M17_transcript_too_long_has_primary_result(tmp_path: Path) -> None:
    subject, _ = memory(tmp_path / "m.db")
    responses = Responses(final("answer"), count=1000)
    agent = Agent(
        llm=LLM("m", client=SimpleNamespace(responses=responses)),
        role="Assistant",
        goal="Answer",
        memory=MemoryPolicy(subject, max_transcript_tokens=10, summary_chunk_tokens=10),
    )
    with pytest.raises(MemoryTranscriptTooLongError) as caught:
        agent.run("hi")
    assert caught.value.primary_result.output == "answer"
    assert len(responses.calls) == 1
