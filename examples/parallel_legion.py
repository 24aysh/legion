"""Offline three-researcher fan-out with a writer merger; no API key needed."""

from time import perf_counter
from types import SimpleNamespace

from legion import LLM, Agent, ParallelLegion, Task


class Client:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            id="offline",
            model="offline",
            status="completed",
            usage=SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
            output=[
                SimpleNamespace(
                    type="message",
                    role="assistant",
                    content=[SimpleNamespace(type="output_text", text=self.answer)],
                )
            ],
        )


def make_agent(role: str, answer: str) -> Agent:
    return Agent(llm=LLM("offline", client=Client(answer)), role=role, goal="Explain clearly")


def main() -> None:
    tasks = [
        Task(
            name="indexing",
            description="Research vector indexing",
            expected_output="Key facts",
            agent=make_agent("Index researcher", "Indexes narrow nearest-neighbor search."),
        ),
        Task(
            name="retrieval",
            description="Research retrieval",
            expected_output="Key facts",
            agent=make_agent("Retrieval researcher", "Embeddings enable semantic search."),
        ),
        Task(
            name="tradeoffs",
            description="Research tradeoffs",
            expected_output="Key facts",
            agent=make_agent("Tradeoff researcher", "Recall, latency, and memory trade off."),
        ),
    ]
    runner = ParallelLegion(
        tasks=tasks,
        merger=make_agent(
            "Writer",
            "Vector databases search embeddings using indexes; tune recall, latency, and memory.",
        ),
        max_concurrency=3,
    )
    started = perf_counter()
    result = runner.run("Explain vector databases")
    elapsed = perf_counter() - started
    for item in result.task_results:
        print(f"{item.task_name}: {item.output}")
    print(f"Merged: {result.output}")
    print(f"Elapsed run time: {elapsed:.3f}s")


if __name__ == "__main__":
    main()
