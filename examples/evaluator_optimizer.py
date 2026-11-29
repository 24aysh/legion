"""Offline writer–critic refinement; run with: uv run python examples/evaluator_optimizer.py."""

from types import SimpleNamespace

from legion import LLM, Agent, EvaluatorOptimizer, Task


class ScriptedClient:
    def __init__(self, *answers: str) -> None:
        self.answers = iter(answers)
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
                    content=[SimpleNamespace(type="output_text", text=next(self.answers))],
                )
            ],
        )


def main() -> None:
    writer = Agent(
        llm=LLM(
            "offline",
            client=ScriptedClient(
                "Vector databases store embeddings.",
                "Vector databases index embeddings for similarity search, "
                "with recall–latency tradeoffs.",
            ),
        ),
        role="Writer",
        goal="Explain technical topics clearly",
    )
    critic = Agent(
        llm=LLM(
            "offline",
            client=ScriptedClient(
                '{"accepted":false,"feedback":"Mention indexing and a tradeoff."}',
                '{"accepted":true,"feedback":""}',
            ),
        ),
        role="Critic",
        goal="Review explanations against their expected output",
    )
    optimizer = EvaluatorOptimizer(
        task=Task(
            description="Explain vector databases to a beginner.",
            expected_output="One sentence mentioning indexing, similarity search, and a tradeoff.",
            agent=writer,
        ),
        critic=critic,
        max_rounds=3,
    )
    result = optimizer.run("What is a vector database?")
    for item in result.rounds:
        print(f"Round {item.number}: {item.writer.output}")
        print(f"  Accepted: {item.accepted}; feedback: {item.feedback or '(none)'}")
    print(f"Final accepted output: {result.output}")


if __name__ == "__main__":
    main()
