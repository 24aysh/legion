"""Offline two-turn conversation with a scripted native compaction response."""

from copy import deepcopy
from types import SimpleNamespace

from legion import LLM, Agent, ContextPolicy, Conversation


class Output(SimpleNamespace):
    def model_dump(self, **_options: object) -> dict[str, object]:
        return deepcopy(self.wire)


class ScriptedResponses:
    def __init__(self) -> None:
        self._turn = 0
        self._counts = iter((5, 90, 20, 30))
        self.input_tokens = SimpleNamespace(count=self.count)

    def count(self, **_request: object) -> SimpleNamespace:
        return SimpleNamespace(input_tokens=next(self._counts))

    def compact(self, **_request: object) -> SimpleNamespace:
        return SimpleNamespace(output=[{"type": "compaction", "encrypted_content": "demo"}])

    def create(self, **_request: object) -> SimpleNamespace:
        self._turn += 1
        text = "Hello." if self._turn == 1 else "We can continue."
        wire = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }
        output = Output(
            type="message",
            content=[SimpleNamespace(type="output_text", text=text)],
            wire=wire,
        )
        return SimpleNamespace(
            id=f"demo-{self._turn}",
            model="demo-model",
            status="completed",
            usage=None,
            output=[output],
        )


def main() -> None:
    client = SimpleNamespace(responses=ScriptedResponses())
    agent = Agent(
        llm=LLM("demo-model", client=client),
        role="Helper",
        goal="Answer clearly",
        context=ContextPolicy(max_context_tokens=100, output_reserve=10),
    )
    conversation = Conversation()
    for text in ("Say hello.", "Continue our conversation."):
        result = agent.run(text, conversation=conversation)
        print(result.output)
        for event in result.compactions:
            print(
                f"Compacted: {event.input_tokens_before} -> {event.input_tokens_after} input tokens"
            )
        assert result.conversation is not None
        conversation = result.conversation


if __name__ == "__main__":
    main()
