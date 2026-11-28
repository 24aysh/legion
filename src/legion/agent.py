"""One-shot agent prompt construction and execution."""

from pydantic import BaseModel, ConfigDict, Field

from .exceptions import AgentConfigurationError, AgentError, InvalidMessageError
from .llm import LLM, LLMResponse, Message, Usage


class AgentResult(BaseModel):
    """Normalized output and request metadata for one agent run."""

    model_config = ConfigDict(strict=True, extra="forbid")

    output: str = Field(repr=False)
    response: LLMResponse = Field(repr=False)
    messages: list[Message] = Field(repr=False)
    usage: Usage

    def __str__(self) -> str:
        return self.output


def _result(response: LLMResponse, messages: list[Message]) -> AgentResult:
    if response.finish_reason != "stop":
        raise AgentError("Agent did not produce a complete response.", response=response)
    return AgentResult(
        output=response.content,
        response=response,
        messages=messages,
        usage=response.usage,
    )


class Agent:
    """Reusable agent configuration with isolated one-shot runs."""

    __slots__ = ("_llm", "_role", "_goal", "_persona", "_system_prompt")

    def __init__(
        self,
        *,
        llm: LLM,
        role: str,
        goal: str,
        persona: str | None = None,
    ) -> None:
        if not isinstance(llm, LLM):
            raise AgentConfigurationError("llm must be an LLM instance.")
        for name, value in (("role", role), ("goal", goal)):
            if not isinstance(value, str) or not value.strip():
                raise AgentConfigurationError(f"{name} must be a nonblank string.")
        if persona is not None and (not isinstance(persona, str) or not persona.strip()):
            raise AgentConfigurationError("persona must be a nonblank string when provided.")

        self._llm = llm
        self._role = role
        self._goal = goal
        self._persona = persona
        parts = [f"You are {role}.", f"Your goal: {goal}"]
        if persona is not None:
            parts.append(f"Persona: {persona}")
        self._system_prompt = "\n\n".join(parts)

    def __repr__(self) -> str:
        return "Agent()"

    @property
    def llm(self) -> LLM:
        return self._llm

    @property
    def role(self) -> str:
        return self._role

    @property
    def goal(self) -> str:
        return self._goal

    @property
    def persona(self) -> str | None:
        return self._persona

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def _messages(self, input: str) -> list[Message]:
        if not isinstance(input, str) or not input.strip():
            raise InvalidMessageError("Agent input must be a nonblank string.")
        return [
            Message(role="system", content=self._system_prompt),
            Message(role="user", content=input),
        ]

    def run(self, input: str) -> AgentResult:
        messages = self._messages(input)
        return _result(self._llm.complete(messages), messages)

    async def arun(self, input: str) -> AgentResult:
        messages = self._messages(input)
        return _result(await self._llm.acomplete(messages), messages)
