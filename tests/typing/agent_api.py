"""B19: public agent API type-checks for ordinary sync and async callers."""

from legion import LLM, Agent, AgentError, AgentResult, LLMResponse, Message, Usage


def create_agent(llm: LLM) -> Agent:
    return Agent(llm=llm, role="Analyst", goal="Explain clearly", persona="Be concise")


def sync_example(agent: Agent) -> str:
    role: str = agent.role
    goal: str = agent.goal
    persona: str | None = agent.persona
    prompt: str = agent.system_prompt
    llm: LLM = agent.llm
    result: AgentResult = agent.run(f"{role}: {goal}: {persona}: {prompt}: {llm!r}")
    response: LLMResponse = result.response
    messages: list[Message] = result.messages
    usage: Usage = result.usage
    return f"{result.output}: {response.id}: {len(messages)}: {usage.total_tokens}"


async def async_example(agent: Agent) -> AgentResult:
    return await agent.arun("hi")


def incomplete_response(error: AgentError) -> LLMResponse | None:
    return error.response
