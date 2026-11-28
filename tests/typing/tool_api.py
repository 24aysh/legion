"""C28: typed callers can use public tool and loop contracts."""

from legion import (
    LLM,
    Agent,
    AgentResult,
    MaxIterationsError,
    Message,
    Step,
    Tool,
    ToolCall,
    ToolCallError,
    ToolExecution,
    tool,
)


@tool
def add(a: int, b: int) -> int:
    """Add integers."""
    return a + b


def run(llm: LLM) -> str:
    selected: Tool = add
    agent = Agent(llm=llm, role="Calculator", goal="Add", tools=[selected])
    result: AgentResult = agent.run("2+3")
    step: Step = result.steps[0]
    calls: list[ToolCall] = step.response.tool_calls
    execution: ToolExecution = step.tool_executions[0]
    messages: list[Message] = result.messages
    return f"{result.output}: {calls[0].id}: {execution.output}: {len(messages)}"


def handle(error: MaxIterationsError, invalid: ToolCallError) -> str:
    partial: AgentResult = error.result
    call_id: str = invalid.tool_call_id
    return partial.output + call_id
