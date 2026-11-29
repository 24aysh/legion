"""E19: public v5.0 orchestration API under strict typing."""

from legion import (
    Agent,
    Legion,
    LegionResult,
    OrchestrationConfigurationError,
    OrchestrationError,
    OrchestrationInputError,
    Task,
    TaskExecutionError,
    TaskResult,
)


def run_workflow(agent: Agent) -> tuple[TaskResult, LegionResult]:
    task = Task(description="Research", expected_output="Facts", agent=agent, name="research")
    workflow = Legion(tasks=[task])
    agents: tuple[Agent, ...] = workflow.agents
    result = workflow.run("Explain")
    item: TaskResult = result["research"]
    error_types: tuple[type[OrchestrationError], ...] = (
        OrchestrationConfigurationError,
        OrchestrationInputError,
        TaskExecutionError,
    )
    assert agents and error_types
    return item, result


async def arun_workflow(workflow: Legion) -> LegionResult:
    return await workflow.arun("Explain")
