"""Strict downstream typing for the v5.3 public API."""

from legion import Agent, EvaluatorOptimizer, OptimizationResult, Task


def refine(task: Task, critic: Agent) -> OptimizationResult:
    optimizer = EvaluatorOptimizer(task=task, critic=critic, max_rounds=3)
    result: OptimizationResult = optimizer.run("work")
    output: str = result.rounds[-1].writer.output
    tokens: int = result.usage.total_tokens
    assert output == result.output and tokens >= 0
    return result
