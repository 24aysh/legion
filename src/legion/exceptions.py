"""Stable exception types for callers; provider failures retain their causes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .agent import AgentResult
    from .checkpoint import Checkpoint
    from .hierarchy import HierarchicalResult
    from .llm.models import LLMResponse
    from .memory import MemoryWrite
    from .optimizer import OptimizationPartialResult
    from .orchestration import LegionResult
    from .parallel import ParallelPartialResult


class LegionError(Exception):
    """Base class for Legion failures."""


class ConfigurationError(LegionError):
    """Invalid local configuration."""


class RetryConfigurationError(ConfigurationError):
    """Invalid LLM retry policy."""


class InvalidMessageError(LegionError, ValueError):
    """Invalid text conversation."""


class LLMError(LegionError):
    """Provider request or response failure."""


class AuthenticationError(LLMError):
    """Provider denied access."""


class RateLimitError(LLMError):
    """Provider rate limit reached."""


class LLMTimeoutError(LLMError):
    """Provider request timed out."""


class LLMConnectionError(LLMError):
    """Provider connection failed."""


class BadRequestError(LLMError):
    """Provider rejected the request."""


class ContextLengthExceededError(BadRequestError):
    """Provider context window exceeded."""


class InvalidMemoryError(LegionError, ValueError):
    """Invalid memory operation input."""


class MemoryStoreError(LegionError):
    """The local memory database could not complete an operation."""


class EmbeddingMismatchError(LegionError):
    """Stored and requested embedding spaces differ."""


class AgentError(LegionError):
    """An agent run did not produce a complete result."""

    response: LLMResponse | None

    def __init__(self, message: str, *, response: LLMResponse | None = None) -> None:
        super().__init__(message)
        self.response = response


class AgentConfigurationError(AgentError):
    """Invalid agent configuration."""


class ContextBudgetExceededError(AgentError):
    """The next request exceeds the caller's context budget."""

    input_tokens: int
    budget: int

    def __init__(self, input_tokens: int, budget: int) -> None:
        super().__init__("Context budget exceeded.")
        self.input_tokens = input_tokens
        self.budget = budget


class MemoryUpdateError(AgentError):
    """Automatic memory updating failed after a primary answer succeeded."""

    def __init__(self, primary_result: AgentResult, writes: list[MemoryWrite]) -> None:
        super().__init__("Automatic memory update failed.")
        self.primary_result = primary_result
        self.writes = writes


class MemoryTranscriptTooLongError(MemoryUpdateError):
    """The complete readable transcript cannot fit the bounded memory pass."""


class ToolDefinitionError(LegionError):
    """Invalid tool declaration."""


class ToolCallError(AgentError):
    """Unknown tool or invalid model arguments."""

    tool_call_id: str
    reason: Literal["unknown_tool", "invalid_arguments"]

    def __init__(
        self,
        tool_call_id: str,
        reason: Literal["unknown_tool", "invalid_arguments"],
        *,
        response: LLMResponse,
    ) -> None:
        super().__init__("Model tool call is invalid.", response=response)
        self.tool_call_id = tool_call_id
        self.reason = reason


class ToolExecutionError(AgentError):
    """A tool failed during execution or output serialization."""

    tool_call_id: str

    def __init__(self, tool_call_id: str, *, response: LLMResponse) -> None:
        super().__init__("Tool execution failed.", response=response)
        self.tool_call_id = tool_call_id


class MaxIterationsError(AgentError):
    """The model request budget was exhausted."""

    result: AgentResult

    def __init__(self, result: AgentResult) -> None:
        super().__init__("Agent iteration limit reached.", response=result.response)
        self.result = result


class MaxToolCallsError(AgentError):
    """The tool call budget was exhausted."""

    result: AgentResult

    def __init__(self, result: AgentResult) -> None:
        super().__init__("Agent tool call limit reached.", response=result.response)
        self.result = result


class DelegationError(AgentError):
    """A spawned worker failed."""

    def __init__(self, partial_result: AgentResult, tool_call_id: str) -> None:
        super().__init__("Delegated worker failed.", response=partial_result.response)
        self.partial_result = partial_result
        self.tool_call_id = tool_call_id


class DelegationLimitError(AgentError):
    """The per-run spawned-worker budget was exhausted."""

    def __init__(self, partial_result: AgentResult, limit: int) -> None:
        super().__init__("Agent worker limit reached.", response=partial_result.response)
        self.partial_result = partial_result
        self.limit = limit


class OrchestrationError(LegionError):
    """A sequential orchestration could not complete."""


class OrchestrationConfigurationError(OrchestrationError):
    """Invalid task or orchestration configuration."""


class OrchestrationInputError(OrchestrationError, ValueError):
    """Invalid orchestration input."""


class StateGraphError(OrchestrationError):
    """A state graph could not complete."""


class CheckpointError(StateGraphError):
    """A durable graph checkpoint could not be read or written."""

    def __init__(
        self, execution_id: str, category: str, checkpoint: Checkpoint | None = None
    ) -> None:
        super().__init__(f"Checkpoint {category} failed.")
        self.execution_id = execution_id
        self.checkpoint = checkpoint


class CheckpointBusyError(CheckpointError):
    """Another owner is executing this checkpoint."""


class CheckpointVersionError(CheckpointError):
    """Checkpoint and compiled graph versions differ."""


class StateGraphConfigurationError(StateGraphError):
    """Invalid state graph definition."""


class StateGraphInputError(StateGraphError, ValueError):
    """Invalid initial graph state."""


class StateGraphExecutionError(StateGraphError):
    """A node, update, route, or output failed."""

    phase: Literal["node", "update", "route", "output", "no_path"]
    node_name: str | None
    partial_state: dict[str, object]
    completed_nodes: tuple[str, ...]

    def __init__(
        self,
        phase: Literal["node", "update", "route", "output", "no_path"],
        node_name: str | None,
        partial_state: dict[str, object],
        completed_nodes: tuple[str, ...],
    ) -> None:
        super().__init__(f"State graph {phase} failed.")
        self.phase = phase
        self.node_name = node_name
        self.partial_state = partial_state
        self.completed_nodes = completed_nodes


class StateGraphConflictError(StateGraphExecutionError):
    """Multiple nodes wrote the same state key in one super-step."""

    key: str
    writers: tuple[str, ...]

    def __init__(
        self,
        key: str,
        writers: tuple[str, ...],
        partial_state: dict[str, object],
        completed_nodes: tuple[str, ...],
    ) -> None:
        super().__init__("update", None, partial_state, completed_nodes)
        self.key = key
        self.writers = writers


class RoutingConfigurationError(OrchestrationError):
    """Invalid router or route configuration."""


class RoutingError(OrchestrationError):
    """No route could be selected."""

    def __init__(self, router_calls: list[AgentResult]) -> None:
        super().__init__("Routing failed.")
        self.router_calls = router_calls


class RoutedAgentError(OrchestrationError):
    """The chosen route's agent failed."""

    def __init__(self, route_name: str, router_calls: list[AgentResult]) -> None:
        super().__init__("Routed agent failed.")
        self.route_name = route_name
        self.router_calls = router_calls


class TaskExecutionError(OrchestrationError):
    """An assigned agent failed; completed tasks remain inspectable."""

    task_name: str
    partial_result: LegionResult

    def __init__(self, task_name: str, partial_result: LegionResult) -> None:
        super().__init__(f"Task '{task_name}' failed.")
        self.task_name = task_name
        self.partial_result = partial_result


class HierarchyError(OrchestrationError):
    """A hierarchical orchestration could not complete."""


class HierarchyConfigurationError(HierarchyError):
    """Invalid hierarchical configuration."""


class HierarchyLimitError(HierarchyError):
    """A hierarchy budget was exhausted."""

    partial_result: HierarchicalResult
    reason: Literal["manager_decisions", "task_revisions"]

    def __init__(
        self,
        reason: Literal["manager_decisions", "task_revisions"],
        partial_result: HierarchicalResult,
    ) -> None:
        super().__init__(f"Hierarchy {reason} limit reached.")
        self.reason = reason
        self.partial_result = partial_result


class HierarchyTaskError(HierarchyError):
    """A manager or worker run failed."""

    task_name: str | None
    partial_result: HierarchicalResult

    def __init__(self, task_name: str | None, partial_result: HierarchicalResult) -> None:
        super().__init__("Hierarchy agent run failed.")
        self.task_name = task_name
        self.partial_result = partial_result


class ParallelConfigurationError(OrchestrationError):
    """Invalid parallel orchestration configuration."""


class ParallelTaskError(OrchestrationError):
    """One or more parallel workers failed."""

    task_name: str
    failures: dict[str, Exception]
    partial_result: ParallelPartialResult

    def __init__(
        self, task_name: str, failures: dict[str, Exception], partial_result: ParallelPartialResult
    ) -> None:
        super().__init__("Parallel task failed.")
        self.task_name = task_name
        self.failures = failures
        self.partial_result = partial_result


class ParallelMergerError(OrchestrationError):
    """The merger failed after the workers completed."""

    partial_result: ParallelPartialResult

    def __init__(self, partial_result: ParallelPartialResult) -> None:
        super().__init__("Parallel merger failed.")
        self.partial_result = partial_result


class OptimizationConfigurationError(OrchestrationError):
    """Invalid evaluator–optimizer configuration."""


class OptimizationExecutionError(OrchestrationError):
    """The writer or critic agent failed during a round."""

    phase: Literal["writer", "critic"]
    round_number: int
    partial_result: OptimizationPartialResult

    def __init__(
        self,
        phase: Literal["writer", "critic"],
        round_number: int,
        partial_result: OptimizationPartialResult,
    ) -> None:
        super().__init__(f"Optimization {phase} failed in round {round_number}.")
        self.phase = phase
        self.round_number = round_number
        self.partial_result = partial_result


class OptimizationProtocolError(OrchestrationError):
    """The critic returned no valid verdict."""

    round_number: int
    partial_result: OptimizationPartialResult

    def __init__(self, round_number: int, partial_result: OptimizationPartialResult) -> None:
        super().__init__(f"Critic response is invalid in round {round_number}.")
        self.round_number = round_number
        self.partial_result = partial_result


class OptimizationLimitError(OrchestrationError):
    """The critic did not accept within the configured rounds."""

    partial_result: OptimizationPartialResult

    def __init__(self, round_number: int, partial_result: OptimizationPartialResult) -> None:
        super().__init__(f"Optimization was not accepted after {round_number} rounds.")
        self.partial_result = partial_result
