"""Static, bounded workflow graphs over Legion's existing runnables."""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, TypeAlias

from .agent import Agent, AgentResult
from .exceptions import (
    OrchestrationInputError,
    WorkflowConditionError,
    WorkflowConfigurationError,
    WorkflowExecutionError,
    WorkflowNoPathError,
)
from .hierarchy import HierarchicalLegion, HierarchicalResult
from .llm import Usage
from .optimizer import EvaluatorOptimizer, OptimizationResult
from .orchestration import Legion, LegionResult
from .parallel import ParallelLegion, ParallelResult
from .routing import Router, RoutingResult

Runner: TypeAlias = (
    Agent | Legion | ParallelLegion | HierarchicalLegion | EvaluatorOptimizer | Router
)
RunResult: TypeAlias = (
    AgentResult
    | LegionResult
    | ParallelResult
    | HierarchicalResult
    | OptimizationResult
    | RoutingResult
)

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_RUNNERS = (Agent, Legion, ParallelLegion, HierarchicalLegion, EvaluatorOptimizer, Router)
_LOGGER = logging.getLogger("legion")


def _valid_name(value: object) -> bool:
    return isinstance(value, str) and _NAME.fullmatch(value) is not None


def _zero_usage() -> Usage:
    return Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)


def _add_usage(left: Usage, right: Usage) -> Usage:
    return Usage(
        prompt_tokens=left.prompt_tokens + right.prompt_tokens,
        completion_tokens=left.completion_tokens + right.completion_tokens,
        total_tokens=left.total_tokens + right.total_tokens,
    )


def _usage(result: RunResult) -> Usage:
    if isinstance(result, AgentResult):
        return result.total_usage
    return result.usage


@dataclass(frozen=True, init=False, repr=False)
class WorkflowNode:
    name: str
    runner: Runner

    def __init__(self, *, name: str, runner: Runner) -> None:
        if not _valid_name(name) or not isinstance(runner, _RUNNERS):
            raise WorkflowConfigurationError("Invalid workflow node configuration.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "runner", runner)

    def __repr__(self) -> str:
        return "WorkflowNode()"


@dataclass(frozen=True, init=False, repr=False)
class WorkflowEdge:
    source: str
    target: str
    condition: Callable[[WorkflowNodeResult], bool] | None
    label: str | None

    def __init__(
        self,
        *,
        source: str,
        target: str,
        condition: Callable[[WorkflowNodeResult], bool] | None = None,
        label: str | None = None,
    ) -> None:
        if not _valid_name(source) or not _valid_name(target):
            raise WorkflowConfigurationError("Invalid workflow edge endpoint.")
        if condition is None:
            if label is not None:
                raise WorkflowConfigurationError("An unconditional edge cannot have a label.")
        elif (
            not callable(condition)
            or inspect.iscoroutinefunction(condition)
            or inspect.iscoroutinefunction(getattr(condition, "__call__", None))
            or not _valid_name(label)
        ):
            raise WorkflowConfigurationError("A conditional edge needs a sync predicate and label.")
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "condition", condition)
        object.__setattr__(self, "label", label)

    def __repr__(self) -> str:
        return "WorkflowEdge()"


@dataclass(frozen=True, repr=False)
class WorkflowNodeResult:
    name: str
    status: Literal["completed", "skipped"]
    input: str | None
    output: str | None
    result: RunResult | None
    usage: Usage

    def __repr__(self) -> str:
        return f"WorkflowNodeResult(name={self.name!r}, status={self.status!r})"


@dataclass(repr=False)
class WorkflowPartialResult:
    node_results: Mapping[str, WorkflowNodeResult]
    execution_order: tuple[str, ...]
    usage: Usage

    def __repr__(self) -> str:
        return "WorkflowPartialResult()"


@dataclass(repr=False)
class WorkflowResult:
    output: str
    node_results: Mapping[str, WorkflowNodeResult]
    execution_order: tuple[str, ...]
    usage: Usage

    def __getitem__(self, node_name: str) -> WorkflowNodeResult:
        return self.node_results[node_name]

    def __str__(self) -> str:
        return self.output

    def __repr__(self) -> str:
        return "WorkflowResult()"


class _State:
    """Mutable state owned by exactly one run; all methods run on the coordinator."""

    def __init__(self, workflow: Workflow, original: str) -> None:
        self.workflow = workflow
        self.original = original
        self.results: dict[str, WorkflowNodeResult] = {}
        self.started: list[str] = []
        self.remaining = {node.name: len(workflow._incoming[node.name]) for node in workflow.nodes}
        self.active_inputs: dict[str, set[str]] = {node.name: set() for node in workflow.nodes}
        self.ready = {node.name for node in workflow.nodes if self.remaining[node.name] == 0}

    def snapshot(self) -> WorkflowPartialResult:
        ordered = {
            node.name: self.results[node.name]
            for node in self.workflow.nodes
            if node.name in self.results
        }
        usage = _zero_usage()
        for item in ordered.values():
            usage = _add_usage(usage, item.usage)
        return WorkflowPartialResult(MappingProxyType(ordered), tuple(self.started), usage)

    def next_ready(self) -> WorkflowNode | None:
        for node in self.workflow.nodes:
            if node.name in self.ready:
                self.ready.remove(node.name)
                self.started.append(node.name)
                _LOGGER.debug("Workflow node admitted name=%s", node.name)
                return node
        return None

    def input_for(self, node: WorkflowNode) -> str:
        if not self.workflow._incoming[node.name]:
            return self.original
        entries = [
            "## " + edge.source + "\n" + (self.results[edge.source].output or "")
            for edge in self.workflow._incoming[node.name]
            if edge.source in self.active_inputs[node.name]
        ]
        return (
            "Original request:\n"
            + self.original
            + "\n\nUpstream outputs:\n\n"
            + "\n\n".join(entries)
        )

    def complete(
        self, node: WorkflowNode, node_input: str, result: RunResult, duration: float
    ) -> None:
        item = WorkflowNodeResult(
            node.name, "completed", node_input, result.output, result, _usage(result)
        )
        self.results[node.name] = item
        _LOGGER.debug(
            "Workflow node completed name=%s duration=%.6f usage=%d",
            node.name,
            duration,
            item.usage.total_tokens,
        )
        decisions: list[tuple[WorkflowEdge, bool]] = []
        for edge in self.workflow._outgoing[node.name]:
            if edge.condition is None:
                decisions.append((edge, True))
                continue
            try:
                value = edge.condition(item)
            except Exception as exc:
                raise WorkflowConditionError(node.name, edge.target, self.snapshot()) from exc
            if type(value) is not bool:
                raise WorkflowConditionError(node.name, edge.target, self.snapshot())
            decisions.append((edge, value))
        self._resolve(decisions)

    def record_completed(self, node: WorkflowNode, node_input: str, result: RunResult) -> None:
        """Record a sibling after failure without admitting descendants or calling predicates."""
        self.results[node.name] = WorkflowNodeResult(
            node.name, "completed", node_input, result.output, result, _usage(result)
        )

    def _resolve(self, decisions: list[tuple[WorkflowEdge, bool]]) -> None:
        pending = deque(decisions)
        while pending:
            edge, active = pending.popleft()
            self.remaining[edge.target] -= 1
            if active:
                self.active_inputs[edge.target].add(edge.source)
            _LOGGER.debug(
                "Workflow edge source=%s target=%s active=%s", edge.source, edge.target, active
            )
            if self.remaining[edge.target] != 0:
                continue
            if self.active_inputs[edge.target]:
                self.ready.add(edge.target)
                continue
            target = edge.target
            self.results[target] = WorkflowNodeResult(
                target, "skipped", None, None, None, _zero_usage()
            )
            _LOGGER.debug("Workflow node skipped name=%s", target)
            pending.extend((out, False) for out in self.workflow._outgoing[target])

    def finish(self) -> WorkflowResult:
        partial = self.snapshot()
        output = self.results.get(self.workflow.output)
        if output is None or output.status == "skipped":
            raise WorkflowNoPathError(partial)
        assert output.output is not None
        return WorkflowResult(
            output.output, partial.node_results, partial.execution_order, partial.usage
        )


class Workflow:
    """Validated static DAG with per-run bounded scheduling state."""

    __slots__ = ("_nodes", "_edges", "_output", "_max_concurrency", "_incoming", "_outgoing")

    def __init__(
        self,
        *,
        nodes: Sequence[WorkflowNode],
        edges: Sequence[WorkflowEdge],
        output: str,
        max_concurrency: int = 4,
    ) -> None:
        if isinstance(nodes, (str, bytes, Mapping)) or not isinstance(nodes, Sequence):
            raise WorkflowConfigurationError("nodes must be a nonempty sequence.")
        if isinstance(edges, (str, bytes, Mapping)) or not isinstance(edges, Sequence):
            raise WorkflowConfigurationError("edges must be a sequence.")
        selected_nodes = tuple(nodes)
        selected_edges = tuple(edges)
        if (
            not selected_nodes
            or any(not isinstance(node, WorkflowNode) for node in selected_nodes)
            or len({node.name for node in selected_nodes}) != len(selected_nodes)
            or len({id(node) for node in selected_nodes}) != len(selected_nodes)
            or not _valid_name(output)
            or type(max_concurrency) is not int
            or max_concurrency < 1
        ):
            raise WorkflowConfigurationError("Invalid workflow configuration.")
        by_name = {node.name: node for node in selected_nodes}
        if output not in by_name or any(
            not isinstance(edge, WorkflowEdge) for edge in selected_edges
        ):
            raise WorkflowConfigurationError("Invalid workflow output or edge.")
        if len({(edge.source, edge.target) for edge in selected_edges}) != len(selected_edges):
            raise WorkflowConfigurationError("Duplicate workflow edge.")
        incoming: dict[str, list[WorkflowEdge]] = {node.name: [] for node in selected_nodes}
        outgoing: dict[str, list[WorkflowEdge]] = {node.name: [] for node in selected_nodes}
        labels: set[tuple[str, str]] = set()
        for edge in selected_edges:
            if (
                edge.source not in by_name
                or edge.target not in by_name
                or edge.source == edge.target
            ):
                raise WorkflowConfigurationError("Invalid workflow edge endpoint.")
            if edge.label is not None:
                key = (edge.source, edge.label)
                if key in labels:
                    raise WorkflowConfigurationError("Duplicate conditional edge label.")
                labels.add(key)
            incoming[edge.target].append(edge)
            outgoing[edge.source].append(edge)
        if outgoing[output]:
            raise WorkflowConfigurationError("Output node must be a sink.")
        indegree = {name: len(items) for name, items in incoming.items()}
        queue = deque(name for name in by_name if indegree[name] == 0)
        ordered: list[str] = []
        while queue:
            name = queue.popleft()
            ordered.append(name)
            for edge in outgoing[name]:
                indegree[edge.target] -= 1
                if indegree[edge.target] == 0:
                    queue.append(edge.target)
        if len(ordered) != len(selected_nodes):
            raise WorkflowConfigurationError("Workflow graph must be acyclic.")
        reaches_output = {output}
        for name in reversed(ordered):
            if any(edge.target in reaches_output for edge in outgoing[name]):
                reaches_output.add(name)
        if len(reaches_output) != len(selected_nodes):
            raise WorkflowConfigurationError("Every node must lead to the output.")
        # A shared runner may be used again only after its previous node has finished.
        reachable: dict[str, set[str]] = {name: set() for name in by_name}
        for name in reversed(ordered):
            for edge in outgoing[name]:
                reachable[name].add(edge.target)
                reachable[name].update(reachable[edge.target])
        for i, left in enumerate(selected_nodes):
            for right in selected_nodes[i + 1 :]:
                if id(left.runner) == id(right.runner) and (
                    right.name not in reachable[left.name]
                    and left.name not in reachable[right.name]
                ):
                    raise WorkflowConfigurationError("A shared runner requires an ordered path.")
        self._nodes = selected_nodes
        self._edges = selected_edges
        self._output = output
        self._max_concurrency = max_concurrency
        self._incoming = {name: tuple(items) for name, items in incoming.items()}
        self._outgoing = {name: tuple(items) for name, items in outgoing.items()}

    @property
    def nodes(self) -> tuple[WorkflowNode, ...]:
        return self._nodes

    @property
    def edges(self) -> tuple[WorkflowEdge, ...]:
        return self._edges

    @property
    def output(self) -> str:
        return self._output

    @property
    def max_concurrency(self) -> int:
        return self._max_concurrency

    def __repr__(self) -> str:
        return "Workflow()"

    def graph(self) -> str:
        indexes = {node.name: i for i, node in enumerate(self.nodes)}
        lines = ["flowchart TD", '    legion_start(["START"])']
        lines.extend(
            f'    n{i}["{node.name} ({type(node.runner).__name__})"]'
            for i, node in enumerate(self.nodes)
        )
        lines.append('    legion_end(["END"])')
        lines.extend(
            f"    legion_start --> n{indexes[node.name]}"
            for node in self.nodes
            if not self._incoming[node.name]
        )
        for edge in self.edges:
            source, target = indexes[edge.source], indexes[edge.target]
            if edge.condition is None:
                lines.append(f"    n{source} --> n{target}")
            else:
                lines.append(f"    n{source} -.->|{edge.label}| n{target}")
        lines.append(f"    n{indexes[self.output]} --> legion_end")
        diagram = "\n".join(lines)
        print(diagram)
        return diagram

    def run(self, input: str) -> WorkflowResult:
        if not isinstance(input, str) or not input.strip():
            raise OrchestrationInputError("input must be a nonblank string.")
        state = _State(self, input)
        running: dict[Future[RunResult], tuple[WorkflowNode, str, float]] = {}
        with ThreadPoolExecutor(max_workers=self.max_concurrency) as executor:
            while state.ready or running:
                while len(running) < self.max_concurrency and state.ready:
                    node = state.next_ready()
                    assert node is not None
                    node_input = state.input_for(node)
                    running[executor.submit(node.runner.run, node_input)] = (
                        node,
                        node_input,
                        time.monotonic(),
                    )
                    _LOGGER.debug("Workflow active_count=%d", len(running))
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                failures: dict[str, Exception] = {}
                abort: BaseException | None = None
                for future in sorted(done, key=lambda f: self._index(running[f][0].name)):
                    node, node_input, started = running.pop(future)
                    try:
                        result = future.result()
                        state.complete(node, node_input, result, time.monotonic() - started)
                    except WorkflowConditionError as exc:
                        abort = exc
                    except Exception as exc:
                        failures[node.name] = exc
                        _LOGGER.debug("Workflow node failed name=%s", node.name)
                    except BaseException as exc:
                        abort = exc
                    if abort is not None or failures:
                        break
                if abort is not None or failures:
                    # In-flight threads cannot be cancelled. Drain all owned futures.
                    for future, (node, node_input, _) in list(running.items()):
                        try:
                            result = future.result()
                            state.record_completed(node, node_input, result)
                        except Exception as exc:
                            failures[node.name] = exc
                        except BaseException as exc:
                            abort = exc
                    if abort is not None:
                        if isinstance(abort, WorkflowConditionError):
                            abort.partial_result = state.snapshot()
                        raise abort
                    first = next(node.name for node in self.nodes if node.name in failures)
                    ordered_failures = {
                        node.name: failures[node.name]
                        for node in self.nodes
                        if node.name in failures
                    }
                    raise WorkflowExecutionError(
                        first, ordered_failures, state.snapshot()
                    ) from failures[first]
        return state.finish()

    async def arun(self, input: str) -> WorkflowResult:
        if not isinstance(input, str) or not input.strip():
            raise OrchestrationInputError("input must be a nonblank string.")
        state = _State(self, input)
        running: dict[asyncio.Task[RunResult], tuple[WorkflowNode, str, float]] = {}
        try:
            while state.ready or running:
                while len(running) < self.max_concurrency and state.ready:
                    node = state.next_ready()
                    assert node is not None
                    node_input = state.input_for(node)
                    running[asyncio.create_task(node.runner.arun(node_input))] = (
                        node,
                        node_input,
                        time.monotonic(),
                    )
                    _LOGGER.debug("Workflow active_count=%d", len(running))
                done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                failures: dict[str, Exception] = {}
                abort: BaseException | None = None
                for task in sorted(done, key=lambda t: self._index(running[t][0].name)):
                    node, node_input, started = running.pop(task)
                    try:
                        result = task.result()
                        state.complete(node, node_input, result, time.monotonic() - started)
                    except WorkflowConditionError as exc:
                        abort = exc
                    except Exception as exc:
                        failures[node.name] = exc
                        _LOGGER.debug("Workflow node failed name=%s", node.name)
                    except BaseException as exc:
                        abort = exc
                    if abort is not None or failures:
                        break
                if abort is not None or failures:
                    remaining = list(running.items())
                    for task, _ in remaining:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*(task for task, _ in remaining), return_exceptions=True)
                    for task, (node, node_input, _) in remaining:
                        if task.cancelled():
                            continue
                        try:
                            result = task.result()
                            state.record_completed(node, node_input, result)
                        except Exception as exc:
                            failures[node.name] = exc
                        except BaseException as exc:
                            abort = exc
                    if abort is not None:
                        if isinstance(abort, WorkflowConditionError):
                            abort.partial_result = state.snapshot()
                        raise abort
                    first = next(node.name for node in self.nodes if node.name in failures)
                    ordered_failures = {
                        node.name: failures[node.name]
                        for node in self.nodes
                        if node.name in failures
                    }
                    raise WorkflowExecutionError(
                        first, ordered_failures, state.snapshot()
                    ) from failures[first]
        except BaseException:
            for task in running:
                if not task.done():
                    task.cancel()
            if running:
                await asyncio.gather(*running, return_exceptions=True)
            raise
        return state.finish()

    def _index(self, name: str) -> int:
        return next(i for i, node in enumerate(self.nodes) if node.name == name)
