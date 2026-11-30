"""In-memory, bounded DAG execution over validated TypedDict state."""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
import operator
import re
import time
import types
import typing
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import reduce
from typing import (
    Any,
    Final,
    Generic,
    Literal,
    TypeVar,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from pydantic import ConfigDict, TypeAdapter
from typing_extensions import NotRequired, Required
from typing_extensions import TypedDict as ExtensionsTypedDict

from .exceptions import (
    StateGraphConfigurationError,
    StateGraphConflictError,
    StateGraphExecutionError,
    StateGraphInputError,
)

StateT = TypeVar("StateT", bound=Mapping[str, Any])
Node = Callable[[StateT], Mapping[str, Any]]
AsyncNode = Callable[[StateT], Awaitable[Mapping[str, Any]]]
Route = Callable[[StateT], str]
START: Final[str] = "__start__"
END: Final[str] = "__end__"

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_LOGGER = logging.getLogger("legion")


def _name(value: object) -> bool:
    return isinstance(value, str) and _NAME.fullmatch(value) is not None


def _sync_callable(fn: object) -> bool:
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
        getattr(fn, "__call__", None)
    )


def _one_argument(fn: object) -> bool:
    if not callable(fn):
        return False
    try:
        signature = inspect.signature(fn)
        signature.bind(object())
    except (TypeError, ValueError):
        return False
    return len(signature.parameters) == 1 and all(
        parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for parameter in signature.parameters.values()
    )


def _copy(value: Any) -> Any:
    return cast(Any, copy.deepcopy(value))


def _normalized_type(annotation: Any) -> Any:
    """Use extensions TypedDict for Pydantic on Python 3.10 and 3.11."""
    if get_origin(annotation) in (Required, NotRequired):
        return _normalized_type(get_args(annotation)[0])
    if annotation in (Any, object):
        raise TypeError("Unvalidated state annotations are unsupported.")
    if is_typeddict(annotation):
        hints = get_type_hints(annotation, include_extras=True)
        required = set(getattr(annotation, "__required_keys__"))
        fields: dict[str, Any] = {}
        for key, field_type in hints.items():
            if get_origin(field_type) is NotRequired:
                required.discard(key)
            elif get_origin(field_type) is Required:
                required.add(key)
            fields[key] = _normalized_type(field_type)
        wrapped = {
            key: Required[field_type] if key in required else NotRequired[field_type]
            for key, field_type in fields.items()
        }
        typed_dict_factory = cast(Callable[..., Any], ExtensionsTypedDict)
        converted = typed_dict_factory(annotation.__name__, wrapped, total=False)
        converted.__pydantic_config__ = ConfigDict(extra="forbid")
        return converted
    origin = get_origin(annotation)
    if origin in (list, dict, tuple, set, frozenset):
        args = tuple(_normalized_type(arg) for arg in get_args(annotation))
        return origin[args[0] if len(args) == 1 else args]
    if origin in (types.UnionType, typing.Union):
        return reduce(operator.or_, (_normalized_type(arg) for arg in get_args(annotation)))
    return annotation


def _adapter(annotation: Any) -> TypeAdapter[Any]:
    """Resolve a field annotation; Pydantic rejects unsupported types here."""
    return TypeAdapter(_normalized_type(annotation))


@dataclass(frozen=True)
class _Edge:
    source: str
    target: str
    label: str | None = None


class StateGraph(Generic[StateT]):
    """Mutable graph builder; compile to snapshot and validate the DAG."""

    def __init__(self, state_schema: type[StateT], *, max_concurrency: int = 4) -> None:
        if not is_typeddict(state_schema):
            raise StateGraphConfigurationError("State schema must be a TypedDict.")
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise StateGraphConfigurationError("Invalid concurrency limit.")
        try:
            hints = get_type_hints(state_schema, include_extras=True)
            adapters = {key: _adapter(annotation) for key, annotation in hints.items()}
        except Exception as exc:
            raise StateGraphConfigurationError("Unsupported state annotation.") from exc
        self._schema = state_schema
        self._adapters = adapters
        required = set(getattr(state_schema, "__required_keys__"))
        for key, annotation in hints.items():
            if get_origin(annotation) is NotRequired:
                required.discard(key)
            elif get_origin(annotation) is Required:
                required.add(key)
        self._required = frozenset(required)
        self._cap = max_concurrency
        self._nodes: dict[str, Node[StateT] | AsyncNode[StateT]] = {}
        self._edges: list[_Edge] = []
        self._routes: dict[str, tuple[Route[StateT], dict[str, str]]] = {}

    def add_node(self, name: str, fn: Node[StateT] | AsyncNode[StateT]) -> StateGraph[StateT]:
        if not _name(name) or name in (START, END) or name in self._nodes or not _one_argument(fn):
            raise StateGraphConfigurationError("Invalid node definition.")
        self._nodes[name] = fn
        return self

    def add_edge(self, source: str, target: str) -> StateGraph[StateT]:
        self._edges.append(_Edge(source, target))
        return self

    def add_conditional_edges(
        self, source: str, route: Route[StateT], path_map: Mapping[str, str]
    ) -> StateGraph[StateT]:
        if (
            source in self._routes
            or not _one_argument(route)
            or _sync_callable(route)
            or not isinstance(path_map, Mapping)
            or not path_map
        ):
            raise StateGraphConfigurationError("Invalid conditional edges.")
        copied = dict(path_map)
        self._routes[source] = (route, copied)
        self._edges.extend(_Edge(source, target, label) for label, target in copied.items())
        return self

    def compile(self) -> CompiledStateGraph[StateT]:
        names = tuple(self._nodes)
        by_name = set(names)
        incoming: dict[str, list[_Edge]] = {name: [] for name in names}
        incoming[END] = []
        outgoing: dict[str, list[_Edge]] = {name: [] for name in names}
        outgoing[START] = []
        seen: set[tuple[str, str, str | None]] = set()
        for edge in self._edges:
            if (
                edge.source not in by_name | {START}
                or edge.target not in by_name | {END}
                or (edge.source == START and edge.target == END)
                or edge.source == edge.target
                or (edge.source, edge.target, edge.label) in seen
                or (edge.label is not None and not _name(edge.label))
            ):
                raise StateGraphConfigurationError("Invalid or duplicate graph edge.")
            seen.add((edge.source, edge.target, edge.label))
            outgoing[edge.source].append(edge)
            incoming[edge.target].append(edge)
        if len(outgoing[START]) != 1 or outgoing[START][0].label is not None or not incoming[END]:
            raise StateGraphConfigurationError("Graph requires one START edge and a path to END.")
        for source, (route, path_map) in self._routes.items():
            if source not in by_name or not _one_argument(route) or _sync_callable(route):
                raise StateGraphConfigurationError("Invalid route function or source.")
            if any(not _name(label) for label in path_map):
                raise StateGraphConfigurationError("Invalid route label.")
            if any(edge.label is None for edge in outgoing[source]):
                raise StateGraphConfigurationError("Fixed and conditional exits cannot mix.")
        for name in names:
            if not outgoing[name] or not incoming[name]:
                raise StateGraphConfigurationError("Every node must be on a START-to-END path.")
            if name not in self._routes and any(edge.label is not None for edge in outgoing[name]):
                raise StateGraphConfigurationError("Conditional edges require a route.")
        reachable = {START}
        queue = deque([START])
        while queue:
            for edge in outgoing.get(queue.popleft(), ()):
                if edge.target not in reachable:
                    reachable.add(edge.target)
                    queue.append(edge.target)
        if reachable != by_name | {START, END}:
            raise StateGraphConfigurationError("Graph contains unreachable nodes.")
        degree = {name: len(incoming[name]) for name in names}
        degree[outgoing[START][0].target] -= 1
        queue = deque(name for name in names if degree[name] == 0)
        ordered: list[str] = []
        while queue:
            name = queue.popleft()
            ordered.append(name)
            for edge in outgoing[name]:
                if edge.target == END:
                    continue
                degree[edge.target] -= 1
                if degree[edge.target] == 0:
                    queue.append(edge.target)
        if len(ordered) != len(names):
            raise StateGraphConfigurationError("Graph must be acyclic.")
        reaches_end = {END}
        for name in reversed(ordered):
            if any(edge.target in reaches_end for edge in outgoing[name]):
                reaches_end.add(name)
        if not by_name <= reaches_end:
            raise StateGraphConfigurationError("Every node must reach END.")
        return CompiledStateGraph(
            self._schema,
            dict(self._adapters),
            self._required,
            self._cap,
            dict(self._nodes),
            tuple(self._edges),
            {name: (fn, dict(paths)) for name, (fn, paths) in self._routes.items()},
        )


class _Run(Generic[StateT]):
    def __init__(self, graph: CompiledStateGraph[StateT], value: Mapping[str, Any]) -> None:
        self.graph = graph
        self.state: dict[str, Any] = _copy(dict(value))
        self.completed: set[str] = set()
        self.pending = {name: len(graph._incoming[name]) for name in (*graph._nodes, END)}
        self.active = {name: 0 for name in (*graph._nodes, END)}
        self.ready: set[str] = set()
        self.end_active = False
        self.resolve(graph._outgoing[START][0], True)

    def snapshot(self) -> dict[str, Any]:
        return cast(dict[str, Any], _copy(self.state))

    def completed_names(self) -> tuple[str, ...]:
        return tuple(name for name in self.graph._nodes if name in self.completed)

    def error(
        self,
        phase: Literal["node", "update", "route", "output", "no_path"],
        node: str | None = None,
    ) -> StateGraphExecutionError:
        return StateGraphExecutionError(phase, node, self.snapshot(), self.completed_names())

    def resolve(self, edge: _Edge, active: bool) -> None:
        queue = deque([(edge, active)])
        while queue:
            item, enabled = queue.popleft()
            target = item.target
            self.pending[target] -= 1
            if enabled:
                self.active[target] += 1
            if self.pending[target]:
                continue
            if target == END:
                self.end_active = self.active[END] > 0
            elif self.active[target]:
                self.ready.add(target)
            else:
                _LOGGER.debug("State graph node skipped name=%s", target)
                queue.extend((out, False) for out in self.graph._outgoing[target])

    def commit(self, updates: Mapping[str, Mapping[str, Any]]) -> None:
        owners: dict[str, list[str]] = {}
        for node in self.graph._nodes:
            for key in updates.get(node, {}):
                owners.setdefault(key, []).append(node)
        for key, writers in owners.items():
            if len(writers) > 1:
                raise StateGraphConflictError(
                    key, tuple(writers), self.snapshot(), self.completed_names()
                )
        value = self.snapshot()
        for node in self.graph._nodes:
            value.update(updates.get(node, {}))
        self.state = value

    def advance(self, names: tuple[str, ...]) -> None:
        for name in names:
            edges = self.graph._outgoing[name]
            if name in self.graph._routes:
                route, paths = self.graph._routes[name]
                try:
                    label = route(cast(StateT, self.snapshot()))
                except Exception as exc:
                    raise self.error("route", name) from exc
                if not isinstance(label, str) or label not in paths:
                    raise self.error("route", name)
                for edge in edges:
                    self.resolve(edge, edge.label == label)
            else:
                for edge in edges:
                    self.resolve(edge, True)

    def finish(self) -> StateT:
        if not self.end_active:
            raise self.error("no_path")
        if not self.graph._required <= self.state.keys():
            raise self.error("output")
        return cast(StateT, self.snapshot())


class CompiledStateGraph(Generic[StateT]):
    """Immutable graph definition; mutable execution state belongs to each invocation."""

    def __init__(
        self,
        schema: type[StateT],
        adapters: dict[str, TypeAdapter[Any]],
        required: frozenset[str],
        cap: int,
        nodes: dict[str, Node[StateT] | AsyncNode[StateT]],
        edges: tuple[_Edge, ...],
        routes: dict[str, tuple[Route[StateT], dict[str, str]]],
    ) -> None:
        self._schema = schema
        self._adapters = adapters
        self._required = required
        self._cap = cap
        self._nodes = nodes
        self._edges = edges
        self._routes = routes
        self._incoming: dict[str, list[_Edge]] = {name: [] for name in (*nodes, END)}
        self._outgoing: dict[str, list[_Edge]] = {name: [] for name in (*nodes, START)}
        for edge in edges:
            self._incoming[edge.target].append(edge)
            self._outgoing[edge.source].append(edge)

    def __repr__(self) -> str:
        return "CompiledStateGraph()"

    def _validate(self, value: Mapping[str, Any], *, initial: bool) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            if initial:
                raise StateGraphInputError("Invalid graph input.")
            raise ValueError("Invalid update mapping.")
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or key not in self._adapters:
                if initial:
                    raise StateGraphInputError("Invalid graph input.")
                raise ValueError("Invalid update key.")
            try:
                result[key] = _copy(self._adapters[key].validate_python(item, strict=True))
            except Exception as exc:
                if initial:
                    raise StateGraphInputError("Invalid graph input.") from exc
                raise ValueError("Invalid update value.") from exc
        return result

    def _begin(self, input: Mapping[str, Any]) -> _Run[StateT]:
        validated = self._validate(input, initial=True)
        try:
            return _Run(self, validated)
        except Exception as exc:
            raise StateGraphInputError("Graph input could not be copied.") from exc

    def _updates(self, run: _Run[StateT], node: str, value: Any) -> dict[str, Any]:
        try:
            return self._validate(value, initial=False)
        except Exception as exc:
            raise run.error("update", node) from exc

    def invoke(self, input: Mapping[str, Any]) -> StateT:
        if any(_sync_callable(fn) for fn in self._nodes.values()):
            raise StateGraphConfigurationError("Graph has async nodes; use ainvoke().")
        run = self._begin(input)
        step = 0
        with ThreadPoolExecutor(max_workers=self._cap) as executor:
            while run.ready:
                step += 1
                names = tuple(name for name in self._nodes if name in run.ready)
                run.ready.clear()
                pending = deque(names)
                running: dict[Future[Any], str] = {}
                started: dict[str, float] = {}
                updates: dict[str, dict[str, Any]] = {}
                failure: BaseException | None = None
                while pending or running:
                    while pending and len(running) < self._cap and failure is None:
                        name = pending.popleft()
                        try:
                            snapshot = run.snapshot()
                        except Exception as exc:
                            failure = run.error("node", name)
                            failure.__cause__ = exc
                            break
                        _LOGGER.debug(
                            "State graph node admitted name=%s step=%d active=%d",
                            name,
                            step,
                            len(running) + 1,
                        )
                        fn = cast(Node[StateT], self._nodes[name])
                        started[name] = time.monotonic()
                        running[executor.submit(fn, cast(StateT, snapshot))] = name
                    if not running:
                        break
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in sorted(done, key=lambda item: names.index(running[item])):
                        name = running.pop(future)
                        try:
                            raw = future.result()
                            run.completed.add(name)
                            updates[name] = self._updates(run, name, raw)
                            _LOGGER.debug(
                                "State graph node completed name=%s step=%d duration=%.6f keys=%s",
                                name,
                                step,
                                time.monotonic() - started[name],
                                tuple(updates[name]),
                            )
                        except BaseException as exc:
                            if failure is None:
                                failure = (
                                    exc
                                    if not isinstance(exc, Exception)
                                    or isinstance(exc, StateGraphExecutionError)
                                    else run.error("node", name)
                                )
                                if failure is not exc:
                                    failure.__cause__ = exc
                            _LOGGER.debug(
                                "State graph node failed name=%s step=%d duration=%.6f",
                                name,
                                step,
                                time.monotonic() - started[name],
                            )
                if failure is not None:
                    if isinstance(failure, StateGraphExecutionError):
                        failure.completed_nodes = run.completed_names()
                    raise failure
                run.commit(updates)
                run.advance(names)
        return run.finish()

    async def _call_node(
        self, fn: Node[StateT] | AsyncNode[StateT], snapshot: StateT
    ) -> Mapping[str, Any]:
        if _sync_callable(fn):
            return await cast(AsyncNode[StateT], fn)(snapshot)
        return await asyncio.to_thread(cast(Node[StateT], fn), snapshot)

    async def ainvoke(self, input: Mapping[str, Any]) -> StateT:
        run = self._begin(input)
        step = 0
        owned: dict[asyncio.Task[Any], str] = {}
        try:
            while run.ready:
                step += 1
                names = tuple(name for name in self._nodes if name in run.ready)
                run.ready.clear()
                pending = deque(names)
                updates: dict[str, dict[str, Any]] = {}
                started: dict[str, float] = {}
                failure: BaseException | None = None
                while pending or owned:
                    while pending and len(owned) < self._cap and failure is None:
                        name = pending.popleft()
                        try:
                            snapshot = run.snapshot()
                        except Exception as exc:
                            failure = run.error("node", name)
                            failure.__cause__ = exc
                            break
                        fn = self._nodes[name]
                        started[name] = time.monotonic()
                        owned[asyncio.create_task(self._call_node(fn, cast(StateT, snapshot)))] = (
                            name
                        )
                        _LOGGER.debug(
                            "State graph node admitted name=%s step=%d active=%d",
                            name,
                            step,
                            len(owned),
                        )
                    if not owned:
                        break
                    done, _ = await asyncio.wait(owned, return_when=asyncio.FIRST_COMPLETED)
                    for task in sorted(done, key=lambda item: names.index(owned[item])):
                        name = owned.pop(task)
                        try:
                            raw = task.result()
                            run.completed.add(name)
                            updates[name] = self._updates(run, name, raw)
                            _LOGGER.debug(
                                "State graph node completed name=%s step=%d duration=%.6f keys=%s",
                                name,
                                step,
                                time.monotonic() - started[name],
                                tuple(updates[name]),
                            )
                        except BaseException as exc:
                            if failure is None:
                                failure = (
                                    exc
                                    if not isinstance(exc, Exception)
                                    or isinstance(exc, StateGraphExecutionError)
                                    else run.error("node", name)
                                )
                                if failure is not exc:
                                    failure.__cause__ = exc
                            _LOGGER.debug(
                                "State graph node failed name=%s step=%d duration=%.6f",
                                name,
                                step,
                                time.monotonic() - started[name],
                            )
                    if failure is not None:
                        for task in owned:
                            task.cancel()
                        await asyncio.gather(*owned, return_exceptions=True)
                        owned.clear()
                        break
                if failure is not None:
                    if isinstance(failure, StateGraphExecutionError):
                        failure.completed_nodes = run.completed_names()
                    raise failure
                run.commit(updates)
                run.advance(names)
            return run.finish()
        finally:
            if owned:
                for task in owned:
                    task.cancel()
                await asyncio.gather(*owned, return_exceptions=True)

    def graph(self) -> str:
        ids = {name: f"n{index}" for index, name in enumerate(self._nodes)}
        ids[START] = "legion_start"
        ids[END] = "legion_end"
        lines = ["flowchart TD", '    legion_start(["START"])']
        lines.extend(f'    n{index}["{name}"]' for index, name in enumerate(self._nodes))
        lines.append('    legion_end(["END"])')
        for edge in self._edges:
            arrow = "-->" if edge.label is None else f"-.->|{edge.label}|"
            lines.append(f"    {ids[edge.source]} {arrow} {ids[edge.target]}")
        diagram = "\n".join(lines)
        print(diagram)
        return diagram
