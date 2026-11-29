"""One-of-N model routing over existing agents."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .agent import Agent, AgentResult
from .exceptions import (
    OrchestrationInputError,
    RoutedAgentError,
    RoutingConfigurationError,
    RoutingError,
)
from .llm import Usage

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_INSTRUCTION = (
    "Choose exactly one route for the original request. Reply with only one JSON object with "
    'exactly one field: "route" (a route name from the list). Do not answer the request.'
)
_LOGGER = logging.getLogger("legion")


def _usage(results: list[AgentResult]) -> Usage:
    return Usage(
        prompt_tokens=sum(item.usage.prompt_tokens for item in results),
        completion_tokens=sum(item.usage.completion_tokens for item in results),
        total_tokens=sum(item.usage.total_tokens for item in results),
    )


@dataclass(frozen=True, init=False, repr=False)
class Route:
    agent: Agent
    description: str

    def __init__(self, *, agent: Agent, description: str) -> None:
        if (
            not isinstance(agent, Agent)
            or not isinstance(description, str)
            or not description.strip()
        ):
            raise RoutingConfigurationError("Route requires an agent and nonblank description.")
        object.__setattr__(self, "agent", agent)
        object.__setattr__(self, "description", description)

    def __repr__(self) -> str:
        return "Route()"


@dataclass(repr=False)
class RoutingResult:
    route_name: str
    output: str
    agent_result: AgentResult
    router_calls: list[AgentResult]
    router_usage: Usage
    usage: Usage

    def __str__(self) -> str:
        return self.output

    def __repr__(self) -> str:
        return "RoutingResult()"


class Router:
    __slots__ = ("_router", "_routes", "_max_decisions")

    def __init__(
        self, *, router: Agent, routes: Mapping[str, Route], max_decisions: int = 2
    ) -> None:
        if not isinstance(router, Agent) or router.tools or router.delegation:
            raise RoutingConfigurationError("Router agent must have no tools or delegation.")
        if not isinstance(routes, Mapping) or len(routes) < 2:
            raise RoutingConfigurationError("At least two routes are required.")
        selected = dict(routes)
        if any(not isinstance(name, str) or _NAME.fullmatch(name) is None for name in selected):
            raise RoutingConfigurationError("Route names must be valid identifiers.")
        if any(not isinstance(value, Route) for value in selected.values()):
            raise RoutingConfigurationError("All routes must be Route objects.")
        if len({id(value.agent) for value in selected.values()}) != len(selected):
            raise RoutingConfigurationError("Route agents must have unique identities.")
        if type(max_decisions) is not int or max_decisions < 1:
            raise RoutingConfigurationError("max_decisions must be a positive integer.")
        self._router = router
        self._routes = MappingProxyType(selected)
        self._max_decisions = max_decisions

    @property
    def router(self) -> Agent:
        return self._router

    @property
    def routes(self) -> Mapping[str, Route]:
        return self._routes

    @property
    def max_decisions(self) -> int:
        return self._max_decisions

    def __repr__(self) -> str:
        return "Router()"

    def _input(self, value: str) -> str:
        return "\n\n".join(
            (
                _INSTRUCTION,
                "Original request:\n" + value,
                "Available routes:\n"
                + "\n".join(
                    f"- {name}: {route.description}" for name, route in self._routes.items()
                ),
            )
        )

    def _validate(self, value: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise OrchestrationInputError("input must be a nonblank string.")

    def _choice(self, output: str) -> tuple[str | None, str]:
        try:
            parsed = json.loads(output, object_pairs_hook=lambda pairs: ("object", pairs))
        except (ValueError, TypeError):
            return None, "invalid_json"
        if not isinstance(parsed, tuple) or parsed[0] != "object":
            return None, "invalid_shape"
        pairs = parsed[1]
        if len(pairs) != 1:
            return None, "invalid_shape"
        if len(pairs[0]) != 2 or pairs[0][0] != "route" or not isinstance(pairs[0][1], str):
            return None, "invalid_shape"
        route = pairs[0][1]
        return (route, "") if route in self._routes else (None, "unknown_route")

    def _finish(
        self, name: str, calls: list[AgentResult], result: AgentResult, start: float
    ) -> RoutingResult:
        router_usage = _usage(calls)
        worker_usage = result.total_usage
        _LOGGER.debug(
            "Routing completed",
            extra={
                "route_name": name,
                "decisions": len(calls),
                "duration": time.monotonic() - start,
                "usage": router_usage.model_dump(),
            },
        )
        return RoutingResult(
            name,
            result.output,
            result,
            list(calls),
            router_usage,
            Usage(
                prompt_tokens=router_usage.prompt_tokens + worker_usage.prompt_tokens,
                completion_tokens=router_usage.completion_tokens + worker_usage.completion_tokens,
                total_tokens=router_usage.total_tokens + worker_usage.total_tokens,
            ),
        )

    def run(self, input: str) -> RoutingResult:
        self._validate(input)
        prompt = self._input(input)
        calls: list[AgentResult] = []
        started = time.monotonic()
        for _ in range(self._max_decisions):
            try:
                decision = self._router.run(prompt)
            except Exception as exc:
                raise RoutingError(list(calls)) from exc
            calls.append(decision)
            name, reason = self._choice(decision.output)
            if name is not None:
                try:
                    result = self._routes[name].agent.run(input)
                except Exception as exc:
                    raise RoutedAgentError(name, list(calls)) from exc
                return self._finish(name, calls, result, started)
            prompt = (
                self._input(input)
                + f"\n\nInvalid previous decision: {reason}. Return only valid route JSON."
            )
        raise RoutingError(list(calls))

    async def arun(self, input: str) -> RoutingResult:
        self._validate(input)
        prompt = self._input(input)
        calls: list[AgentResult] = []
        started = time.monotonic()
        for _ in range(self._max_decisions):
            try:
                decision = await self._router.arun(prompt)
            except Exception as exc:
                raise RoutingError(list(calls)) from exc
            calls.append(decision)
            name, reason = self._choice(decision.output)
            if name is not None:
                try:
                    result = await self._routes[name].agent.arun(input)
                except Exception as exc:
                    raise RoutedAgentError(name, list(calls)) from exc
                return self._finish(name, calls, result, started)
            prompt = (
                self._input(input)
                + f"\n\nInvalid previous decision: {reason}. Return only valid route JSON."
            )
        raise RoutingError(list(calls))
