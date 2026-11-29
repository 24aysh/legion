"""Static public API fixture for v7.0."""

from collections.abc import Mapping

from legion import Agent, AgentResult, DelegationRecord, Route, Router, RoutingResult


def inspect_agent(agent: Agent, result: AgentResult) -> None:
    enabled: bool = agent.delegation
    workers: int = agent.max_workers
    records: list[DelegationRecord] = result.delegations
    count: int = result.total_usage.total_tokens
    print(enabled, workers, records, count)


def inspect_router(router: Router, result: RoutingResult) -> None:
    routes: Mapping[str, Route] = router.routes
    selected: str = result.route_name
    output: str = result.output
    print(routes, selected, output)
