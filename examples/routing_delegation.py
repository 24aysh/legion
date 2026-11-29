"""Offline v7.0 example: route a request, then spawn a bounded worker."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from legion import LLM, Agent, Route, Router


def reply(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="demo",
        model="demo-model",
        status="completed",
        usage=SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
        output=[
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text=text)],
            )
        ],
    )


def delegate() -> SimpleNamespace:
    return SimpleNamespace(
        id="demo-delegate",
        model="demo-model",
        status="completed",
        usage=SimpleNamespace(input_tokens=2, output_tokens=3, total_tokens=5),
        output=[
            SimpleNamespace(
                type="function_call",
                call_id="worker-1",
                name="delegate",
                arguments=(
                    '{"role":"Billing researcher","goal":"Find the cause of a duplicate charge",'
                    '"instruction":"Explain a possible duplicate subscription charge."}'
                ),
            )
        ],
    )


class FakeResponses:
    def __init__(self, *items: SimpleNamespace) -> None:
        self.items = list(items)

    def create(self, **kwargs: Any) -> SimpleNamespace:
        return self.items.pop(0)


def main() -> None:
    router_client = SimpleNamespace(responses=FakeResponses(reply('{"route":"billing"}')))
    billing_client = SimpleNamespace(
        responses=FakeResponses(
            delegate(),
            reply("A duplicate renewal may have occurred."),
            reply("Check the two transaction IDs and request a duplicate-charge review."),
        )
    )
    technical_client = SimpleNamespace(responses=FakeResponses(reply("Restart the app.")))
    router = Router(
        router=Agent(
            llm=LLM("demo-model", client=router_client), role="Dispatcher", goal="Choose a route"
        ),
        routes={
            "billing": Route(
                agent=Agent(
                    llm=LLM("demo-model", client=billing_client),
                    role="Billing assistant",
                    goal="Answer billing questions",
                    delegation=True,
                ),
                description="Charges, invoices, and refunds",
            ),
            "technical": Route(
                agent=Agent(
                    llm=LLM("demo-model", client=technical_client),
                    role="Technical assistant",
                    goal="Solve product faults",
                ),
                description="Errors and product faults",
            ),
        },
    )
    result = router.run("Why was my subscription charged twice?")
    print("Chosen route:", result.route_name)
    for record in result.agent_result.delegations:
        print("Worker:", record.worker_role, "→", record.output)
    print("Router tokens:", result.router_usage.total_tokens)
    print("Parent tokens:", result.agent_result.usage.total_tokens)
    print("Worker tokens:", result.agent_result.worker_usage.total_tokens)
    print("Final answer:", result.output)


if __name__ == "__main__":
    main()
