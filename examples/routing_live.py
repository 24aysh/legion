"""Live one-of-two routing demo. Requires an OpenAI key; run manually."""

from __future__ import annotations

import os

from legion import LLM, Agent, Route, Router


def main() -> None:
    model = os.getenv("LEGION_MODEL", "gpt-6-luna")
    llm = LLM(model, max_tokens=512)
    router = Router(
        router=Agent(
            llm=llm,
            role="Support dispatcher",
            goal="Choose the correct route and return only the requested route JSON",
        ),
        routes={
            "billing": Route(
                agent=Agent(
                    llm=llm,
                    role="Billing support specialist",
                    goal="Explain billing issues and propose practical next steps",
                ),
                description="Charges, invoices, payments, and refunds",
            ),
            "technical": Route(
                agent=Agent(
                    llm=llm,
                    role="Technical support specialist",
                    goal="Help diagnose product errors and technical problems",
                ),
                description="App errors, login problems, and product faults",
            ),
        },
    )

    request = "I was charged twice for my subscription this month. What should I do?"
    print("Original request:\n", request, sep="")
    result = router.run(request)
    print("\nRouter input:\n", result.router_calls[-1].messages[1].content, sep="")
    print("\nChosen route:", result.route_name)
    print("Request sent to the chosen agent:\n", result.agent_result.messages[1].content, sep="")
    print("\nChosen agent's answer:\n", result.output, sep="")
    print("\nGeneration tokens (router + chosen agent):", result.usage.total_tokens)


if __name__ == "__main__":
    main()
