"""Live bounded worker delegation demo. Requires an OpenAI key; run manually."""

from __future__ import annotations

import os

from legion import LLM, Agent


def main() -> None:
    model = os.getenv("LEGION_MODEL", "gpt-6-luna")
    parent = Agent(
        llm=LLM(model, max_tokens=768),
        role="Research lead",
        goal=(
            "Delegate two focused subtasks to separate workers, use both results, "
            "and write a concise final explanation"
        ),
        delegation=True,
        max_workers=2,
    )

    request = (
        "Explain vector databases to a software engineer. Delegate one worker to research "
        "how vector search works and a second worker to research when to use it. "
        "Then combine their findings into a short explanation."
    )
    print("Parent request:\n", request, sep="")
    result = parent.run(request)

    print("\nDelegated workers:")
    if not result.delegations:
        print("The parent answered without calling the delegate tool.")
    for index, record in enumerate(result.delegations, 1):
        print(f"\nWorker {index}: {record.worker_role}")
        print("Goal:", record.worker_goal)
        print("Instruction sent to worker:\n", record.instruction, sep="")
        print("Worker output:\n", record.output, sep="")

    print("\nParent's final answer:\n", result.output, sep="")
    print("Parent generation tokens:", result.usage.total_tokens)
    print("Worker generation tokens:", result.worker_usage.total_tokens)
    print("Combined generation tokens:", result.total_usage.total_tokens)


if __name__ == "__main__":
    main()
