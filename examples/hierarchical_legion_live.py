"""Run with: uv run --env-file .env python examples/hierarchical_legion_live.py"""

import logging
import os

from legion import LLM, Agent, HierarchicalLegion, HierarchicalTask


class HierarchyFlowOnly(logging.Filter):
    """Show the hierarchy's structured events, without model prompts or outputs."""

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name == "legion" and record.msg == "Hierarchy operation finished"


def enable_flow_logging() -> None:
    logger = logging.getLogger("legion")
    logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler()
    handler.addFilter(HierarchyFlowOnly())
    handler.setFormatter(
        logging.Formatter(
            "[flow] %(phase)s task=%(task_name)s worker=%(worker_name)s "
            "attempt=%(attempt)d status=%(status)s duration=%(duration).2fs "
            "completed=%(completed_tasks)d usage=%(usage)s"
        )
    )
    logger.addHandler(handler)


def main() -> None:
    enable_flow_logging()
    model = os.getenv("LEGION_MODEL", "gpt-6-luna")

    manager = Agent(
        llm=LLM(model, max_tokens=1200, timeout=90),
        role="Research and writing manager",
        goal=(
            "Assign the research and explanation tasks to suitable workers and review both results"
        ),
        persona="Delegate research before writing; require accurate, concise work.",
    )
    researcher = Agent(
        llm=LLM(model, max_tokens=1200, timeout=90),
        role="Technical researcher",
        goal="Identify accurate foundational facts about technical topics",
        persona="Use existing knowledge; do not claim to browse or invent citations.",
    )
    explainer = Agent(
        llm=LLM(model, max_tokens=1200, timeout=90),
        role="Technical explainer",
        goal="Turn research findings into a clear explanation for beginners",
        persona="Define jargon and include one concrete example and one limitation.",
    )

    team = HierarchicalLegion(
        tasks=[
            HierarchicalTask(
                name="research",
                description=(
                    "Research vector databases from existing knowledge. Cover embeddings, "
                    "similarity search, indexing, typical uses, and limitations."
                ),
                expected_output=(
                    "A concise list of factual findings and caveats, without invented citations."
                ),
            ),
            HierarchicalTask(
                name="explain",
                description=(
                    "After the research task is accepted, explain vector databases to a beginner "
                    "using the accepted findings."
                ),
                expected_output="A short, clear report with an example, uses, and a limitation.",
            ),
        ],
        manager=manager,
        workers={"researcher": researcher, "explainer": explainer},
        max_manager_decisions=16,
        max_revisions_per_task=2,
    )

    result = team.run("Explain vector databases and when to use them.")
    print("\nDelegation and review record:")
    for number, attempt in enumerate(result.attempts, 1):
        print(
            f"{number}. Manager -> {attempt.worker_name} for {attempt.task_name}: "
            f"{attempt.instruction}"
        )
        print(f"   Worker -> manager: {attempt.output}")
        print(f"   Manager review: {attempt.review}")
        if attempt.feedback is not None:
            print(f"   Revision feedback: {attempt.feedback}")

    print(f"\nFinal report:\n{result.output}")
    print(
        "\nUsage: "
        f"manager={result.manager_usage.total_tokens}, "
        f"workers={result.worker_usage.total_tokens}, "
        f"total={result.usage.total_tokens} tokens"
    )


if __name__ == "__main__":
    main()
