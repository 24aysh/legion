"""Live two-agent graph that pauses and resumes across separate processes.

Run from the project root:
    uv run --env-file .env python examples/checkpoint_live.py start
    uv run --env-file .env python examples/checkpoint_live.py resume

Use a fresh --execution-id for each start, and pass the same --db and
--execution-id to resume.
"""

import argparse
from pathlib import Path
from typing import TypedDict

from typing_extensions import NotRequired

from legion import END, LLM, START, Agent, SQLiteCheckpointer, StateGraph, StateGraphExecutionError


class ReportState(TypedDict):
    topic: str
    research: NotRequired[str]
    report: NotRequired[str]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "resume"))
    parser.add_argument("--topic", default="vector databases")
    parser.add_argument("--db", type=Path, default=Path(".legion-checkpoint-live.db"))
    parser.add_argument("--execution-id", default="report-demo")
    args = parser.parse_args()

    llm = LLM("gpt-6-luna")
    researcher = Agent(llm=llm, role="Researcher", goal="Find concise, accurate facts")
    writer = Agent(llm=llm, role="Writer", goal="Explain technical topics clearly")
    store = SQLiteCheckpointer(args.db)

    def research(state: ReportState) -> dict[str, str]:
        print("research: calling the researcher agent")
        result = researcher.run(f"Research {state['topic']} in three concise points.")
        return {"research": result.output}

    def write(state: ReportState) -> dict[str, str]:
        if args.action == "start":
            print("write: simulating an interruption before the writer agent runs")
            raise InterruptedError("Pause after the research checkpoint")
        print("write: calling the writer agent using checkpointed research")
        result = writer.run(
            f"Explain {state['topic']} to a software engineer using these points:\n\n"
            f"{state['research']}"
        )
        return {"report": result.output}

    builder = StateGraph(ReportState)
    builder.add_node("research", research).add_node("write", write)
    builder.add_edge(START, "research").add_edge("research", "write").add_edge("write", END)
    graph = builder.compile(checkpointer=store, version="report-demo-v1")

    if args.action == "start":
        try:
            graph.invoke({"topic": args.topic}, execution_id=args.execution_id)
        except StateGraphExecutionError as error:
            if not isinstance(error.__cause__, InterruptedError):
                raise
            checkpoint = store.get(args.execution_id)
            assert checkpoint is not None
            print("Checkpoint sequence:", checkpoint.sequence)
            print("Checkpoint status:", checkpoint.status)
            print("Completed nodes:", checkpoint.completed_nodes)
            print("Ready nodes:", checkpoint.ready_nodes)
            print("Saved state:", checkpoint.state)
            print("Now run the resume command shown in the module docstring.")
    else:
        checkpoint = store.get(args.execution_id)
        assert checkpoint is not None
        print("Resuming from sequence:", checkpoint.sequence)
        print("Completed nodes:", checkpoint.completed_nodes)
        print("Ready nodes:", checkpoint.ready_nodes)
        print("Saved state:", checkpoint.state)
        result = graph.resume(args.execution_id)
        print("Final report:\n", result["report"], sep="")


if __name__ == "__main__":
    main()
