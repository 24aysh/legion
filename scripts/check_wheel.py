"""A24/B18/C28: run using the installed wheel from outside this checkout."""

from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import legion


def main() -> None:
    assert version("legion-sdk") == "9.0.0"
    for name in (
        "Agent",
        "AgentResult",
        "AgentError",
        "AgentConfigurationError",
        "tool",
        "Tool",
        "ToolCall",
        "ToolExecution",
        "Step",
        "ToolDefinitionError",
        "ToolCallError",
        "ToolExecutionError",
        "MaxIterationsError",
        "MaxToolCallsError",
        "LLM",
        "Message",
        "Usage",
        "LLMResponse",
        "Role",
        "FinishReason",
        "LegionError",
        "ConfigurationError",
        "InvalidMessageError",
        "LLMError",
        "AuthenticationError",
        "RateLimitError",
        "LLMTimeoutError",
        "LLMConnectionError",
        "BadRequestError",
        "ContextLengthExceededError",
        "Conversation",
        "ContextPolicy",
        "CompactionEvent",
        "CompactionResult",
        "ContextBudgetExceededError",
        "Task",
        "Legion",
        "TaskResult",
        "LegionResult",
        "OrchestrationError",
        "OrchestrationConfigurationError",
        "OrchestrationInputError",
        "TaskExecutionError",
        "HierarchicalTask",
        "HierarchicalLegion",
        "DelegationAttempt",
        "HierarchicalTaskResult",
        "HierarchicalResult",
        "HierarchyError",
        "HierarchyConfigurationError",
        "HierarchyLimitError",
        "HierarchyTaskError",
        "ParallelLegion",
        "ParallelResult",
        "ParallelPartialResult",
        "ParallelConfigurationError",
        "ParallelTaskError",
        "ParallelMergerError",
        "EvaluatorOptimizer",
        "OptimizationRound",
        "OptimizationResult",
        "OptimizationPartialResult",
        "OptimizationConfigurationError",
        "OptimizationExecutionError",
        "OptimizationProtocolError",
        "OptimizationLimitError",
        "StateGraph",
        "CompiledStateGraph",
        "START",
        "END",
        "StateGraphError",
        "StateGraphConfigurationError",
        "StateGraphInputError",
        "StateGraphExecutionError",
        "StateGraphConflictError",
        "Memory",
        "MemoryRecord",
        "MemoryHit",
        "MemoryWrite",
        "MemoryPolicy",
        "MemoryUpdateResult",
        "EmbeddingUsage",
        "OpenAIEmbedder",
        "ConversationStore",
        "InvalidMemoryError",
        "MemoryStoreError",
        "EmbeddingMismatchError",
        "MemoryUpdateError",
        "MemoryTranscriptTooLongError",
        "RECALL_HEADER",
        "Route",
        "Router",
        "RoutingResult",
        "RoutingConfigurationError",
        "RoutingError",
        "RoutedAgentError",
        "DelegationRecord",
        "DelegationError",
        "DelegationLimitError",
        "RetryPolicy",
        "RetryConfigurationError",
        "SQLiteCheckpointer",
        "Checkpoint",
        "CheckpointError",
        "CheckpointBusyError",
        "CheckpointVersionError",
    ):
        assert getattr(legion, name) is not None
    assert files("legion").joinpath("py.typed").is_file()
    raw = SimpleNamespace(
        id="wheel",
        model="wheel",
        status="completed",
        usage=None,
        output=[
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[SimpleNamespace(type="output_text", text="hello")],
            )
        ],
    )
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: raw))
    result = legion.LLM("wheel", client=client).complete(
        [legion.Message(role="user", content="hi")]
    )
    assert result.content == "hello" and result.raw is raw
    assert "raw" not in result.model_dump()
    agent = legion.Agent(llm=legion.LLM("wheel", client=client), role="Analyst", goal="Help")
    agent_result = agent.run("hi")
    assert isinstance(agent_result, legion.AgentResult)
    assert agent_result.output == "hello"
    assert agent_result.messages[0].role == "system"
    assert agent_result.messages[1] == legion.Message(role="user", content="hi")
    route_agent = legion.Agent(llm=legion.LLM("wheel", client=client), role="Route", goal="Help")
    route_client = SimpleNamespace(
        responses=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                id="router",
                model="wheel",
                status="completed",
                usage=None,
                output=[
                    SimpleNamespace(
                        type="message",
                        role="assistant",
                        content=[SimpleNamespace(type="output_text", text='{"route":"first"}')],
                    )
                ],
            )
        )
    )
    routed = legion.Router(
        router=legion.Agent(
            llm=legion.LLM("wheel", client=route_client), role="Router", goal="Choose"
        ),
        routes={
            "first": legion.Route(agent=route_agent, description="First route"),
            "second": legion.Route(agent=agent, description="Second route"),
        },
    ).run("hi")
    assert routed.route_name == "first" and routed.output == "hello"
    delegated_responses = iter(
        (
            SimpleNamespace(
                id="delegate",
                model="wheel",
                status="completed",
                usage=None,
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="worker-1",
                        name="delegate",
                        arguments='{"role":"Worker","goal":"Help","instruction":"Check"}',
                    )
                ],
            ),
            raw,
            raw,
        )
    )
    delegate_client = SimpleNamespace(
        responses=SimpleNamespace(create=lambda **kwargs: next(delegated_responses))
    )
    delegator = legion.Agent(
        llm=legion.LLM("wheel", client=delegate_client),
        role="Parent",
        goal="Help",
        delegation=True,
    )
    assert delegator.max_workers == 2
    delegated = delegator.run("hi")
    assert delegated.output == "hello" and len(delegated.delegations) == 1
    continued = agent.run("again", conversation=legion.Conversation())
    assert continued.conversation is not None
    assert continued.conversation.items[0]["content"] == "again"

    @legion.tool
    def add(a: int, b: int) -> int:
        """Add integers."""
        return a + b

    tool_call = SimpleNamespace(
        type="function_call",
        call_id="wheel-tool",
        name="add",
        arguments='{"a":2,"b":3}',
    )
    first = SimpleNamespace(
        id="tool-1",
        model="wheel",
        status="completed",
        usage=None,
        output=[tool_call],
    )
    replies = iter((first, raw))
    scripted = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: next(replies)))
    tool_result = legion.Agent(
        llm=legion.LLM("wheel", client=scripted), role="Calculator", goal="Add", tools=[add]
    ).run("2+3")
    assert tool_result.output == "hello" and tool_result.iterations == 2
    assert tool_result.steps[0].tool_executions[0].output == "5"
    workflow = legion.Legion(
        tasks=[legion.Task(description="Answer", expected_output="Text", agent=agent)]
    )
    assert workflow.run("hi").output == "hello"
    from typing import TypedDict

    class GraphState(TypedDict):
        value: int

    builder = legion.StateGraph(GraphState)
    builder.add_node("answer", lambda state: {"value": state["value"] + 1})
    builder.add_edge(legion.START, "answer").add_edge("answer", legion.END)
    graph = builder.compile()
    assert graph.invoke({"value": 1}) == {"value": 2}
    assert graph.graph().endswith("n0 --> legion_end")
    parallel = legion.ParallelLegion(
        tasks=[
            legion.Task(description="First", expected_output="Text", agent=agent),
            legion.Task(
                description="Second",
                expected_output="Text",
                agent=legion.Agent(
                    llm=legion.LLM("wheel", client=client), role="Second", goal="Help"
                ),
            ),
        ],
        merger=agent,
    )
    assert parallel.run("hi").output == "hello"
    verdict = SimpleNamespace(
        id="verdict",
        model="wheel",
        status="completed",
        usage=None,
        output=[
            SimpleNamespace(
                type="message",
                role="assistant",
                content=[
                    SimpleNamespace(type="output_text", text='{"accepted":true,"feedback":""}')
                ],
            )
        ],
    )
    critic_client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: verdict))
    critic = legion.Agent(
        llm=legion.LLM("wheel", client=critic_client), role="Critic", goal="Review"
    )
    optimizer = legion.EvaluatorOptimizer(
        task=legion.Task(description="Answer", expected_output="Text", agent=agent),
        critic=critic,
    )
    assert optimizer.run("hi").output == "hello"
    with TemporaryDirectory() as directory:
        embedding = SimpleNamespace(
            embeddings=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    data=[
                        SimpleNamespace(index=i, embedding=[1.0, 0.0])
                        for i, _ in enumerate(kwargs["input"])
                    ],
                    usage=SimpleNamespace(prompt_tokens=1),
                )
            )
        )
        memory = legion.Memory(
            Path(directory) / "memory.db",
            namespace="wheel",
            embedder=legion.OpenAIEmbedder(client=embedding),
        )
        memory.add("Ada likes teal")
        assert memory.search("teal")[0].record.text == "Ada likes teal"
        memory_agent = legion.Agent(
            llm=legion.LLM("wheel", client=client),
            role="Assistant",
            goal="Answer",
            memory=legion.MemoryPolicy(memory, auto_update=False),
        )
        assert len(memory_agent.run("What does Ada like?").recalled) == 1
    assert legion.HierarchicalTask(description="Answer", expected_output="Text").name is None

    def manager_response(text: str) -> SimpleNamespace:
        return SimpleNamespace(
            id="manager",
            model="wheel",
            status="completed",
            usage=None,
            output=[
                SimpleNamespace(
                    type="message",
                    role="assistant",
                    content=[SimpleNamespace(type="output_text", text=text)],
                )
            ],
        )

    decisions = iter(
        (
            manager_response(
                '{"action":"assign","task":"task_1","worker":"worker","instruction":"Answer"}'
            ),
            manager_response('{"action":"accept"}'),
        )
    )
    manager_client = SimpleNamespace(
        responses=SimpleNamespace(create=lambda **kwargs: next(decisions))
    )
    manager = legion.Agent(
        llm=legion.LLM("wheel", client=manager_client), role="Manager", goal="Coordinate"
    )
    hierarchy = legion.HierarchicalLegion(
        tasks=[legion.HierarchicalTask(description="Answer", expected_output="Text")],
        manager=manager,
        workers={"worker": agent},
    )
    assert hierarchy.run("hi").output == "hello"
    print("Installed wheel: exports, agents, orchestration, memory, routing and state graph passed")


if __name__ == "__main__":
    main()
