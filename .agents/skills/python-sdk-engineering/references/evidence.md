# Source and history evidence

## Scope and reproducibility

Inspected local full-history clones on 2026-11-29. These are snapshot findings, not claims about the latest release. Upstream suites were read, not executed. No upstream files were edited; the pre-existing untracked `crewAI/explanation.md` was left alone. Only the new skill examples receive local executable verification (see examples/CONTRACTS.md).

- **P — pydantic-ai:** `dd694dd88f82dfaba1f24daf6843d465556283c8` ([snapshot](https://github.com/pydantic/pydantic-ai/tree/dd694dd88f82dfaba1f24daf6843d465556283c8)).
- **C — crewAI:** `77237aecacb204684a80e334dcd8eefa90d7ee60` ([snapshot](https://github.com/crewAIInc/crewAI/tree/77237aecacb204684a80e334dcd8eefa90d7ee60)).

Each anchor below includes an immutable commit URL, repository-relative file, source line, and observed behavior. These HEAD commits identify inspected snapshots; they are **not** asserted to have introduced every symbol. H entries identify inspected changes. Explanations and examples in this skill are original synthesis, not copied framework implementations.

To audit locally, run `git -C <clone> show <sha>:<path>`; for a historical change run `git -C <clone> show <sha> -- <path>`. Use the pinned blob, not current line numbers after an update.

## P01

[pydantic-ai/AGENTS.md:3](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/AGENTS.md#L3) — `primary responsibility`.

Library philosophy and narrow fixes; read alongside agent_docs/index.md (idioms and reuse) and agent_docs/api-design.md (public surface).

## P02

[pydantic-ai/agent_docs/pydantic-ai-slim.md:5](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/agent_docs/pydantic-ai-slim.md#L5) — `## Ownership`.

Explicit ownership map; compatibility checks distinguish API removal from persisted-data compatibility.

## P03

[pydantic-ai/agent_docs/concurrency.md:13](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/agent_docs/concurrency.md#L13) — `### Ownership`.

Async ownership, cancellation, task/loop affinity, and event-driven tests. Recommendations have named source/test anchors; do not universalize runtime-version workarounds.

## P04

[pydantic-ai/pydantic_ai_slim/pydantic_ai/toolsets/combined.py:25](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/toolsets/combined.py#L25) — `class CombinedToolset`.

Composition delegates to original toolsets, rejects duplicate names, and enters resources through AsyncExitStack.

## P05

[pydantic-ai/pydantic_ai_slim/pydantic_ai/agent/abstract.py:522](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/agent/abstract.py#L522) — `async def run(`.

Typed public run overloads; inspect adjacent overloads and implementation. Public exports live in pydantic_ai/__init__.py, __all__.

## P06

[pydantic-ai/tests/typed_agent.py:40](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/tests/typed_agent.py#L40) — `typed_agent = Agent`.

assert_type checks and expected type errors exercise caller-facing inference; tests/typed_deps.py isolates dependency typing.

## P07

[pydantic-ai/pydantic_ai_slim/pydantic_ai/usage.py:633](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/usage.py#L633) — `def check_before_request`.

Pre-request limits, with check_before_tool_call later in this file. tests/test_usage_limits.py::test_retry_limit exercises the public Agent path.

## P08

[pydantic-ai/pydantic_ai_slim/pydantic_ai/_agent_graph.py:3175](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/_agent_graph.py#L3175) — `class ModelRequestNode`.

Request-node orchestration; CallToolsNode owns response/tool progression. These nodes serve an existing graph and streaming contract.

## P09

[pydantic-ai/pydantic_ai_slim/pydantic_ai/_run_context.py:255](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/_run_context.py#L255) — `class RunContext(`.

Generic deps plus run-local execution context. docs/dependencies.md explains explicit run arguments; docs/multi-agent-applications.md discusses usage propagation.

## P10

[pydantic-ai/pydantic_ai_slim/pydantic_ai/tool_manager.py:664](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/tool_manager.py#L664) — `async def _validate_tool_args(`.

Argument validation and explicit deferral classification; validate_tool_call and execute_tool_call keep validation/execution stages distinct.

## P11

[pydantic-ai/pydantic_ai_slim/pydantic_ai/toolsets/function.py:931](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/toolsets/function.py#L931) — `async def call_tool(`.

One per-tool timeout scope; the tool definition overrides the fallback. Thread abandonment does not terminate worker execution.

## P12

[pydantic-ai/pydantic_ai_slim/pydantic_ai/models/__init__.py:1632](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/models/__init__.py#L1632) — `async def request(`.

Normalized model request contract and optional request_stream capability. Wire mappings belong in models/openai/_chat_model.py and sibling adapters.

## P13

[pydantic-ai/pydantic_ai_slim/pydantic_ai/providers/__init__.py:239](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/providers/__init__.py#L239) — `async def __aexit__(`.

Only the owned HTTP client is closed at final exit; injected clients are not replaced by _refresh_http_client. Concurrent entry accounting is a separate invariant.

## P14

[pydantic-ai/pydantic_ai_slim/pydantic_ai/_agent_graph.py:1292](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/_agent_graph.py#L1292) — `class GraphAgentState:`.

Run-local history, usage, retry counters, run_id and conversation_id have distinct meanings.

## P15

[pydantic-ai/pydantic_ai_slim/pydantic_ai/_tool_execution.py:1075](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/_tool_execution.py#L1075) — `mode = self.tool_manager.get_parallel_execution_mode()`.

Tool scheduling separates barriers and parallel segments; failure cancels/drains siblings; finally preserves completed results in call order.

## P16

[pydantic-ai/pydantic_ai_slim/pydantic_ai/concurrency.py:98](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/concurrency.py#L98) — `class ConcurrencyLimiter(`.

Active and queued limits; waiting count restored in finally. tests/test_concurrency.py covers backpressure, races, cancellation immediately after slot grant, and cross-task release.

## P17

[pydantic-ai/tests/AGENTS.md:13](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/tests/AGENTS.md#L13) — `VCR + public-API tests`.

Recorded provider tests and public API behavior; warns that cassette matching can miss payload regressions. tests/conftest.py disables real model requests by default.

## P18

[pydantic-ai/pydantic_ai_slim/pydantic_ai/models/function.py:58](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/models/function.py#L58) — `class FunctionModel(`.

Callback-based model exercises the real engine without provider I/O; tests/test_usage_limits.py combines this with TestModel.

## P19

[pydantic-ai/tests/test_sync_stream_loop_affinity.py:130](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/tests/test_sync_stream_loop_affinity.py#L130) — `def test_sync_entry_points_keep_async_client_on_one_event_loop`.

Regression exercises reused client loop identity across public sync entry points, not just equivalent output.

## P20

[pydantic-ai/docs/version-policy.md:5](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/docs/version-policy.md#L5) — `# Version Policy`.

Repository-specific API/data evolution policy, exceptions, deprecation and migration commitments. Not a policy to impose unchanged on another SDK.

## P21

[pydantic-ai/pydantic_ai_slim/pyproject.toml:57](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pyproject.toml#L57) — `[tool.hatch.metadata.hooks.uv-dynamic-versioning]`.

Actual slim dependencies and optional provider extras; comments justify specific floors/caps. Root .github/workflows/ci.yml includes lowest-version installation/test jobs.

## P22

[pydantic-ai/pydantic_ai_slim/pydantic_ai/_utils.py:341](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/pydantic_ai_slim/pydantic_ai/_utils.py#L341) — `async def cancel_and_drain(`.

Task cancellation/drain helper; nearby gather cancels sibling work on failure. This is runtime-specific infrastructure, not an invitation to reimplement task groups.

## P23

[pydantic-ai/docs/multi-agent-applications.md:5](https://github.com/pydantic/pydantic-ai/blob/dd694dd88f82dfaba1f24daf6843d465556283c8/docs/multi-agent-applications.md#L5) — `# Multi-agent Applications`.

Delegation, programmatic handoff and graph control are different complexity levels; usage can propagate into child runs.

## C01

[crewAI/AGENTS.md:6](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/AGENTS.md#L6) — `## Key Guidelines`.

DRY, YAGNI, minimal diffs, behavioral tests; message-content instruction explicitly rejects Python repr as model content.

## C02

[crewAI/docs/edge/en/concepts/production-architecture.mdx:8](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/docs/edge/en/concepts/production-architecture.mdx#L8) — `# The Flow-First Mindset`.

Application orchestration, focused crews and explicit state. Product guidance is not proof of crash-safe external effects.

## C03

[crewAI/lib/crewai/src/crewai/utilities/message_utils.py:11](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/utilities/message_utils.py#L11) — `def message_content_text`.

A small reusable renderer selects usable text parts; avoids repr of multimodal collections.

## C04

[crewAI/lib/crewai/src/crewai/__init__.py:34](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/__init__.py#L34) — `def _suppress_pydantic_deprecation_warnings`.

An observed caution: import monkey-patches warnings.warn process-wide. Also inspect public exports and lazy Memory/CrewBase imports.

## C05

[crewAI/lib/crewai/src/crewai/agents/agent_executor.py:165](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/agents/agent_executor.py#L165) — `class AgentExecutorState`.

Validated execution state contains ReAct and planning state; check_max_iterations explicitly routes termination/native/text cases.

## C06

[crewAI/lib/crewai/src/crewai/tools/structured_tool.py:356](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/tools/structured_tool.py#L356) — `def _parse_args(`.

Schema validation shared by invoke/ainvoke. ainvoke dispatches sync functions with asyncio.to_thread; _run is explicitly legacy compatibility.

## C07

[crewAI/lib/crewai/src/crewai/crew.py:1150](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/crew.py#L1150) — `async def kickoff_async(`.

Thread-offloaded sync execution. The adjacent akickoff documents a separate native async implementation; names alone do not establish cancellation semantics.

## C08

[crewAI/lib/crewai/src/crewai/crews/utils.py:424](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/crews/utils.py#L424) — `async def run_for_each_async(`.

Clones all inputs and creates one task per input in the non-streaming branch, then gather. This function itself supplies no admission bound or failure-driven sibling cancellation.

## C09

[crewAI/lib/crewai/src/crewai/llms/base_llm.py:246](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/llms/base_llm.py#L246) — `def __init_subclass__`.

Concrete call/acall overrides automatically gain retry wrappers; this adds hidden policy to a subclass boundary.

## C10

[crewAI/lib/crewai/src/crewai/crew.py:2242](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/crew.py#L2242) — `def copy(self)`.

Fresh-copy exclusion list includes checkpoint pointers. Regression: lib/crewai/tests/test_crew_copy_resume_state.py.

## C11

[crewAI/lib/crewai/src/crewai/flow/runtime/__init__.py:906](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/flow/runtime/__init__.py#L906) — `def install_persistence`.

Updates backend plus instance-origin flag. _persist_method_completion selects backend by that invariant; tests/test_flow_persistence.py verifies actual target store.

## C12

[crewAI/lib/crewai/src/crewai/agents/agent_executor.py:1920](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/agents/agent_executor.py#L1920) — `def execute_tool_action`.

HookAborted and ToolExecutionFailedError propagate before generic recovery handling. tests/agents/test_react_tool_hook_contract.py pins abort versus ordinary error behavior.

## C13

[crewAI/lib/crewai/src/crewai/experimental/agent_executor.py:15](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/experimental/agent_executor.py#L15) — `warnings.warn(`.

Deprecated import path re-exports the same implementation with a warning; flow/flow.py is another documented compatibility facade.

## C14

[crewAI/lib/crewai/pyproject.toml:10](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/pyproject.toml#L10) — `dependencies = [`.

Broad default dependency surface and optional integrations; root pyproject.toml workspace overrides are not installed-wheel runtime requirements.

## C15

[crewAI/lib/crewai/src/crewai/llms/providers/bedrock/completion.py:355](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/llms/providers/bedrock/completion.py#L355) — `def _build_client_config`.

Shared sync/async provider configuration; tests/llms/bedrock/test_bedrock.py checks timeout, retry settings, serialization and async client wiring. See H05 caveat.

## C16

[crewAI/lib/crewai/src/crewai/flow/persistence/base.py:18](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/flow/persistence/base.py#L18) — `class FlowPersistence`.

save/load abstraction, subclass registry and optional feedback methods. save_state is documented as after method completion, not a transaction encompassing external side effects.

## C17

[crewAI/lib/crewai/src/crewai/llms/context_window.py:331](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/llms/context_window.py#L331) — `def _summarize_chunks`.

Semaphore(4) bounds active summaries while gather still admits a coroutine per chunk; fixed active limit is not bounded input/output memory.

## H01

[Fix event-loop affinity in `run_stream_sync` (#6454)](https://github.com/pydantic/pydantic-ai/commit/6a337927891f8eedc989f976800670a4163a4379) — `6a337927891f8eedc989f976800670a4163a4379`.

Change location: [pydantic_ai_slim/pydantic_ai/_sync_stream.py](https://github.com/pydantic/pydantic-ai/blob/6a337927891f8eedc989f976800670a4163a4379/pydantic_ai_slim/pydantic_ai/_sync_stream.py).

Revised the sync streaming bridge from a dedicated portal thread to persistent tasks on the caller loop. The module diff states task-identity and client loop-affinity requirements; tests/test_sync_stream_loop_affinity.py was added. Lesson: retaining a sync streaming API justifies real lifecycle complexity; do not introduce that API casually.

## H02

[[mcp-context] Stop MCP sampling on a kept-alive stdio connection from hanging on the agent's own concurrency limiter (#14914)](https://github.com/pydantic/pydantic-ai/commit/646c009f9b883cc9b40468c9ae8b24e273ad90c7) — `646c009f9b883cc9b40468c9ae8b24e273ad90c7`.

Change location: [pydantic_ai_slim/pydantic_ai/mcp.py](https://github.com/pydantic/pydantic-ai/blob/646c009f9b883cc9b40468c9ae8b24e273ad90c7/pydantic_ai_slim/pydantic_ai/mcp.py).

Restored run context for sampling on a kept-alive stdio session, without retaining it forever in the connection task. tests/test_mcp.py::TestMCPToolsetIntegration.test_kept_alive_stdio_sampling_refuses_the_agents_limiter checks refusal of a shared parent limiter, including a later run. Lesson: nested admission and context lifetime are coupled; fail a cycle rather than wait forever.

## H03

[fix(crew): drop checkpoint resume state when copying a crew (#8617)](https://github.com/crewAIInc/crewAI/commit/b7de28ea884e4eedf1a7ab0ef061f9bd023fa677) — `b7de28ea884e4eedf1a7ab0ef061f9bd023fa677`.

Change location: [lib/crewai/src/crewai/crew.py](https://github.com/crewAIInc/crewAI/blob/b7de28ea884e4eedf1a7ab0ef061f9bd023fa677/lib/crewai/src/crewai/crew.py).

Crew.copy and Task.copy drop resume pointers and prior task outputs. Read the source diff and regression tests/test_crew_copy_resume_state.py: a fresh copy must execute from the beginning and retain configuration. Lesson: configuration copy and run resume are different contracts.

## H04

[feat: add Flow.install_persistence for late-bound backends (#9798)](https://github.com/crewAIInc/crewAI/commit/77237aecacb204684a80e334dcd8eefa90d7ee60) — `77237aecacb204684a80e334dcd8eefa90d7ee60`.

Change location: [lib/crewai/src/crewai/flow/runtime/__init__.py](https://github.com/crewAIInc/crewAI/blob/77237aecacb204684a80e334dcd8eefa90d7ee60/lib/crewai/src/crewai/flow/runtime/__init__.py).

Added install_persistence to update backend and instance-origin flag together. tests/test_flow_persistence.py verifies that saves reach the installed store and not the decorated store. Lesson: encapsulate a real invariant; do not add a setter that merely renames assignment.

## H05

[fix(bedrock): honor timeout and max_retries in the native provider (#9781)](https://github.com/crewAIInc/crewAI/commit/8a775f0a9cd0849f68f6816282c98b2f2123df22) — `8a775f0a9cd0849f68f6816282c98b2f2123df22`.

Change location: [lib/crewai/src/crewai/llms/providers/bedrock/completion.py](https://github.com/crewAIInc/crewAI/blob/8a775f0a9cd0849f68f6816282c98b2f2123df22/lib/crewai/src/crewai/llms/providers/bedrock/completion.py).

Factored _build_client_config and wired timeout/max_retries into both client paths; tests cover configuration and serialization. Evidence supports shared wiring, not end-to-end request-attempt counts. The source comment about botocore max_attempts is not independently verified here: do not copy its +1 arithmetic as a universal retry rule; verify the exact client/version semantics in an adapter contract test.

## H06

[fix: re-raise HookAborted from the ReAct text tool path (#8363)](https://github.com/crewAIInc/crewAI/commit/fa6d7121abaa432899b68b58a1be16488f545e13) — `fa6d7121abaa432899b68b58a1be16488f545e13`.

Change location: [lib/crewai/src/crewai/agents/agent_executor.py](https://github.com/crewAIInc/crewAI/blob/fa6d7121abaa432899b68b58a1be16488f545e13/lib/crewai/src/crewai/agents/agent_executor.py).

Added explicit re-raise of HookAborted before generic tool-error recovery. tests/agents/test_react_tool_hook_contract.py distinguishes deliberate abort from plain RuntimeError. Lesson: do not turn control flow into model-visible recovery text.

## Evidence limits

- Comments, guides, code paths, and regression tests have different evidentiary strength. A comment is stated intent; a test is an encoded assertion, not proof it passed in this analysis. This skill distinguishes both from locally executed example tests.
- Known clone behavior is not a verdict on all framework modes. For example, C08 describes that batch function, not every CrewAI concurrency mechanism.
- Distributed-system recommendations (idempotency, crash windows, fencing) are deductions from the save-after-completion boundary, not claims that either library provides exactly-once effects.
- Dependency bounds and compatibility exceptions are historical snapshot facts. Reinspect target metadata and installed SDK contracts before applying them.
- No live provider, database, durable engine, or network failure behavior was verified for the generated examples. Do not infer deployment readiness.
