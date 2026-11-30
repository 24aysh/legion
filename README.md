# Legion

Legion v8.0 is a typed Python SDK for the OpenAI **Responses API**, bounded tool-using agents, caller-owned conversation context, persistent memory, routing, delegation, and sequential, hierarchical, parallel, evaluator–optimizer, or graph-based workflows. Python 3.10+; direct runtime dependencies are OpenAI and Pydantic v2. Import `legion`; the local distribution is `legion-sdk`. It has not been published to PyPI.

## Install and run

From this checkout, with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv sync --locked
cp .env.example .env
# Edit .env and set your own key.
uv run --env-file .env python examples/completion.py
```

The example makes one billable request and prints the normalized response. The agent example, `examples/agent.py`, also makes one billable request when run explicitly. `.env` is ignored by Git. Legion does not load dotenv files itself; `uv run --env-file` loads them. No credentials are required for imports or offline tests.

```python
from legion import LLM, Message

llm = LLM("gpt-6-luna", max_tokens=128, timeout=30)
result = llm.complete([Message(role="user", content="Say hi.")])
print(result.content)
print(result.usage.total_tokens)
```

Set `OPENAI_API_KEY` in the environment, or pass `api_key=` explicitly. Explicit credentials take precedence; empty credentials are rejected.

For native async I/O, call from an async application:

```python
from legion import LLM, Message

async def say_hi() -> str:
    llm = LLM("gpt-6-luna", max_tokens=128, timeout=30)
    result = await llm.acomplete([Message(role="user", content="Say hi.")])
    return result.content
```

## Single agents

An agent takes an existing `LLM`, a nonblank role and goal, and an optional nonblank persona. These values are read-only. It builds a deterministic system prompt and sends that plus one user input to the LLM. Without tools, each `run` or `arun` makes exactly one generation request. Runs do not share conversation history unless you pass a `Conversation`.

```python
from legion import Agent, LLM

agent = Agent(
    llm=LLM("gpt-6-luna", max_tokens=128),
    role="Research analyst",
    goal="Explain technical subjects clearly",
    persona="Be concise and direct",
)
result = agent.run("Explain vector databases in two sentences.")
print(result.output)
```

The system message is `You are {role}.\n\nYour goal: {goal}` plus `\n\nPersona: {persona}` when a persona is supplied. The values are inserted literally. Agent input must be nonblank text and is sent unchanged as the sole user message. `AgentResult` contains `output`, the original normalized `response`, the two sent `messages`, and reported `usage`; `str(result)` is its output. Explicitly inspecting or serializing a result can reveal prompt and response content, so handle it as sensitive data.

For native async I/O:

```python
async def explain(agent: Agent) -> str:
    result = await agent.arun("Explain vector databases in two sentences.")
    return result.output
```

Only a response with `finish_reason="stop"` is a completed agent result. `length`, `content_filter` and `other` raise `AgentError` with the normalized response in `error.response`. Empty text with `stop` is returned as empty text. Invalid agent configuration raises `AgentConfigurationError`, invalid run input raises `InvalidMessageError`, and LLM errors propagate unchanged.

## Tools and bounded runs

Decorate typed, documented functions with `@tool` and pass them explicitly to an agent. A tool's parameter schema is sent through the OpenAI Responses API. Legion validates model arguments before executing an entire batch, runs tools in the model's order, and sends each result back under its call ID. Tool failures stop the run and never trigger a retry.

```python
from legion import Agent, LLM, tool

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

agent = Agent(llm=LLM("gpt-6-luna", max_tokens=128), role="Calculator", goal="Answer sums", tools=[add])
result = agent.run("What is 17 plus 25?")
print(result.output, result.iterations, result.usage.total_tokens)
```

This live example lets the model choose whether to call the tool. To see a guaranteed tool call without a key or network, run `uv run python examples/tool_agent.py`. `run` accepts synchronous tools; `arun` accepts asynchronous tools. Mixed tool sets and incompatible run methods fail before an LLM request. The defaults are 8 LLM requests and 32 tool calls per run; constructor settings and per-run `max_iterations=` / `max_tool_calls=` can change them. A limit error exposes a partial result through `.result`. `AgentResult.response` is the final model response, `.messages` is the final request transcript, `.usage` sums model usage across requests, and `.steps` records each model response and successful tool execution. These fields can contain sensitive content when accessed or serialized.

## Conversation and context

Runs are fresh by default. Pass `Conversation()` to start an explicit multi-turn conversation, then use the new value returned by each successful run:

```python
from legion import Agent, ContextPolicy, Conversation, LLM

agent = Agent(
    llm=LLM("gpt-6-luna", max_tokens=512),
    role="Assistant",
    goal="Answer clearly",
    context=ContextPolicy(max_context_tokens=32000, output_reserve=1024),
)
conversation = Conversation()
first = agent.run("My name is Ada.", conversation=conversation)
conversation = first.conversation
assert conversation is not None
second = agent.run("What is my name?", conversation=conversation)
print(second.output)
```

The input conversation is never changed; you may keep it to branch later. A continuation is bound to the same model and exact system prompt. `Conversation.items` exposes defensive copies of the complete Responses history, including reasoning and function items. It is sensitive data. `clear()` returns a fresh empty conversation. The agent uses `store=False`, manual item replay, and no OpenAI-hosted conversation.

With `ContextPolicy`, Legion calls `responses.input_tokens.count` before each model request. When the count reaches the configured threshold, it calls `responses.compact` on completed history and recounts. Set `max_context_tokens` to your model's actual window and reserve space for output and reasoning. These extra API calls add latency. `AgentResult.input_token_counts` and `.compactions` report what happened; `.request_items` is the final request's exact Responses input. `iterations` and `usage` still describe generation calls only. `Agent.compact(conversation)` and `acompact` allow explicit compaction. If the request still exceeds the budget, Legion raises `ContextBudgetExceededError` without trimming user input or tool output. The compacted history is opaque and may not preserve every old detail.

Run `uv run python examples/context_chat.py` for an offline scripted two-turn example that shows a compaction event. For real requests, configure `.env` and use `examples/context_live.py` for ordinary continuation or `examples/context_compaction_live.py` to log conversation snapshots before and after native compaction. For example: `uv run --env-file .env python examples/context_compaction_live.py`. Set `LEGION_CONTEXT_TOKENS` and `LEGION_OUTPUT_RESERVE` to values appropriate for the selected model. There are no live OpenAI tests in CI.

## Persistent memory

Memory is opt-in and separate from `Conversation`. A `Memory` stores explicit text facts in a namespaced SQLite file and indexes them with OpenAI embeddings. Set `search_mode="cosine"` (default) or `"hybrid"` to combine cosine and SQLite FTS5 BM25 ranking. Hybrid mode requires SQLite with FTS5 enabled. Search scans the namespace's vectors in Python, so v6.0 targets small local stores (roughly 10,000 records per namespace). Namespaces separate SDK queries; they are not an access-control system.

```python
from legion import Agent, LLM, Memory, MemoryPolicy, OpenAIEmbedder

memory = Memory(
    "legion-memory.db",
    namespace="user-123",
    embedder=OpenAIEmbedder(),
    search_mode="hybrid",
)
agent = Agent(
    llm=LLM("gpt-6-luna"),
    role="Assistant",
    goal="Answer clearly",
    memory=MemoryPolicy(memory),
)
result = agent.run("My preferred editor is Neovim.")
print(result.output)
print([write.status for write in result.memory_update.writes] if result.memory_update else [])
```

With `MemoryPolicy`, Legion recalls relevant records before the primary run. After a successful answer it creates a separate memory agent, which reads the available conversation transcript and uses its private `remember` tool to save durable facts. The memory agent uses the primary `LLM` by default; set `memory_llm=` to use another OpenAI-backed `LLM`. For a long readable transcript, Legion splits it into bounded chunks and makes additional Responses calls to summarize each chunk before extraction. These calls, embeddings, and exact input-token counts add cost and latency. The memory agent may decide that no fact is worth saving. Its judgment and its instruction to avoid secrets are not deterministic filters.

`Memory.remember(text)` checks cosine similarity before writing. Exact normalized duplicates are skipped. For a high-similarity but different fact it returns `status="similar"` with candidate records; the caller or memory agent must choose `resolution="skip"`, `"replace"` with a candidate ID, or `"keep_both"`. Similarity alone cannot tell whether two facts conflict. An unresolved candidate makes the automatic update raise `MemoryUpdateError` with the completed primary answer in `.primary_result` and committed writes in `.writes`. Memory writes already made in that run remain in SQLite. A failed primary run does not start memory extraction. Set `auto_recall=False` or `auto_update=False` in `MemoryPolicy` to disable the respective phase.

`AgentResult.usage` remains primary generation usage. `memory_update.usage` reports the summarizer and memory agent's generation usage; `memory_embedding_usage` reports embedding calls and provider-reported input tokens separately. Recalled text is sent to the primary model in a user-level block and excluded from the returned `Conversation` continuation. It is still visible in `AgentResult.messages` and `.request_items`. Native v4.0 compaction can leave only opaque earlier history, which memory extraction cannot decode. Save snapshots explicitly if you need them:

```python
from legion import ConversationStore

store = ConversationStore("legion-memory.db", namespace="user-123")
if result.conversation is not None:
    store.save("session-1", result.conversation)
old = store.load("session-1")
store.delete("session-1")

for record in memory.list():
    memory.delete(record.id)
memory.clear()  # deletes any remaining records in this namespace
```

The SQLite file contains plaintext facts and conversation snapshots; choose its location and access permissions accordingly. `uv run python examples/memory.py` runs an offline demonstration with fake OpenAI clients and a temporary SQLite file. For a manual live demonstration, set your key in `.env` and run `uv run --env-file .env python examples/memory_live.py`. It tells the agent that the user is Ayush, his girlfriend is Dhruvi, and he loves biryani; a new agent then answers a question using the saved memory. Set `LEGION_MEMORY_DB` to choose the SQLite path. This live example makes billable calls and is never run by CI.

## Routing and worker delegation

`Router` asks a dedicated tool-free agent to choose one named route, then passes the original input to that route's agent. Invalid decisions get one correction attempt by default. Unchosen agents do not run. A selected agent can use `delegation=True` to spawn short-lived workers from its own tool loop:

```python
from legion import Agent, LLM, Route, Router

llm = LLM("gpt-6-luna")
dispatcher = Agent(llm=llm, role="Dispatcher", goal="Choose the right specialist")
billing = Agent(llm=llm, role="Billing specialist", goal="Resolve billing questions",
                delegation=True, max_workers=2)
technical = Agent(llm=llm, role="Technical specialist", goal="Resolve product issues")
router = Router(router=dispatcher, routes={
    "billing": Route(agent=billing, description="Charges, invoices and refunds"),
    "technical": Route(agent=technical, description="Product faults and errors"),
})
result = router.run("Why was I charged twice?")
print(result.route_name, result.output)
print(result.agent_result.delegations)
```

The parent model supplies each worker's role, goal, and self-contained instruction. Workers share its `LLM` client but receive no parent conversation, tools, context policy, or memory policy, and cannot delegate. `max_workers` limits worker starts per parent run; the parent's existing iteration and tool-call limits still apply. Worker failure stops the parent with `DelegationError` and a partial result. `AgentResult.usage` remains the parent's generation usage, `worker_usage` reports completed workers, and `total_usage` adds them. A routed result adds router usage to the chosen agent's `total_usage`. Routing and delegation may make additional billable calls. Run `uv run python examples/routing_delegation.py` for a fully offline demonstration. For separate manual live examples that print the routed request and spawned workers, set `.env` and run `uv run --env-file .env python examples/routing_live.py` or `uv run --env-file .env python examples/delegation_live.py`.

## Graph workflows

`Workflow` connects existing agents and orchestration objects in a fixed directed acyclic graph. Root nodes receive the original request. A downstream node receives the original request plus the text outputs of its active direct predecessors. Conditional edges inspect a completed node's `WorkflowNodeResult`; branches with no active input are skipped. All incoming decisions resolve before a join runs. At most `max_concurrency` nodes run at once (default 4). `run` uses threads; `arun` uses native async calls. Each workflow run has independent state.

```python
from legion import Agent, LLM, Workflow, WorkflowEdge, WorkflowNode

llm = LLM("gpt-6-luna")
classifier = Agent(llm=llm, role="Classifier", goal="Reply billing or technical")
billing = Agent(llm=llm, role="Billing", goal="Handle billing requests")
technical = Agent(llm=llm, role="Technical", goal="Handle technical requests")
merger = Agent(llm=llm, role="Merger", goal="Write the final answer")
workflow = Workflow(
    nodes=[
        WorkflowNode(name="classify", runner=classifier),
        WorkflowNode(name="billing", runner=billing),
        WorkflowNode(name="technical", runner=technical),
        WorkflowNode(name="answer", runner=merger),
    ],
    edges=[
        WorkflowEdge(source="classify", target="billing",
                     condition=lambda result: result.output == "billing", label="billing"),
        WorkflowEdge(source="classify", target="technical",
                     condition=lambda result: result.output == "technical", label="technical"),
        WorkflowEdge(source="billing", target="answer"),
        WorkflowEdge(source="technical", target="answer"),
    ],
    output="answer",
)
workflow.graph()  # prints Mermaid flowchart source and returns the same text
result = workflow.run("Please check my invoice")
print(result.output)
```

Conditions are ordinary synchronous Python predicates. When several incoming branches are active, the target sees all their text in edge declaration order. `WorkflowResult.node_results` includes completed and skipped nodes in node declaration order; `execution_order` records starts. Its `usage` sums reported generation usage across completed nodes. If a node fails, `WorkflowExecutionError.partial_result` keeps known successes and `__cause__` is the original failure. If all paths to `output` are skipped, `WorkflowNoPathError` is raised. `graph()` prints Mermaid source, not an image, and does not run the workflow. Run `uv run python examples/workflow.py` for a fully offline graph, branch, join, and result demonstration. For a live classify → even/odd handler → answer workflow that prints each node's input and output, run `uv run --env-file .env python examples/workflow_live.py 17`. Its parity classifier uses local Python logic; the selected handler and final answer make billable model requests. CI does not run the live example.

## Sequential multi-agent tasks

Use `Task` to assign work to an existing agent, then run an ordered `Legion`. Each task receives the original request and all earlier task outputs as labeled text. `expected_output` describes the desired answer; v5.0 does not validate it. Runs do not share a `Conversation` between agents.

```python
from legion import Agent, LLM, Task, Legion

researcher = Agent(llm=LLM("gpt-6-luna"), role="Researcher", goal="Find useful facts")
writer = Agent(llm=LLM("gpt-6-luna"), role="Writer", goal="Write clear summaries")
workflow = Legion(tasks=[
    Task(name="research", description="Research the request", expected_output="Key findings", agent=researcher),
    Task(name="write", description="Write a summary", expected_output="A concise summary", agent=writer),
])
result = workflow.run("Explain vector databases")
print(result.output)
```

`LegionResult.task_results` contains each exact handoff input and full `AgentResult`; `usage` sums completed agent runs. If an agent fails, `TaskExecutionError.partial_result` contains completed tasks and `__cause__` retains the original error. No automatic retry occurs. Run `uv run python examples/sequential_legion.py` for a fully offline demonstration.

## Hierarchical orchestration

`HierarchicalLegion` has a manager and a named pool of workers. The manager chooses a predefined task and worker, reviews the answer, and may request a bounded revision. Tasks have no preassigned agent. Every manager choice is validated; no worker outside the pool can run. Manager control replies must be plain JSON objects. This is separate from v5.0 `Legion`, whose fixed task order and agent assignments are unchanged.

```python
from legion import Agent, HierarchicalLegion, HierarchicalTask, LLM

manager = Agent(llm=LLM("gpt-6-luna"), role="Manager", goal="Assign and review work")
researcher = Agent(llm=LLM("gpt-6-luna"), role="Researcher", goal="Find useful facts")
writer = Agent(llm=LLM("gpt-6-luna"), role="Writer", goal="Write clear summaries")
team = HierarchicalLegion(
    tasks=[
        HierarchicalTask(name="research", description="Research the topic", expected_output="Key findings"),
        HierarchicalTask(name="write", description="Write a report", expected_output="A concise report"),
    ],
    manager=manager,
    workers={"researcher": researcher, "writer": writer},
)
result = team.run("Explain vector databases")
print(result.output, result.usage.total_tokens)
```

The manager may choose task order. `HierarchicalResult` records accepted tasks, every delegation attempt and manager response, plus separate manager and worker usage. Invalid control consumes the finite decision budget. Manager or worker failures stop without retries and expose completed work in `HierarchyTaskError.partial_result`. Defaults are 32 manager decisions and 2 revisions per task. Run `uv run python examples/hierarchical_legion.py` for an offline scripted demonstration. For a live manager delegating to a researcher and explainer, run `uv run --env-file .env python examples/hierarchical_legion_live.py`; it logs assignment, worker execution and review as they happen, then prints the delegation record. Live OpenAI calls are not part of CI.

## Parallel orchestration

`ParallelLegion` runs two or more independent `Task` objects concurrently, then sends their outputs in task order to a caller-supplied merger agent. Each task needs a distinct agent. `max_concurrency` (default 4) limits how many workers start at once. `run` uses threads; `arun` uses native async requests. The merger starts only when all workers succeed.

```python
from legion import Agent, LLM, ParallelLegion, Task

researcher = Agent(llm=LLM("gpt-6-luna"), role="Researcher", goal="Find facts")
reviewer = Agent(llm=LLM("gpt-6-luna"), role="Reviewer", goal="Find caveats")
merger = Agent(llm=LLM("gpt-6-luna"), role="Merger", goal="Combine findings")
team = ParallelLegion(
    tasks=[
        Task(name="facts", description="Research facts", expected_output="Key facts", agent=researcher),
        Task(name="caveats", description="Find caveats", expected_output="Key caveats", agent=reviewer),
    ],
    merger=merger,
    max_concurrency=2,
)
result = team.run("Explain vector databases")
print(result.output, result.usage.total_tokens)
```

`ParallelResult.task_results` and the merger input follow task definition order, even if workers finish in another order. `worker_usage`, `merger_usage`, and `usage` expose component-wise totals. Worker failures raise `ParallelTaskError` with completed results in `.partial_result` and observed failures in `.failures`. Merger failures raise `ParallelMergerError` with all worker results. Both retain the original exception as `__cause__`. No worker output is truncated or summarized by this orchestration layer. Run `uv run python examples/parallel_legion.py` for an offline demonstration. For a live example that prints each agent's input and output plus the final merged result, use `uv run --env-file .env python examples/parallel_legion_live.py`.

## Evaluator–optimizer

`EvaluatorOptimizer` asks a task's writer agent for a draft and a separate critic agent for a JSON verdict. A rejection with specific feedback prompts a complete revision. A successful result contains the accepted writer draft, every round, and separate writer and critic usage. A rejected final round raises `OptimizationLimitError` with the last draft and all completed rounds in `.partial_result`.

```python
from legion import Agent, EvaluatorOptimizer, LLM, Task

writer = Agent(llm=LLM("gpt-6-luna"), role="Writer", goal="Explain clearly")
critic = Agent(llm=LLM("gpt-6-luna"), role="Critic", goal="Review accuracy and clarity")
optimizer = EvaluatorOptimizer(
    task=Task(
        description="Explain vector databases to a beginner",
        expected_output="One clear paragraph with an example and a limitation",
        agent=writer,
    ),
    critic=critic,
    max_rounds=3,
)
result = optimizer.run("What is a vector database?")
print(result.output)
```

The critic must reply with exactly `{"accepted": true|false, "feedback": "..."}` as plain JSON; a rejection requires nonblank feedback. Malformed verdicts raise `OptimizationProtocolError`; writer or critic failures raise `OptimizationExecutionError` with the original as `__cause__` and completed work in `.partial_result`. Calls are stateless and do not share a `Conversation`. Run `uv run python examples/evaluator_optimizer.py` for an offline demonstration. To see real drafts, feedback, and changes between rounds, run `uv run --env-file .env python examples/evaluator_optimizer_live.py "Explain the Mughal Empire"`. This live example uses a topic-neutral task; the command-line question becomes the original request. The critic may accept the first draft, so a revision is not guaranteed. No live OpenAI test is part of CI.

## Contract

- Accept a nonempty sequence of text `Message` objects or dictionaries. Roles: `system`, `user`, `assistant`, `tool`; tool messages require a call ID and assistant tool calls carry structured IDs, names, and raw JSON arguments. Validation runs before requests. `LLM` calls do not retain history; callers pass it explicitly.
- Constructor settings: required `model`; optional `temperature`, `max_tokens`, `top_p`, `stop`, `seed`, `timeout`, credentials, `base_url`, and client injection. Per-call settings win; overriding with `None` removes a setting. Top-level `None` is omitted.
- `max_tokens` maps to `max_output_tokens`. You may use the canonical name instead; setting both is an error. `stop`, `seed`, `n`, and `max_completion_tokens` are rejected. Model-specific capabilities/ranges are checked by OpenAI.
- SDK-supported extras such as `user=` pass through. Unsupported keywords fail clearly; passthrough is provider-specific. Function tools are supported per call; streaming, JSON mode, multimodal input and multiple choices are rejected. Transport settings cannot be overridden per call. `extra_body` extension fields cannot replace Legion's message/configuration controls or enable excluded capabilities.
- `timeout` is an SDK transport timeout, not an end-to-end deadline. Omitted timeout uses the SDK default. Owned clients use `max_retries=0`; Legion adds no retries.
- Responses contain `content`, `finish_reason`, structured `tool_calls`, `usage`, reported `model`/`id`, and the identical SDK response in `raw`. Reasons: `stop`, `length`, `content_filter`, `tool_calls`, `other`. Null text becomes `""`; absent usage becomes zero counts. Zeros can mean unavailable usage. Refusal may yield empty text; inspect `raw` when needed. Malformed responses raise `LLMError`.
- `raw` is excluded from repr and normal Pydantic serialization. `result.model_dump()` / `model_dump_json()` return normalized fields only.

## Clients and ownership

`client=` accepts a sync OpenAI-compatible object with `responses.create`; `async_client=` accepts its native async equivalent. Borrowed clients need no Legion credential, are never closed/modified, and retain their own auth, base URL and retry policy. The zero-retry promise applies only to owned clients. With one client injected, using the other path requires credentials. Explicit `timeout` still reaches an injected client's request method. Legion sends `store=False` and carries response items explicitly between tool turns; it does not use server-side conversation state.

Legion creates and closes a client within each non-injected call, including on failure/cancellation. This version does not pool connections across calls. Async cancellation propagates unchanged. `base_url=` configures owned clients only; other providers are not supported. The SDK's environment behavior for other transport defaults remains in effect.

For offline application tests:

```python
from types import SimpleNamespace
from legion import LLM, Message

reply = SimpleNamespace(
    id="example", model="example", status="completed", usage=None,
    output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="hello")])],
)
client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: reply))
result = LLM("example", client=client).complete([Message(role="user", content="hi")])
assert result.content == "hello"
```

## Errors and logging

All public errors derive from `LegionError`:

```text
ConfigurationError
InvalidMessageError (also ValueError)
LLMError
  AuthenticationError (401/403)
  RateLimitError
  LLMTimeoutError
  LLMConnectionError
  BadRequestError (400/404/422)
    ContextLengthExceededError
AgentError (incomplete agent response; exposes response)
  AgentConfigurationError
  ToolCallError
  ToolExecutionError
  MaxIterationsError
  MaxToolCallsError
  ContextBudgetExceededError
ToolDefinitionError
```

Other provider API failures, including 5xx, raise `LLMError`. SDK exceptions are preserved as `__cause__`. Invalid `Message(...)` construction raises Pydantic `ValidationError`; invalid messages passed to completion raise `InvalidMessageError`.

Logger `legion` emits DEBUG records for successful calls with model, message count, latency seconds, and usage only. Legion installs no handlers or levels. Its repr, log records and generated error messages exclude credentials, message bodies and raw provider errors. The exact original exception cause and `raw` remain opaque escape hatches: third-party data, caller logging, and tracebacks with locals are outside this guarantee. Do not log those objects as sanitized data.

## Development and verification

`uv.lock` records the development resolution; consumer dependency ranges live in `pyproject.toml`. Use uv for environments and dependency updates.

```sh
uv sync --locked
make test
uv run pytest
uv run mypy src/legion tests/typing
uv run ruff check src tests examples scripts
uv run ruff format --check src tests examples scripts
uv run python -m build --installer uv
```

Offline tests block external sockets, use fakes and actual SDK requests through `httpx.MockTransport`, and clear credentials. Unix sockets remain allowed for asyncio's local wakeups. Acceptance IDs A1–A24, B1–B19, and C1–C28 correspond to the [v1.0](specs/v1.0-llm-wrapper.md), [v2.0](specs/v2.0-single-agent.md), and [v3.0](specs/v3.0-autonomous-agent.md) specs, amended by the [Responses API migration](specs/responses-api-migration.md).

All automated tests are offline. There is no real-key test, live-test flag or live CI job. `.env.example` is only for running an SDK example yourself; `LEGION_MODEL` selects its model. CI requires no `.env` file, OpenAI key or repository secrets. See the [v1.0 verification](specs/v1.0-verification.md), [v2.0 verification](specs/v2.0-verification.md), and [v3.0 verification](specs/v3.0-verification.md) for checks actually run.

## GitHub Actions setup

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs when pull requests are opened, reopened or updated, and on manual dispatch. Normal branch pushes without an open pull request do not trigger CI. It tests Python 3.10/3.14 with locked dependencies and runtime lower bounds on 3.10, checks typing/lint/formatting, builds wheel + source archives, verifies the installed wheel outside the checkout, and uploads `legion-sdk-distributions`. It delivers packages as workflow artifacts; registry publication is a separate release decision.

1. Push a feature branch, such as `legion/v3.0`, to GitHub. The branch should include `uv.lock` and the workflow.
2. In **Settings → Actions → General**, allow checkout, setup-uv and upload-artifact (subject to organization policy). Only read access to repository contents is needed. Offline CI requires no secrets.
3. Open a pull request from a feature branch into your default branch. In **Actions → CI** or the PR's **Checks** tab, verify that all three test jobs and the package job pass. Later commits to that open PR rerun CI; ordinary pushes without a PR do not.
4. After the first run, optionally add a branch ruleset under **Settings → Rules → Rulesets** targeting the default branch. Require the three `Tests (...)` checks and `Build and verify package` before merging; select actual names shown by GitHub. Availability depends on your plan/policy.
5. For a manual offline run, use **Actions → CI → Run workflow** after the workflow is on the default branch. No keys or other inputs are required.
6. Download wheel/source archives from a successful run's **Artifacts** section (14-day retention). PyPI publishing is not configured.

References: [uv Actions integration](https://docs.astral.sh/uv/guides/integration/github/), [manual workflow runs](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow), and [repository rulesets](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/creating-rulesets-for-a-repository).
