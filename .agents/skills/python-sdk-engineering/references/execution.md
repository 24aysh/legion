# Execution principles

Source identifiers resolve to immutable commit/location anchors in [evidence](evidence.md). Examples are original; contextual fragments name their surrounding dependencies.

## 6. Agent execution loops: make termination and progression explicit

**Rule.** Use an explicit loop with finite request/tool budgets and distinct final/tool-call outcomes. Check budgets before starting avoidable work. A reasoning iteration, HTTP attempt, tool attempt, and validated answer are different events; name and count them accordingly.

**Evidence.** Pydantic AI's request/tool nodes [P08](evidence.md#p08) use usage checks [P07](evidence.md#p07); `test_retry_limit` tests the caller-visible limit. CrewAI's `check_max_iterations` [C05](evidence.md#c05) routes to a forced-final-answer path. That is a product choice that can spend another request, not equivalent to a hard stop.

**Why it works.** The loop has an auditable progress argument. A malformed or adversarial model response cannot silently create unbounded work. A graph becomes useful for suspension and inspection, not simply because agents can loop.

**Apply when.** Any autonomous model/tool cycle runs, including nested agents. Test the exact boundary and define whether adapter retries count against a separate attempt budget.

**Do not apply when.** A one-shot completion needs no tool loop. Do not impose a silent forced answer at exhaustion; raise an explicit limit error or return a documented incomplete outcome. Token limits measured only after responses are not exact pre-spend guarantees.

**Good / anti-pattern.** Contextual fragment using normalized `Final`/tool batches; full budget checks appear in [runtime.py](../examples/runtime.py).

```python
async def bounded_reasoning(max_requests: int) -> str:
    for _ in range(max_requests):
        response = await request()
        if isinstance(response, Final):
            return response.text
        await execute_calls(response)
    raise LimitExceeded("request budget exhausted")

async def bad_reasoning() -> str:
    while True:
        response = await request()
        if isinstance(response, Final):
            return response.text
        await execute_calls(response)
```

## 7. Dependency injection: pass values, not a service locator

**Rule.** Inject concrete clients, configuration, and typed dependencies through parameters or an intentionally small context. Inject a narrow callable when only one operation is needed. The party constructing a resource owns closing it unless ownership is explicitly transferred.

**Evidence.** `RunContext[Deps]` and the dependencies guide [P09](evidence.md#p09) carry dependencies explicitly. Provider cleanup distinguishes owned from borrowed clients [P13](evidence.md#p13). CrewAI's late-bound store fix [H04](evidence.md#h04) shows how multiple configuration authorities complicate injection; its application guide explicitly passes state into crew inputs [C02](evidence.md#c02).

**Why it works.** Tests substitute real boundary values; runtime functions do not depend on global initialization order or hidden tenant credentials. Resource lifetime stays visible to callers.

**Apply when.** Tools need external services, tests need deterministic models, or runs use different tenants/configuration.

**Do not apply when.** Wrapping one scalar in a large dependency container only adds navigation. `ContextVar` can carry tracing/request metadata but should not become an untyped bag of application services. Injecting an object does not make concurrent use safe.

**Good / anti-pattern.** A tool only needs a lookup operation; no protocol is needed for a single method.

```python
from collections.abc import Awaitable, Callable

async def customer_name(customer_id: str,
                        lookup: Callable[[str], Awaitable[str]]) -> str:
    return await lookup(customer_id)

# Bad: runtime ownership and required setup are hidden.
async def bad_customer_name(customer_id: str) -> str:
    client = global_services.resolve("customer_client")
    return await client.lookup(customer_id)
```

## 8. Tool execution: validate before effects; preserve identity and order

**Rule.** Resolve an allowed tool, validate arguments, and apply admission/authorization checks before invoking it. Preserve call IDs through results. Distinguish correctable input errors from operational failures and control flow. Do not repeat effectful calls merely because the response was lost.

**Evidence.** Pydantic AI separates validation and execution [P10](evidence.md#p10), runs sequential barriers, and assembles results in call order [P15](evidence.md#p15). CrewAI shares `_parse_args` between sync/async execution [C06](evidence.md#c06). Its abort regression [H06](evidence.md#h06) demonstrates why a generic “tool error” handler cannot decide all failure policy.

**Why it works.** Invalid input cannot partially reach the effect boundary. Identity lets the next model request associate results with calls independently of completion order. A validation retry and a replay of a bank transfer have radically different risks.

**Apply when.** Executing any model-selected tool. Make batch preflight policy explicit: rejecting an invalid batch before any call differs from reporting per-call errors.

**Do not apply when.** Parallelizing tools that mutate the same resource or depend on prior results. Do not claim atomic batch execution because preflight succeeds: later operations can still fail after earlier effects complete. Do not treat an unknown tool name as permission to dynamically import code.

**Good / anti-pattern.** `SearchArgs` is the validated model from rule 5; `search` is an injected async function.

```python
async def execute_search(call_id: str, raw: str) -> ToolResult:
    args = SearchArgs.model_validate_json(raw)
    value = await search(args.query, limit=args.limit)
    return ToolResult(call_id, value)

# Bad: external effects begin before argument validation; no call correlation.
async def bad_execute_search(raw: str) -> str:
    value = await search(raw, limit=1000)
    SearchArgs.model_validate_json(raw)
    return value
```

## 9. Provider abstraction: normalize semantics at the adapter

**Rule.** Put wire encoding/decoding, authentication, provider SDK errors, and supported-option translation in adapters. Keep engine decisions provider-neutral. Promote common options only when their semantics really align; expose or reject provider-specific behavior explicitly.

**Evidence.** Pydantic AI's model request contract [P12](evidence.md#p12), ownership map [P02](evidence.md#p02), and provider lifecycle [P13](evidence.md#p13) separate responsibilities. CrewAI's Bedrock change [C15](evidence.md#c15), [H05](evidence.md#h05) consolidates sync/async configuration wiring. That diff does not prove the effective network retry count; verify exact SDK semantics separately.

**Why it works.** Adding a provider changes one translation boundary rather than the state machine. Shared engine tests can use normalized fixtures, while adapter tests capture actual payloads and errors.

**Apply when.** Supporting multiple providers, custom transports, or a provider-independent persisted protocol. A private function adapter can suffice initially.

**Do not apply when.** A lowest-common-denominator abstraction silently discards required features. Do not encode provider data in ordinary message strings or infer support from model-name substrings inside the engine. A giant abstract base class is not required for one `request` operation.

**Good / anti-pattern.** `encode`, `decode`, and the vendor exception live in the provider module; `ProviderUnavailable` is the SDK error contract.

```python
async def vendor_request(history: tuple[HistoryItem, ...]) -> Response:
    try:
        raw = await vendor_client.send(encode(history))
    except VendorUnavailable as exc:
        raise ProviderUnavailable("provider request failed") from exc
    return decode(raw)

# Bad: provider wire facts now spread through the execution loop.
async def bad_engine_step(history, provider):
    if provider.name == "vendor_a":
        return await provider.send({"special_messages": history})
    return await provider.send({"messages": history})
```

## 10. State management: distinguish configuration, run, and persistence

**Rule.** Keep reusable configuration separate from mutable run state. Make history ownership explicit; copy immutable views or isolate mutable values deliberately. Fresh run, conversation continuation, checkpoint resume, and fork are separate contracts.

**Evidence.** Pydantic AI's `GraphAgentState` distinguishes run and conversation identity [P14](evidence.md#p14). CrewAI's state model [C05](evidence.md#c05) and copy regression [C10](evidence.md#c10), [H03](evidence.md#h03) show the failure mode: copied checkpoint pointers and outputs caused fresh work to be skipped.

**Why it works.** Reusing an agent cannot silently reuse another run's cursor or outputs. Explicit ownership reduces locking and makes serialization boundaries testable. A shallow outer copy does not isolate mutable nested messages.

**Apply when.** An agent/configuration is reused, a request runs concurrently, or state outlives a call. Specify which objects are immutable and which owner alone may mutate them.

**Do not apply when.** Copying live clients, locks, or whole graphs as a reset mechanism. Shared caches are legitimate, but need their own concurrency/eviction contract; they are not run history. A dataclass's `frozen=True` does not recursively freeze mutable fields.

**Good / anti-pattern.** This example uses the frozen records and tuple history from the runnable runtime.

```python
def begin_run(prompt: str, prior: tuple[HistoryItem, ...]) -> list[HistoryItem]:
    return [*prior, User(prompt)]

# Bad: all calls append to one process-lifetime default list.
def bad_begin_run(prompt: str, history: list[HistoryItem] = []) -> list[HistoryItem]:
    history.append(User(prompt))
    return history
```
