# Concurrency and failure principles

Evidence identifiers resolve to pinned commits in [the catalog](evidence.md). Snippets are original contextual fragments. Python 3.11+ `asyncio` is the example runtime; AnyIO level cancellation requires additional, tested cleanup semantics.

## 11. Asynchronous programming: one honest execution model

**Rule.** Make I/O paths genuinely async and await operations directly. Adapt unavoidable blocking work at an explicit thread/process boundary. A sync wrapper must respect active-loop rejection and resource loop affinity; do not bridge by repeatedly creating loops around a pooled client.

**Evidence.** Pydantic AI revised its sync streaming bridge after task/loop affinity failures [H01](evidence.md#h01), with public entry-point regression tests [P19](evidence.md#p19). CrewAI's `kickoff_async` offloads sync kickoff while `akickoff` uses native async execution [C07](evidence.md#c07); `CrewStructuredTool.ainvoke` sends sync tools to a thread [C06](evidence.md#c06).

**Why it works.** Native async I/O gives cancellation checkpoints and avoids blocking unrelated tasks. Explicit adaptation exposes the fact that cancellation of the awaiter does not terminate a thread. Context variables copied into a worker do not propagate subsequent worker writes back to the caller.

**Apply when.** Network/tool execution can use async APIs, or a sync dependency must coexist with an event loop. Specify supported backend and Python versions; test every promised bridge.

**Do not apply when.** CPU-bound Python work needs process isolation or a native implementation rather than `to_thread`. Do not mark a function async and then call blocking I/O inside it. A tiny async-only SDK need not supply sync streaming.

**Good / anti-pattern.** The first function receives an async-capable client. For a sync-only client, use `await asyncio.to_thread(...)` and document unfinished-worker effects after cancellation.

```python
async def read_document(client, url: str) -> str:
    response = await client.get(url)
    response.raise_for_status()
    return response.text

# Bad: deferral in the signature does not make the body nonblocking.
async def bad_read_document(sync_client, url: str) -> str:
    return sync_client.get(url).text
```

## 12. Cancellation and cleanup: lexical ownership beats eventual cleanup

**Rule.** Scope resources and child tasks to a visible owner. Propagate cancellation after cleanup; cancel **and await** owned tasks. Scope async iterators explicitly when consumers can break early. Close owned clients; never close borrowed clients without an ownership-transfer contract.

**Evidence.** Pydantic AI's concurrency guide [P03](evidence.md#p03), task drain [P22](evidence.md#p22), tool failure cleanup [P15](evidence.md#p15), and provider exit [P13](evidence.md#p13) make these obligations explicit. CrewAI's thread bridge [C07](evidence.md#c07) illustrates the limit of cancellation through sync work. Its abort fix [H06](evidence.md#h06) supplies a related control-flow lesson, not proof of asyncio cleanup correctness.

**Why it works.** Scope exit becomes a reliable observation point: owned children have finished, resources have closed, and cancellation has not become a success result. Plain `async for ... break` does not guarantee immediate iterator cleanup.

**Apply when.** Opening clients, streams, generators, task groups, locks, or spans; include partial setup, early break, error, and cancellation in tests.

**Do not apply when.** Blanket shielding would let ordinary work ignore cancellation indefinitely. Repeated native cancellation can interrupt async cleanup; an AnyIO cancelled scope repeatedly raises at checkpoints. If cleanup must survive those conditions, give it a bounded owned/shielded scope appropriate to the runtime and verify it. Never imply `finally` guarantees remote rollback or immediate thread termination.

**Good / anti-pattern.** `open_events()` is an async generator that releases its resource in `finally`; `aclosing` is appropriate for that explicit `aclose` contract.

```python
from contextlib import aclosing

async def first_event():
    async with aclosing(open_events()) as events:
        async for event in events:
            return event
    return None

# Bad: teardown depends on generator finalization after the consumer exits.
async def bad_first_event():
    async for event in open_events():
        return event
    return None
```

For a finite set of required child operations, prefer `async with asyncio.TaskGroup()`; it waits for owned children and cancels siblings on failure. Its `ExceptionGroup` is observable API behavior. Do not flatten multiple failures into the first error without a deliberate contract.

## 13. Bounded concurrency: bound admission, not just active calls

**Rule.** Limit active work and waiting work at the layer owning the scarce resource. Bound task creation with fixed workers or a bounded producer queue. A local limit is not a fleet-wide quota. Avoid a parent holding the only permit while awaiting a child that needs it.

**Evidence.** Pydantic AI's limiter tracks both active and queued operations [P16](evidence.md#p16); its tests cover cancellation just after slot grant and queue races. The nested MCP sampling fix [H02](evidence.md#h02) refuses a shared parent limiter instead of deadlocking. CrewAI's batch path creates one task per input [C08](evidence.md#c08); its summary semaphore [C17](evidence.md#c17) caps active calls but still admits all chunks. These are precise local observations, not a verdict on all execution modes.

**Why it works.** Fixed admission prevents memory growth from queued tasks. Independent quotas for model requests, tools, and run admission avoid accidental recursive locking. Reserving all estimated tokens is a different policy from limiting concurrent sockets.

**Apply when.** Batch size or incoming demand can grow, provider quotas exist, or tools fan out to other agents. Define waiting/rejection behavior, fairness needs, and result order.

**Do not apply when.** A fixed tiny fan-out only needs a task group. Do not add Redis for a single-process limit. Do not allocate a new semaphore per task and call it a shared limit. A result-collecting map still uses memory proportional to results; use a bounded output sink for an unbounded stream.

**Good / anti-pattern.** The executable worker implementation is [bounded_map](../examples/runtime.py); it lazily pulls input and creates at most `workers` child tasks.

```python
results = await bounded_map(items, process, workers=4)

# Bad for unbounded/large input: the semaphore does not bound task allocation.
async def bad_map(items, process):
    semaphore = asyncio.Semaphore(4)

    async def one(item):
        async with semaphore:
            return await process(item)

    return await asyncio.gather(*(one(item) for item in items))
```

## 14. Error handling: classify before recovery

**Rule.** Separate invalid configuration, invalid model/tool input, transient transport failure, terminal operational failure, and control flow. Catch narrowly at the boundary able to decide recovery. Preserve causes; define one owner and finite budget for each retry layer.

**Evidence.** Pydantic AI explicitly separates validation/deferral [P10](evidence.md#p10) and timeout-to-model-correction behavior [P11](evidence.md#p11). CrewAI's broad tool recovery swallowed `HookAborted` until [H06](evidence.md#h06), with a regression distinguishing abort from ordinary error [C12](evidence.md#c12). `BaseLLM` installs transport retry wrapping on subclasses [C09](evidence.md#c09), making retry ownership a concrete review concern.

**Why it works.** Callers can act on stable errors without parsing strings; deliberate termination cannot become another agent iteration. Explicit budgets prevent multiplicative retries across HTTP client, adapter, engine, and application.

**Apply when.** Translating provider errors or adding model correction/retry. Test exhausted budgets, nonretryable failures, cancellation during backoff, and effectful operations whose outcome is unknown.

**Do not apply when.** A timeout could mean a remote write committed: automatic retry requires service-side idempotency or reconciliation. Do not route every timeout back to the model just because one upstream toolset does. `except BaseException` is justified for cleanup followed by re-raise, not routine fallback.

**Good / anti-pattern.** The schema validation catch wraps only the validation operation, so a bug raised inside `search` cannot be misclassified as bad model input. Retry orchestration, if any, sits outside with a budget.

```python
async def corrected_search(raw: str) -> str:
    try:
        args = SearchArgs.model_validate_json(raw)
    except ValidationError as exc:
        raise CorrectableToolInput("query and bounded limit required") from exc
    return await search(args.query, limit=args.limit)

# Bad: swallows cancellation, policy aborts, programmer defects and system exit.
async def bad_search(raw: str) -> str:
    try:
        return await search(raw, limit=10)
    except BaseException:
        return "No results; try again."
```
