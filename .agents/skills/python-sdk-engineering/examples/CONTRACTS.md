# Original executable examples

These examples teach a small set of engineering contracts. They are not a complete SDK, a provider integration, or a production-readiness claim. No upstream implementation was copied.

## What the code promises

`runtime.py` uses Python 3.11+ standard-library asyncio. It has ordinary functions, typed immutable records, and callable boundaries; it has no agent manager, provider registry, middleware stack, graph, or dependency container.

- `run` starts fresh history for each invocation, snapshots the tool mapping, borrows its callbacks, and returns an immutable result/history on success.
- The model callback receives normalized immutable records and returns either `Final` or a nonempty `ToolBatch`. Empty final text is valid. The runtime preflights call IDs, names, and the entire batch's tool budget before any member executes.
- Tools execute serially. Their results preserve call identity and order. Tool/provider exceptions and cancellation propagate; they are not retried or turned into success-shaped text.
- Request budget counts model-callback invocations; tool budget counts admitted tool attempts. Internal transport retries, token usage, and monetary cost are not measured.
- `bounded_map` creates a fixed number of worker tasks and pulls a finite iterable lazily. It retains input order even if completion order differs. Child failure cancels/awaits siblings and surfaces `ExceptionGroup`; external cancellation propagates after task-group teardown.
- Worker task count and in-flight inputs are bounded; accumulated results are O(n). `next(items)` must be nonblocking and the iterator must belong to this call. This is not a streaming result queue.

The frozen dataclasses carry actual domain state. Empty exception classes define meaningful catchable failure categories. Neither is the behaviorless-manager anti-pattern.

## Deliberate limits

The tool interface accepts one string argument and returns a string. A real adapter must validate untrusted wire responses and construct the normalized records; a tool needing structured input validates that input at its boundary (see rule 5). Type annotations/dataclasses do not validate arbitrary JSON. The runtime is not permission enforcement or a sandbox.

No streaming model API, sync bridge, structured-output schema generator, retry scheduler, graph execution, persistence, remote provider adapter, process isolation, or distributed admission is implemented. Callers can impose an asyncio deadline around `run`; this example does not implement nested shared budgets or a distributed cancellation token. A delegate wrapped as a tool would need an explicit allocation/shared-budget contract before use.

On failure, the run raises and does not expose its partial history. Completed tool effects are not rolled back. Batch preflight prevents known invalid batches from starting, but does not make the batch atomic. Duplicate-ID rejection applies only within a live run and is not durable idempotency. Cancellation cannot interrupt a tool that blocks the event loop or suppresses cancellation; such tools violate this example's cooperative async contract.

The test of `aclosing` demonstrates consumer-owned async-generator cleanup independently of the runtime; it does not imply the runtime implements streaming. The borrowed-resource test demonstrates caller-owned lifetime, not a real HTTP client's shutdown semantics. Repeated native cancellation, AnyIO/Trio level cancellation, failed async finalizers, process crashes, and remote side effects need separate verification if promised.

## Run the checks

From the skill directory, with Python 3.11 or newer:

```bash
python -m unittest discover -s examples -p 'test_*.py' -v
```

No third-party package or credentials are needed. Tests use Events for ordering and ten-second timeouts only as hang guards. They assert budgets before effects, response/result correlation, isolation, error identity, ownership, laziness, maximum active work, result ordering, and drained child tasks.

The Markdown snippets in references are contextual teaching fragments, including intentionally bad code. Their Python syntax can be parsed, but they are not standalone executable modules. In particular, the Pydantic validation example requires Pydantic v2, provider examples use illustrative boundary names, and dependency TOML uses schematic package names. Do not install those names literally.

## Verification record

Verification performed on 2026-11-29:

- All 18 tests passed under CPython 3.14.10 and 3.12.13.
- The skill frontmatter passed the skill-creator validator; UI metadata was generated with its helper.
- All 19 numbered principles contain the six requested elements. Internal links and pinned source blobs were checked against the local Git object databases. All 18 Python teaching snippets and both Python files parse with Python 3.11 syntax rules; this is not a Python 3.11 execution test.
- Static type checking and Ruff lint were not run: neither tool was installed, and installing the temporary verification dependencies failed because `pypi.org` DNS resolution was unavailable. The examples' runtime tests do not substitute for those checks.
- Upstream suites and live provider/database/distributed behavior were not executed. Pydantic-dependent teaching fragments were syntax-checked, not runtime-tested.
