# Evolution and verification principles

The [evidence catalog](evidence.md) pins every source and history reference. Original snippets are contextual except for the executable files linked below.

## 15. Extensibility: add a seam for demonstrated variation

**Rule.** Prefer a typed callable for one operation; introduce an object interface when implementations need several related operations, state, or lifecycle. Make ordering and failure semantics explicit. Do not automatically wrap, register, or instantiate user code without a concrete discovery or policy requirement.

**Evidence.** Pydantic AI's `FunctionModel` [P18](evidence.md#p18) adapts callbacks to the model boundary; `CombinedToolset` [P04](evidence.md#p04) composes existing behavior. CrewAI's `BaseLLM.__init_subclass__` [C09](evidence.md#c09) installs retries and `FlowPersistence` [C16](evidence.md#c16) registers subclasses. These are examples of actual extension policy, not defaults for a new SDK.

**Why it works.** The seam is testable and understandable without a framework lifecycle. A protocol becomes worthwhile when structural multi-method substitution exists, not merely to wrap a function signature.

**Apply when.** Two real adapters vary behind the same contract, callers need substitution, or a resource has an owned lifecycle. A known near-term integration can justify a seam before the second implementation lands if its requirements are concrete.

**Do not apply when.** Building speculative plugin marketplaces, middleware stacks, or registries. Do not use inheritance to share a few unrelated helpers. Avoid a callback forest that exposes every internal step as a permanent public contract.

**Good / anti-pattern.** Supply a caller-selected output validator directly; it can be a stateful bound method if necessary.

```python
from collections.abc import Callable

def accept_answer(text: str, validate: Callable[[str], str]) -> str:
    return validate(text)

# Bad: importing a class mutates global policy for unrelated callers.
validators = []

class AutoValidator:
    def __init_subclass__(cls):
        validators.append(cls())
```

## 16. Deterministic testing: prove the invariant at the real boundary

**Rule.** Test public behavior with deterministic boundary substitutes, explicit synchronization, and controlled time/randomness where used. Assert actual requests and lifecycle outcomes. Use recorded provider paths when wire behavior matters, but do not let a loose recording matcher conceal malformed requests.

**Evidence.** Pydantic AI's test guide explicitly notes that cassette matching may miss payload regressions [P17](evidence.md#p17); `FunctionModel` [P18](evidence.md#p18), type fixtures [P06](evidence.md#p06), and loop-affinity regression [P19](evidence.md#p19) cover different contracts. CrewAI's persistence fix tests both the chosen and unchosen store [H04](evidence.md#h04); copy tests preserve configuration while rejecting stale runtime state [H03](evidence.md#h03).

**Why it works.** Tests fail for violated requirements rather than incidental scheduling or implementation changes. Handshakes guarantee the intended interleaving; a timeout only prevents a hung test, not determines success.

**Apply when.** Changing state, concurrency, public typing, serialization, or provider payloads. Each test should identify the failure it catches. Use temporary files/stores for real persistence semantics and subprocesses only for process-dependent behavior.

**Do not apply when.** Mocking every internal method reproduces the implementation. Don't assert a live model's exact prose in routine CI, or equate a green fake with wire compatibility. Keep stochastic quality evaluation separate from deterministic engine correctness.

**Good / anti-pattern.** `started` is set by the worker after entering the critical operation; `task` is retained by its test owner. The timeout is a generous hang guard.

```python
async with asyncio.timeout(10):
    await started.wait()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
assert cleanup_done.is_set()
assert task.done()

# Bad: elapsed wall time does not prove the operation reached the cancel point.
await asyncio.sleep(0.01)
task.cancel()
assert task.cancelled()  # cancel() only requested cancellation
```

## 17. Backward compatibility: preserve behavior, not only names

**Rule.** Treat imports, signatures, defaults, output types, exception classes, event order, and persisted schemas as contracts. Use thin deprecation shims for released names; do not duplicate implementations. Define how old serialized data survives API cleanup.

**Evidence.** Pydantic AI's version policy [P20](evidence.md#p20) and architecture guide [P02](evidence.md#p02) distinguish API and persisted-data compatibility. CrewAI's executor deprecation module [C13](evidence.md#c13) warns and re-exports the same objects; the Flow facade preserves historical paths. None of this requires a new SDK to invent legacy aliases.

**Why it works.** Callers can migrate incrementally while bug fixes stay centralized. Preserving an old function name is insufficient if an omitted option now triggers a new behavior or old histories cannot load.

**Apply when.** Evolving any released surface. Record old/new caller examples; test a realistic prior serialized fixture when serialization changes. Make intentional breaks explicit under the SDK's own version policy.

**Do not apply when.** Maintaining speculative aliases for unreleased names, or preserving dangerous/contradictory behavior forever. A breaking correction still needs scope, justification and migration; do not silently widen it into a redesign.

**Good / anti-pattern.** `run` is the single implementation; this example assumes `execute` was actually released.

```python
import warnings

async def execute(prompt: str) -> str:
    warnings.warn("execute is deprecated; use run", DeprecationWarning, stacklevel=2)
    return await run(prompt)

# Bad: the compatibility path forks behavior and will miss future fixes.
async def bad_execute(prompt: str) -> str:
    return await old_copied_execution_loop(prompt)
```

## 18. Dependency management: keep installation promises testable

**Rule.** Minimize mandatory dependencies, isolate optional integrations, and justify version floors/caps by used APIs or verified incompatibilities. Distinguish a development lock from consumer package metadata. Test built artifacts and supported dependency/Python combinations proportionately.

**Evidence.** Pydantic AI's slim metadata has optional provider groups and documented bounds [P21](evidence.md#p21); provider import errors explain the needed extra. CrewAI's package metadata [C14](evidence.md#c14) demonstrates the cost of a broad default install, while root workspace overrides solve a different development-resolution problem. Do not copy those version numbers or advisory claims into a new library.

**Why it works.** Users install what they need; a lock file cannot mask an incorrect declared lower bound. Local workspace packages can hide missing wheel files or undeclared dependencies, so packaging checks serve a distinct purpose.

**Apply when.** Adding/changing a dependency, optional provider, Python floor, export, or build configuration. Test base install without extras, each changed extra, relevant minimum/latest supported versions, and import behavior from the built wheel.

**Do not apply when.** Reimplementing mature validation/HTTP/retry functionality merely to eliminate a useful dependency. Conversely, do not bring a large framework in for one helper. Exact pins can be justified by verified supply-chain/compatibility constraints; universal exact-pinning in library metadata usually harms composition.

**Good / anti-pattern.** Schematic TOML: these package names/version ranges illustrate packaging shape, not actual dependency recommendations. Choose real bounds from installed API tests.

```toml
# Good: the provider SDK is needed only by the provider integration.
[project]
dependencies = ["validation-library>=2.4,<3"]
[project.optional-dependencies]
vendor = ["vendor-sdk>=1.8,<2"]
```

```toml
# Bad: ordinary core users inherit unrelated integrations and a development pin.
[project]
dependencies = ["vendor-sdk==1.8.2", "vector-db", "notebook-ui", "pdf-toolkit"]
```

## 19. Multi-agent and durable execution: identify recovery boundaries

**Rule.** Compose child runs explicitly with owned lifetimes, isolated histories, defined parent/child budgets, and typed handoffs. Add persistence only for a recovery requirement. Distinguish completed state from an external side effect whose outcome is unknown; recovery must not blindly replay it.

**Evidence.** Pydantic AI documents delegation, programmatic handoff, and graphs as different complexity levels, with usage propagation [P23](evidence.md#p23); nested shared-limit failure is concrete history [H02](evidence.md#h02). CrewAI recommends focused crews inside application control flow [C02](evidence.md#c02), and its persistence contract saves after method completion [C16](evidence.md#c16). The crash-window analysis below is a distributed-systems deduction from that boundary, not a claim of an upstream defect or guarantee.

**Why it works.** A research agent's scratch history need not become the review agent's state. Finite shared or allocated budgets prevent recursive budget resets. A process can crash after a remote effect succeeds but before saving state; a checkpoint cannot retroactively make those operations atomic.

**Apply when.** Work has genuinely independent agent responsibilities, spans processes/restarts, or includes effectful tools. Define what success, cancellation, partial results, replay, and resume mean. For distributed writers, specify leases/fencing and atomic state transitions only where required.

**Do not apply when.** Two awaited functions satisfy the workflow. Do not add queues, consensus, event sourcing, or a scheduler for possible future scale. An in-memory deduplication set or checkpoint is not exactly-once delivery. Idempotency keys help only when the effect-owning service durably enforces them with compatible payload/retention semantics.

**Good / anti-pattern.** Contextual durable-effect example: `job_id` and `step_id` were persisted before the first attempt; `payments.charge` guarantees durable idempotency for that key. On an ambiguous failure, retain the same key and reconcile with that service. State-store failure after charging is safe to retry only under this stated provider contract.

```python
async def charge_step(job_id: str, step_id: str, amount: int) -> str:
    key = f"{job_id}:{step_id}"
    receipt = await payments.charge(amount, idempotency_key=key)
    await store.save_receipt(job_id, step_id, receipt.id)
    return receipt.id

# Bad: a new key on replay permits a second charge after a crash before save.
async def bad_charge_step(job_id: str, step_id: str, amount: int) -> str:
    receipt = await payments.charge(amount, idempotency_key=str(uuid4()))
    await store.save_receipt(job_id, step_id, receipt.id)
    return receipt.id
```

For simple multi-agent work, prefer `draft = await research(topic)` followed by `await review(draft)` with an explicit deadline/budget owner. Add graph state only when branching, human suspension, replay, or inspection is part of the contract.
