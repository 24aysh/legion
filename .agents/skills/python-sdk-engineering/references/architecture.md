# Architecture decisions for a smaller SDK

Read this before adopting an upstream subsystem. The classifications below are design judgments derived from the pinned [evidence](evidence.md), not claims that a subsystem is unnecessary for its original project.

## Separate responsibilities before creating packages

The minimum useful flow is: application-owned dependencies → run-local history and budget → normalized model request → validated tool call → tool result → next request or final answer. An adapter translates the provider wire protocol. The caller owns any client it passes in. Functions can express these boundaries within one module; directories and base classes are optional.

Pydantic AI's architecture guide separates Agent, graph, tools, messages, models, providers, profiles, capabilities, and durable integrations [P02]. This is a useful ownership map, not a required package count. CrewAI recommends application-level Flow orchestration around focused crews and explicit state [C02]; extract the distinction between business control flow and autonomous reasoning, not a universal “every app needs a Flow” rule.

## Complexity ledger

| Mechanism | Classification | Decision for a smaller SDK |
|---|---|---|
| Termination budgets; argument validation; tool-call/result correlation | Essential once tools run | Implement before adding parallelism. Count attempts and effects explicitly. |
| Per-run state separate from reusable configuration | Essential for reuse/concurrency | Construct fresh run state; do not deep-copy an entire framework to reset it. CrewAI's copy regression is concrete evidence [H03]. |
| Async resource scope; cancel-and-wait ownership | Essential once resources/tasks exist | Use context managers and structured task groups. Do not rely on finalizers. |
| Normalized model messages and adapter boundary | Essential for multiple providers or replay | Support the actual contract; reject unsupported capabilities. With one provider, a private translation function can suffice. |
| Pydantic AI graph nodes, capability hooks, toolset wrappers | Feature-dependent | Earn them through required inspection, multiple compositions, lifecycle semantics, or durable integration. Start with a loop and a mapping. |
| CrewAI Flow metaclass, decorators, state routing, planner/todo machinery | Product-dependent | Useful for a workflow authoring product. Unnecessary for a fixed research → review pipeline. |
| Provider/client/profile separation into three hierarchies | Scale-dependent | A single adapter can own translation and a borrowed client initially. Separate facts and transport when independent reuse appears. |
| Sync streaming bridge preserving task and loop identity | Essential *if promised*, otherwise avoidable | Pydantic AI's revision [H01] shows the cost. Async-only streaming is an honest smaller contract. |
| Controller cancellation arbitration and AnyIO/asyncio interoperability | Required by those cancellation promises | A Python 3.11+ asyncio-only SDK can use ordinary task cancellation. Do not transplant issuance counters without offering the same semantics. |
| Legacy import aliases and properties | Historical compatibility | Keep only aliases for names your SDK actually released. CrewAI's executor shim [C13] is not starter code. |
| Legacy persisted-message deserialization | Data compatibility | Removing an old constructor does not permit deleting the decoder for stored histories [P02, P20]. Decide a data migration policy. |
| Late-bound persistence plus definition/instance precedence | Existing feature interactions | CrewAI's `install_persistence` [H04] fixes a real invariant. A new SDK can start with one constructor-injected store and avoid two authorities. |
| Registries populated during subclass creation; automatic call wrapping | Extension/discovery policy | CrewAI uses these [C09, C16]. Prefer direct registration/composition unless serialized plugin discovery or uniform wrapping across released subclasses requires them. |
| Broad default dependencies and workspace overrides | Product packaging/maintenance burden | Use extras for integrations. Do not copy CLI, vector stores, document processing, or upstream security pin lists into a small runtime [P21, C14]. |
| Global warning monkey-patching | Cross-process side effect to avoid | CrewAI's import performs this [C04]. A small SDK should warn at its own compatibility boundary; do not change unrelated libraries' diagnostics. |

“Historical” is not synonymous with “bad.” Removing compatibility code without a migration breaks users. Conversely, copying it into a new library creates costs without users to protect. Do not attribute motive from file size or a commit title alone.

## Requirement gates

- **New abstraction:** name the invariant or existing variation it represents, who uses it, and the deletion it enables. If none is concrete, inline or omit it.
- **Parallel agents:** identify independent work, shared resources, result ordering, failure policy, and maximum active/pending work. Concurrent mutation of shared chat history is not a coordination strategy.
- **Persistence:** name the recovery point and crash window. Resume, retry, fork, and a fresh run must be distinct operations. Add serialization versioning when data will outlive the process.
- **Distributed execution:** local task groups and semaphores do not provide fleet-wide quotas, leases, or transactions. Add those only for an actual multi-process requirement; specify expiry, fencing, idempotency, and recovery then.
- **New public method:** show the shortest caller example and the old caller behavior. A defaulted argument can still break behavior if its default changes what old callers observe.

## Conflicting guidance requires judgment

Pydantic AI discourages single-use helpers except for specific complexity/dispatch cases [P01]; extracting one can still improve a small SDK when it names a cohesive invariant or keeps cleanup legible. It also sets high coverage expectations and prioritizes recorded provider paths [P17]. Extract meaningful behavioral confidence, not a universal coverage percentage or mandatory live calls for a pure function.

CrewAI's guide calls `kickoff_async` asynchronous, while its source offloads synchronous execution to a thread; `akickoff` is a separate native async path [C07]. Source-level cancellation behavior matters more than a method name. Pydantic AI's instructions favor narrow reproduced fixes [P01]; do not turn a single provider's defect into a shared-engine redesign.
