# Code-review checklist

Use the relevant sections; mark non-applicable sections with a reason. A checked box needs evidence (code location, test, observed result, or documented contract), not confidence. Reject a change for a demonstrated defect or unjustified complexity; do not expand the task to implement every possible safeguard.

## Requirement and deletion review

- [ ] The concrete caller/trigger and observable success condition are stated.
- [ ] Existing helpers/types/extension points were checked; no parallel implementation was added.
- [ ] Each new abstraction has a current invariant, meaningful state/lifecycle, or demonstrated variation. Explain why a function/dictionary is insufficient.
- [ ] Dead code, redundant wrappers and superseded paths were removed where within scope.
- [ ] The fix changes only reproduced affected surfaces. Similar names are not evidence of a shared defect.
- [ ] Essential complexity, existing compatibility machinery, and optional product features are distinguished using [the architecture ledger](architecture.md).

## Public contract and typing

- [ ] Public imports, signatures, keyword-only options, defaults, and return/error shapes are explicit.
- [ ] Unsupported settings/capabilities fail clearly rather than being ignored.
- [ ] Public typing retains input/dependency/output relationships; changed generic APIs have caller-level type checks, including an invalid use where helpful.
- [ ] External JSON/config/persisted data is validated at a named boundary. `Any`, casts, and ignores are limited and justified.
- [ ] Optional, absent, null, partial, failed, and final outcomes have distinct semantics where they matter.
- [ ] Documentation examples match the actual behavior and do not promise stronger cancellation, ordering, or durability than implemented.

## Execution and tools

- [ ] Every autonomous loop has a finite budget/stop contract. Boundary tests verify no extra request or avoidable tool effect after exhaustion.
- [ ] HTTP retries, model corrections, tool retries, and business retries have separate owners and bounded totals.
- [ ] Tool lookup, argument validation, authorization when required, and usage admission occur before effects.
- [ ] Tool-call IDs remain correlated with results, including parallel, failed, skipped, and partial cases. Duplicate/unknown IDs/names have defined behavior.
- [ ] Result order, completion/event order, and effect order are not conflated.
- [ ] Tools with dependent or conflicting effects are sequenced. Successful preflight is not described as atomic execution.
- [ ] Multi-agent children inherit or receive an allocated deadline/budget; recursion cannot reset limits. Cancellation and partial-result policy are stated.

## State and dependency ownership

- [ ] Reusable configuration, per-run history/counters, shared caches, and persisted state have different owners.
- [ ] Repeated/concurrent runs cannot inherit another run's outputs, resume cursor, mutable defaults, or tenant data.
- [ ] Fresh run, continue, resume, and fork behavior is distinguishable and tested when supported.
- [ ] Injection uses explicit typed parameters or a justified context, not hidden global lookup.
- [ ] Each client/lock/stream has a declared creator, lifetime, close responsibility, and allowed loop/thread use. Borrowed resources stay borrowed.
- [ ] Any runtime replacement updates the complete invariant; a public field does not silently disagree with an internal precedence flag.

## Async, cancellation and limits

- [ ] No blocking I/O or unbounded CPU loop runs inline on an async path.
- [ ] Every task handle has an owner; owner exit waits for children. Failure cancels siblings if that is the contract.
- [ ] Cancellation propagates; deliberate aborts are not swallowed by error-to-text recovery.
- [ ] Tests cover cancellation while waiting for admission and after starting work; counters/permits/resources recover.
- [ ] Streams close on normal exhaustion, early break, consumer error, source error, and cancellation for the advertised public syntax.
- [ ] Partial setup failure closes resources already acquired, in reverse dependency order.
- [ ] Cleanup assumptions match the actual runtime: native asyncio cancellation, repeated cancels, and AnyIO level cancellation are not interchangeable.
- [ ] Shielding has a named purpose and bounded lifetime where required; cleanup failures and multiple child failures have defined propagation.
- [ ] Active work, admitted/waiting work, input size, and retained results each have explicit bounds or documented limits.
- [ ] Nested agents/tools cannot deadlock by waiting on their parent's held quota. Local limits are not advertised as distributed quotas.
- [ ] Thread offload does not imply thread termination; timed-out workers cannot silently race a retry of an effectful operation.

## Providers and operational failures

- [ ] Provider encoding, capability facts, client settings, and SDK exceptions remain outside the execution loop.
- [ ] Adapter tests assert actual payload/setting propagation and normalized response/error shape for changed behavior.
- [ ] Sync/async/streaming variants share semantics where promised; a shared helper preserves real differences where needed.
- [ ] Retry counts are verified against the actual SDK version; a configuration assertion alone is not labeled an observed-attempt test.
- [ ] Errors preserve useful causes and distinguish caller mistakes, model corrections, transport failures, policy aborts, and programmer bugs.
- [ ] Logs/errors avoid leaking credentials or sensitive tool payloads; error sanitization does not erase debugging identity.

## Durability, when required

- [ ] Recovery points and crash windows are enumerated: before effect, after remote commit/before save, and after save.
- [ ] Operation IDs survive retries/resume; idempotency is enforced by the effect owner, or ambiguous outcomes are reconciled.
- [ ] State writes have the required transaction/version checks; multiple writers use fencing/leases only where the deployment requires them.
- [ ] Serialization has a version/migration policy and omits live clients, locks, tasks, and credentials.
- [ ] Replay does not accidentally repeat notifications/tools or depend on nondeterministic completion order where the runtime requires deterministic replay.

## Compatibility and dependencies

- [ ] Existing caller examples and serialized fixtures still work, or an intentional break has a policy, migration and tests.
- [ ] Deprecation shims delegate to one implementation; unreleased names do not get speculative compatibility code.
- [ ] Changed dependencies earn their cost; provider/tool extras remain optional where intended.
- [ ] Declared floors/caps match used APIs and supported Python versions; development lock/overrides are not mistaken for wheel requirements.
- [ ] Relevant base/extra, minimum/latest supported install, and built-wheel checks are run when packaging changed.
- [ ] Importing the package does not unexpectedly open connections, mutate process-wide warning policy, or require unused optional SDKs.

## Verification and review report

- [ ] Deterministic boundary substitutes exercise the actual loop; concurrency tests use handshakes, not guessed sleeps.
- [ ] Tests assert lifecycle/admission/order invariants in addition to final values; they would fail for the original defect.
- [ ] Wire/cassette tests match relevant request fields, not merely URLs and returned fixtures.
- [ ] Appropriate focused tests, type checks, lint and packaging checks are recorded with results. Skipped checks are stated explicitly.
- [ ] Remaining uncertainty is described narrowly. Passing examples or static review is not a production-readiness certification.

Report: concrete findings ordered by impact, exact location, triggering condition, why it violates the contract, and the smallest correction. If no findings remain, say which boundaries were verified and which were not. Do not manufacture a refactor to make the review look substantive.
