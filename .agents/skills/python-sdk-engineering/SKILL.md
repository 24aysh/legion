---
name: python-sdk-engineering
description: Design, implement, simplify, or review Python SDKs and agent runtimes using evidence-backed engineering judgment. Use for public APIs, execution loops, tools, providers, state, async lifecycles, compatibility, and testing; especially production-oriented multi-agent libraries.
---

# Python SDK engineering

Produce the simplest correct implementation that remains maintainable under demonstrated requirements. Treat APIs, types, failure semantics, and resource ownership as part of the product. This skill derives judgment from pinned Pydantic AI and CrewAI source and history; neither repository is a template to copy.

## Working method

1. Read the target project's instructions, public API, dependency configuration, relevant implementation, and behavioral tests. Find existing functionality before adding any. For a defect, reproduce the exact trigger before widening the fix.
2. State the observable contract: inputs, outputs, errors, ordering, budgets, state owner, resource owner, and cancellation behavior. Separate current requirements from possible future needs.
3. Sketch the smallest change. Prefer deletion, ordinary functions, typed data, and explicit composition. A class must own meaningful state, enforce an invariant, manage a lifetime, or supply real polymorphic behavior. A dataclass carrying domain state qualifies.
4. Justify each new factory, manager, registry, protocol, middleware layer, or extension point with a concrete caller and requirement. A second similar implementation is evidence to investigate, not an automatic mandate for a hierarchy. Do not create speculative features.
5. Keep provider translation outside execution control flow. Give each run its own mutable state; inject dependencies explicitly. Name the scope that closes every resource and waits for every child task.
6. Implement and run focused behavioral checks. For async work, verify cancellation, cleanup, failure, and ordering—not only returned values. Validate public typing and relevant installation/compatibility boundaries when changed.
7. Review with [the checklist](references/review-checklist.md). Report what changed, evidence checked, checks actually run, and remaining limits. Never call code production-ready merely because it is short, typed, or passes unit tests.

## Read only the relevant references

| Work | Reference |
|---|---|
| Python idioms, abstraction cost, composition, public APIs, types | [Design: rules 1–5](references/design.md) |
| Agent loops, dependency injection, tools, providers, state | [Execution: rules 6–10](references/execution.md) |
| Async, cancellation, resource cleanup, concurrency, errors | [Concurrency: rules 11–14](references/concurrency.md) |
| Extension points, deterministic tests, compatibility, dependencies, durable multi-agent work | [Evolution: rules 15–19](references/evolution.md) |
| Deciding what complexity to keep or omit | [Architecture decisions](references/architecture.md) |
| Reviewing suspicious designs | [Anti-pattern catalog](references/anti-patterns.md) |
| Auditing a claim or understanding a regression | [Source and history evidence](references/evidence.md) |
| A runnable, deliberately limited implementation | [Example contracts and commands](examples/CONTRACTS.md), [runtime](examples/runtime.py), [tests](examples/test_runtime.py) |

Every numbered rule supplies repository evidence, reasoning, application boundaries, and an original good/bad example. Evidence links pin exact commits; a snapshot anchor proves presence, not authorship or correctness. Historical fixes are labeled separately. Apply the extracted judgment to the target SDK's requirements, not the upstream project's release process or entire feature surface.

## Default design decisions

- Keep the public surface small; leave implementation details private. Preserve defaults and serialized contracts deliberately.
- Start with a bounded async loop and explicit callables. Add graphs only for required branching, suspension, inspection, or replay.
- Validate untrusted inputs once at their boundary; preserve types internally. Do not hide defects with `Any`, broad catches, or success-shaped error strings.
- Bound active work **and** admitted work. A semaphore inside one task per input does not bound task allocation. Do not hold a parent permit while awaiting children needing the same permit.
- Cancellation is control flow. Cancel and await owned tasks; close streams even when the consumer stops early. A timeout on a thread does not stop its side effects.
- Keep request retries, model correction, and business retries distinct. Assign one owner and a finite budget to each. Persistence alone does not make external effects exactly-once.
- Add only the checks warranted by the change, but do not trade correctness, clarity, or reliable cleanup for fewer lines.
