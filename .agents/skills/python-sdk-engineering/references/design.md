# Design principles

Each evidence link resolves to exact commit, file, symbol, and source line in [the evidence catalog](evidence.md). Snippets are original design contrasts, not copied upstream code. Unless marked runnable, they are contextual fragments; names supplied by the surrounding application are intentional.

## 1. Idiomatic, concise Python: express the operation directly

**Rule.** Use comprehensions, ordinary iteration, standard context managers, and small named functions where they express the contract clearly. Reuse existing conversions. Concision must preserve information and readable failure behavior.

**Evidence.** Pydantic AI's contribution and idiom guidance [P01](evidence.md#p01) favors modern Python, removal of dead code, and checking existing utilities. CrewAI's instructions [C01](evidence.md#c01) and `message_content_text` [C03](evidence.md#c03) address a concrete semantic failure: stringifying multimodal message collections produces Python representation text rather than useful content.

**Why it works.** Readers can follow data transformations without discovering a custom vocabulary. A shared renderer prevents subtly different handling across prompt, logging, and memory paths. The resulting text is still a projection, not a lossless serialization.

**Apply when.** Transforming known internal types or extracting a documented view of validated data. Extract a helper when it names a cohesive operation or prevents real duplication.

**Do not apply when.** A dense comprehension hides side effects, exceptions, or ordering. Do not flatten structured tool calls/images merely to reduce types; preserve their structured representation for provider replay.

**Good / anti-pattern.** Here `parts` is already validated to `list[str | bytes]`; binary parts are deliberately excluded from a text preview.

```python
def text_preview(parts: list[str | bytes]) -> str:
    return " ".join(part for part in parts if isinstance(part, str))

# Bad: a repr is neither a text preview nor a replayable wire encoding.
def bad_preview(parts: list[str | bytes]) -> str:
    return str(parts)
```

## 2. Minimal abstractions: require an invariant, state, or variation

**Rule.** Delete pass-through layers. Use a function for stateless behavior; use a class when its state or behavior gives callers a meaningful guarantee. Do not create a manager/factory/protocol because the feature sounds architectural.

**Evidence.** Pydantic AI's API guidance prefers module functions when no instance state is needed [P01](evidence.md#p01). CrewAI's `install_persistence` updates two coupled fields [C11](evidence.md#c11), with history and store-routing tests [H04](evidence.md#h04). This five-line method earns its existence through an invariant; its historical two-source configuration model need not be copied.

**Why it works.** Every layer has a reviewable reason. Meaningful encapsulation prevents partially updated state, whereas empty wrappers multiply navigation and extension obligations.

**Apply when.** Removing wrappers, choosing function versus class, or consolidating a multi-field transition.

**Do not apply when.** Deleting the abstraction would expose a transaction, invalidate coupled state, lose a resource scope, or break a released import. Data-only classes with meaningful domain fields are not “empty classes.”

**Good / anti-pattern.** A deterministic formatting operation requires no object lifetime.

```python
def format_label(namespace: str, name: str) -> str:
    return f"{namespace}/{name}"

# Bad: no state, invariant, or alternate implementation is served by this layer.
class LabelManager:
    def format_label(self, namespace: str, name: str) -> str:
        return f"{namespace}/{name}"
```

## 3. Composable architecture: compose at stable boundaries

**Rule.** Keep orchestration independent of provider translation and domain tools. Compose typed operations; reject conflicts explicitly. Share algorithms only when semantics and ownership match, not merely when syntax looks similar.

**Evidence.** Pydantic AI's ownership map [P02](evidence.md#p02) separates these responsibilities; `CombinedToolset` [P04](evidence.md#p04) preserves source ownership, detects name collisions, and scopes resources. CrewAI's guide [C02](evidence.md#c02) advocates focused crews with explicit state transfer. These support composition, not mandatory graph or toolset hierarchies.

**Why it works.** New adapters and tools reuse execution semantics without branching the loop. Visible conflict checks prevent a later integration from silently replacing an existing tool.

**Apply when.** Combining independently useful tools or stages, or isolating a real integration boundary.

**Do not apply when.** A fixed two-step function gains no benefit from nodes, middleware chains, registries, or plugin discovery. Do not merge operations with incompatible retry/transaction semantics into one helper.

**Good / anti-pattern.** A dictionary is sufficient for an already-typed tool mapping; the `Tool` alias is defined in the runnable example.

```python
def merge_tools(left: dict[str, Tool], right: dict[str, Tool]) -> dict[str, Tool]:
    conflicts = left.keys() & right.keys()
    if conflicts:
        raise ValueError(f"Duplicate tools: {sorted(conflicts)!r}")
    return left | right

# Bad: accidental overwrite changes what an existing tool name executes.
def bad_merge(left: dict[str, Tool], right: dict[str, Tool]) -> dict[str, Tool]:
    return left | right
```

## 4. Public API design: commit to observable semantics, sparingly

**Rule.** Export the operations users need; make tuning options keyword-only, defaults deliberate, and implementation names private. Document errors and lifecycle as carefully as parameters. Avoid pass-through `**kwargs` that silently accept unsupported settings.

**Evidence.** Pydantic AI's typed `run` API [P05](evidence.md#p05) and API guidance [P01](evidence.md#p01) show deliberate signatures and exports. CrewAI's executor shim [C13](evidence.md#c13) and persistence setter [C11](evidence.md#c11) show why names and state-changing methods become contracts. Its process-wide warning replacement [C04](evidence.md#c04) is a caution: importing a library should not silently change unrelated diagnostics.

**Why it works.** A small explicit API is easier to type, document, test, and evolve. Keyword-only options reduce positional ambiguity; they do not excuse changing old defaults.

**Apply when.** Introducing a new SDK entry point or changing a released signature. Check existing import paths, return shapes, exception classes, and omitted-option behavior.

**Do not apply when.** Removing a released convenience API just to shrink `__all__`. Also avoid freezing every private helper into a public customization point.

**Good / anti-pattern.** `run` below is the async operation exported by the example.

```python
async def summarize(prompt: str, *, max_requests: int = 8) -> str:
    result = await run(prompt, model=model, tools={}, max_requests=max_requests)
    return result.answer

# Bad: misspelled options silently get the default; callers cannot infer the API.
async def bad_summarize(prompt, **options):
    result = await run(prompt, model=model, tools={},
                       max_requests=options.get("max_requests", 8))
    return result.answer
```

## 5. Type safety: preserve relationships; validate at trust boundaries

**Rule.** Use types that preserve dependency/output relationships and make invalid states difficult to express. Validate external JSON once with an appropriate schema, then use typed values. Static hints alone do not validate provider output; `cast` does not convert it.

**Evidence.** Pydantic AI's `Agent[Deps, Output]` caller tests use `assert_type` and intentional negative checks [P06](evidence.md#p06); `RunContext` carries typed dependencies [P09](evidence.md#p09). CrewAI validates tool arguments with a schema [C06](evidence.md#c06) and uses validated executor state [C05](evidence.md#c05). Its remaining `Any` fields show that using Pydantic does not automatically make a whole framework statically safe.

**Why it works.** Type information travels through the API instead of being rediscovered by each caller. Runtime validation prevents external data from violating assumptions used by the typed interior.

**Apply when.** Data crosses provider, tool, persistence, or user configuration boundaries; generics connect a supplied dependency/output type to callbacks/results.

**Do not apply when.** A new protocol or generic adds no real relationship. Do not require Pydantic for every private local tuple, or repeatedly revalidate already-validated internal objects. Unknown third-party wire fields can legitimately remain opaque at the adapter edge.

**Good / anti-pattern.** This illustrative snippet requires Pydantic v2; it is not part of the dependency-free executable example.

```python
from pydantic import BaseModel, ConfigDict, Field

class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1)
    limit: int = Field(ge=1, le=20)

def decode_search(raw: str) -> SearchArgs:
    return SearchArgs.model_validate_json(raw)

# Bad: a type assertion gives untrusted JSON no validation or conversion.
def bad_decode_search(raw: str) -> SearchArgs:
    from json import loads
    from typing import cast
    return cast(SearchArgs, loads(raw))
```
