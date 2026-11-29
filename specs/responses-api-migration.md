# Legion Responses API migration

This amendment supersedes the Chat Completions wire contracts in the v1.0–v3.0 specifications. Legion uses `client.responses.create` for all OpenAI requests from this point onward, including later versions. The public `LLM`, `Message`, `LLMResponse`, `Agent`, and `Tool` entry points remain.

## Request contract

- Send validated text messages as the Responses `input` array. `system`, `user`, and plain `assistant` messages remain `{role, content}` items.
- Send function declarations as flat `{type: "function", name, description, parameters, strict: false}` objects. Local Pydantic validation remains authoritative; strict function calling is outside v3.0.
- Map an assistant tool call to a `function_call` item with `call_id`, `name`, and raw `arguments`. Map a tool reply to `function_call_output` with the matching `call_id` and string `output`.
- Preserve all model output items, including reasoning items, in the next request of the same run. Do not use `previous_response_id` or a persistent conversation. Send `store: false` for every request.
- Map Legion `max_tokens` to Responses `max_output_tokens`. Reject Chat Completions-only `max_completion_tokens`, `stop`, `seed`, and `n`. Preserve the existing constructor and per-call precedence for supported parameters.

## Response contract

- Read text from all `output_text` parts of `response.output`, in order. Read function calls from `function_call` items, preserving `call_id` and raw argument strings. Preserve the SDK response in `raw` and the output items for the next tool turn.
- Map `usage.input_tokens`, `usage.output_tokens`, and `usage.total_tokens` to Legion's `prompt_tokens`, `completion_tokens`, and `total_tokens`. Missing usage remains all zeros.
- A completed response with function calls has `finish_reason="tool_calls"`; a completed text response has `"stop"`. A refusal has `"content_filter"`. An incomplete response with reason `max_output_tokens` has `"length"`; other incomplete reasons map to `"other"` unless explicitly recognized. Failed, cancelled, malformed, or unsupported output shapes raise `LLMError` and cannot appear as successful agent results.
- Keep the existing agent request and tool-call budgets, tool preflight, exception behavior, secret handling, client ownership, and cancellation behavior.

## Acceptance

Offline tests exercise sync and async `responses.create`, exact HTTP request fields and typed output parsing through the official SDK, tool-call/output correlation, reasoning-item replay, usage and incomplete status mapping, unsupported parameters, and owned-client cleanup. The example and installed-wheel smoke check use Responses-shaped fakes. The full suite, typing, lint, formatting, build, and installed wheel must pass with no live OpenAI key. The PR-only CI trigger remains unchanged.

Reference: [OpenAI migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses) and [function calling guide](https://developers.openai.com/api/docs/guides/function-calling).
