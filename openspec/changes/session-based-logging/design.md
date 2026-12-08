# Design

## Session detection

The OpenAI protocol is stateless: every request repeats the whole dialog history. A session is a chain of requests where each next history extends the previous one.

- **Session registry** (`agent/openai/session_registry.py`): `OrderedDict` of active sessions; each keeps the canonical list of message fingerprints. Upper limit `MAX_SESSIONS = 50`, oldest evicted (LRU) as protection against memory growth on long runs. Access is under `threading.Lock`: resolution happens in the request thread, log writing in the inference thread.
- **Message fingerprint**: sha256 of `message.model_dump_json(exclude_none=True)` — role, content (including media parts), tool_calls and tool_call_id as they came. Base64 media is hashed by its own content (deterministic).
- **Prefix matching**: each session stores cumulative hashes of its history prefixes (hash of messages 0..k). An inbound request computes the cumulative hashes of its own history and looks for a session whose hash chain is a prefix of the incoming one. A match means the same session; a new history opens a new session. Cost is O(request messages).
- **Empty history**: `resolve()` returns `None` — no session, the request is logged as before.
- **Client filter**: none needed. The mechanism is universal (it relies only on the stateless OpenAI protocol) and applies to every chat request with a non-empty history. opencode passes no session id, neither in headers (`x_request_id=None`) nor in the body — prefix matching remains the only way.

## Dialog file

- **One file per session**: `logs/<model>/<run-ts>/sessions/<YYYY-MM-DD_HH-MM-SS>_<id8>.log`. `<id8>` is the first 8 characters of the hash of the last (first in the session) message. The date-time is the moment of the session's first request.
- **No folder and no duplication of other logs**: `app.log`/`http.log` stay in the run folder only. A per-session folder holding copies of the same logs was rejected — duplication with no benefit for reading the dialog.
- **Written by code, not by a logging handler**: `session_registry.log_new_messages()` and `log_answer()` append to the file directly (append, UTF-8). That is why `dictConfig` stayed static per server start — no `SessionDispatchHandler`, no `contextvars`, no per-session handlers.
- **Incremental**: the registry keeps `logged_count`; a request appends only `messages[logged_count:]`. A history diverging from the recorded prefix is excluded by session detection itself.

## Record format

Directional headers, as in the http log (`-->` inbound, `<--` outbound):

```
=== --> INCOMING: user #3 (123 tokens, 2026-11-29 01:28:37) ===
message text

=== <-- OUTGOING: assistant (generated) (2026-11-29 01:29:16, prefill 3.3 s (13525 tokens, 13000 cached, computed 525 @ 159.1 tok/s), generation 5.1 s (177 tokens, 34.5 tok/s), 177 tokens) ===
[thinking]
...
[/thinking]
answer text
```

- **Message number** is sequential over the dialog; **inbound tokens** come from the model tokenizer over the text (the counter is wired through `set_token_counter`); tool messages carry `(call_id)`, tool_calls are serialized as JSON `name`/`arguments`.
- **Thinking** goes into the file in a `[thinking]...[/thinking]` block before the answer; without it the dialog cannot be reconstructed.
- **Model tool calls** go in a `[tool_calls]...[/tool_calls]` block after the text — the same JSON `name`/`arguments` as for inbound messages. In the OpenAI protocol arguments are always a string (JSON), so binary data cannot appear here; base64 inside arguments is ordinary text and is written as is. Neither `content` nor `arguments` is truncated: a shortened call would misrepresent what the model generated.
- **Timings**: `prefill` runs from the start of stream iteration to the first chunk; `generation` from the first chunk to the end. Both are measured in `recorded_chunks`, which wraps the chat stream (for both the OpenAI and the Ollama endpoint).
- **Answer tokens** come from `usage.completion_tokens` of the final chunk, with the tokenizer as fallback.

## Prefix cache

- **Pipeline metric** (OpenVINO 2027+): `PerfMetrics.get_num_prefix_cache_hit_tokens()` is read by the VLM engine behind a `getattr` guard and stored in `stats["cached_tokens"]`.
- **Fallback for openvino_genai <= 2026.4.x** (no metric): the session remembers `last_prompt_tokens`; `cached = min(previous_prompt, current_prompt)`, `cached_estimated = True`. A session only grows by extending its history, so the previous prompt is the cached prefix; `min` guards against overstating on a truncated history.
- **Prefill speed** is computed over actually computed tokens only (`prompt - cached`), otherwise the figure is off by an order of magnitude.
- **The estimate is marked `~`** in the dialog file header; the usage chunk (`prompt_tokens_details.cached_tokens`) carries both the pipeline metric and the estimate — clients (opencode) read cached from that field.

## What was retired

- **`prompt.log`** — the dialog file took over the inbound messages; the `agent.inference.prompt` logger is gone.
- **`generated.log` / `out.log`** — a separate generated-output file is not needed: the text is visible in `app.log` (the `agent.inference.generated` logger propagates to root).
- **Per-session `app.log`/`http.log`** — see "Dialog file".

## Risks / decisions

Verified with a probe run (2026-11-29), not by reading code alone.

- **Clients that trim history** (sliding window, opencode compact): a trimmed history stops extending the recorded one, so a new session opens. Confirmed: an extra file, no logs lost.
- **Branching histories** (retry/regenerate, editing an older message): **the branch does not open a new session, it lands in the parent one** — a session keeps its chain only up to the first request, so a history that diverged after the common prefix still "extends" it. Consequence: `logged_count` already points past the divergence, and the diverged message never reaches the file (`log_new_messages` takes an empty slice). Confirmed: the dialog loses the branch. Fixed by updating `session.chain` to each continuation's history; not fixed yet.
- **Concurrent requests of one session** (parallel chat + title from a client): `logged_count` is read and written without a lock, so two concurrent requests with the same history may write it twice. Answer records are atomic at message level (one `write`); no text interleaving occurred in an 8-thread probe; answer order equals generation completion order.
- **Server restart** means all sessions are new; old files stay readable, no fallback needed.
- **Eviction by limit** (`MAX_SESSIONS = 50`): LRU eviction does not distinguish an idle session from a live one, so on a long run with >50 clients a dialog continuation may open a new file while the old one is orphaned. Confirmed with `max_sessions=1`.
- **Interrupted generation** (client disconnected before the final usage chunk): the answer is still written with timings (start time, prefill and generation are computed) but without tokens — `usage` never arrived, the tokenizer fallback applies. If not a single chunk arrived, there is no record at all.
- **Missing tokenizer** (proxy mode, where `tokenizer` is not wired): previously, with no `usage`, the header printed the literal `None tokens` — fixed, the token-count part is now omitted.
- **Cache estimate on openvino_genai <= 2026.4.x** is exactly that, an estimate: `cached = min(previous prompt, current)`. If the pipeline's prefix cache is small or evicted, more tokens are actually computed, so the estimate overstates cached and understates prefill time. The dialog file marks it `~`, but `usage.prompt_tokens_details.cached_tokens` reaches the client unmarked.
- **Assistant turn duplication**: the generated answer is written as `<--`, and in the next request the same turn arrives in the history and is written as `--> INCOMING: assistant`. This is deliberate (the `-->` record shows what the client actually sent, tool_calls included), but the file is roughly twice as long.
