# Tasks

## 1. Session registry and detection

- [x] 1.1 Create `agent/openai/session_registry.py`: message canonicalization to a sha256 fingerprint (role + content/tool_calls/media), cumulative prefix hashes, session registry with `logged_count`, session name `<ts>_<id8>`, LRU limit (`MAX_SESSIONS = 50`).
- [x] 1.2 `resolve(messages) -> tuple[Session, bool] | None`: prefix matching over the registry, a new session when nothing matches, `None` for empty histories.
- [x] 1.3 Tests in `session_registry_test.py`: dialog continuation, new dialog, divergent history, empty messages, LRU eviction.

## 2. Log routing and dialog format

- [x] 2.1 Keep `dictConfig` static: the session dialog is written by code (`log_new_messages`, `log_answer`), not by a logging handler. The per-session `app.log`/`http.log` copies were dropped as duplication — those stay in the run folder.
- [x] 2.2 Update `logging_config`: remove `file_prompt` and the `agent.inference.prompt` logger; no separate generated-output file handler (generated text goes to `app.log`).
- [x] 2.3 Dialog headers: `-->` inbound with message number, time and token count (plus `call_id` for tool messages); `<--` outbound with generation start time, prefill duration/tokens/cached/computed speed, generation duration/tokens/speed and the total token count.
- [x] 2.4 Keep thinking (`[thinking]...[/thinking]`) and model tool calls (`[tool_calls]...[/tool_calls]`) in the dialog.
- [x] 2.5 Tests in `log_test.py`: no prompt or generated files configured, filter wiring; `session_registry_test.py`: header shape, token counts, timings, estimated cache marker, tool calls.

## 3. Request integration

- [x] 3.1 In `engine_rest_common.chat()` (the chat request entry point): resolve the session, log the decision (new/continued/undefined) to app.log.
- [x] 3.2 Dialog writing: append only the new messages (`logged_count`) after resolution, then the generated answer once generation finishes (streaming: in the `finally` of `recorded_chunks`).
- [x] 3.3 Capture timings, tokens and the cached prefix: `recorded_chunks` measures prefill/generation, reads `usage`, and estimates the cache hit when the pipeline reports no metric.
- [x] 3.4 Remove the remaining calls of the old prompt logger (grep for `agent.inference.prompt` / `prompt.log`).
- [x] 3.5 Integration tests: two consecutive requests of one session give one file whose dialog holds the new messages plus the answer without duplicating the history; an undetermined session creates no session file.

## 4. Verification

- [x] 4.1 `task lint`, `task typecheck`, full `task test`.
- [x] 4.2 Live run with opencode: the session is detected, the `sessions/<ts>_<id>` file is created, the dialog reconstructs the conversation; fallback cases (curl without history, `/v1/completions`) log as before.
- [x] 4.3 Live run confirms the answer header carries prefill/generation timings and the cached-token share.
- [x] 4.4 Risk probe: history trimming, branching, concurrent same-session requests, eviction, interrupted generation; findings recorded in `design.md`.
