# Proposal

## Why

Today every request over the server's lifetime is written into one folder, `logs/<model>/<run-timestamp>`: logs of different client sessions (dialogs) are mixed together, and a single dialog cannot be reconstructed. `prompt.log` holds the full repeated prompt of every request (the OpenAI protocol resends the whole history), while generated answers sit separately in `generated.log`.

## What Changes

- Client session detection by message-history prefix: an inbound request whose messages extend (share a prefix with) an already seen history belongs to that session; a new dialog opens a new session. It works for every client that resends the full history (the mechanism is universal for the stateless OpenAI protocol).
- When a session is determined, its dialog goes to a single file inside the run folder: `logs/<model>/<run-ts>/sessions/<YYYY-MM-DD_HH-MM-SS>_<session-id>.log`. The file name starts with the date-time of the session's first message. `app.log` and `http.log` are not duplicated per session — they stay in the run folder.
- The dialog file is a sequential record of the conversation: inbound messages (`-->`) and generated answers (`<--`), numbered and timestamped, with token counts. An answer header also reports generation start time, prefill duration with cached/computed tokens and speed, and generation duration, tokens and speed. Thinking is kept in a `[thinking]...[/thinking]` block; model tool calls in a `[tool_calls]...[/tool_calls]` block.
- `prompt.log` is retired: full repeated prompts are no longer written (the dialog file takes over with new messages only); inbound messages are logged incrementally — only the part of `messages` not logged before in that session.
- The separate generated-output log (`generated.log`/`out.log`) is retired: generated text goes to the run-folder `app.log`.
- When no session can be determined, logging stays exactly as before (shared run folder, existing files).

## Capabilities

### New Capabilities
- `session-logging`: client session detection from the message history and routing of the request's dialog into a per-session log file, with a fallback to the current behavior.

### Modified Capabilities

(none)

## Impact

- `agent/openai/session_registry.py` (new): session registry, prefix matching, incremental dialog writing, header formatting.
- `agent/openai/engine_rest_common.py` — the request entry point where the message history is available: session resolution, token-counter wiring, answer/timing capture.
- `agent/ollama/ollama_handlers.py` — the same session resolution and capture for the Ollama endpoints.
- `agent/openai/engine_rest_vlm.py` — prefix-cache metrics passed through a per-request stats dict.
- `agent/common/log.py` — static `dictConfig`; the prompt and generated-output files are removed.
- Tests: `agent/openai/session_registry_test.py`, `agent/common/log_test.py`.
