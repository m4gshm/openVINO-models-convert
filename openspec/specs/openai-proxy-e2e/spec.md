# openai-proxy-e2e Specification

## Purpose

End-to-end smoke verification of the OpenAI proxy mode connecting to a local OpenVINO Model Server (OVMS) instance serving the same model (Qwen3.5-2B-int4-ov). Tests verify the full proxy → OVMS path: OVMS server bootstrap, proxy server bootstrap, chat completions (stream & non-stream), and FIM completions.

## Requirements

### Requirement: OVMS server starts as separate process

The e2e suite SHALL start OVMS (OpenVINO Model Server) as a separate subprocess serving a model directory on free localhost HTTP (`--rest_port`) and gRPC (`--port`) ports under the directory's name (`--model_name`), and wait until `GET /v2/health/ready` answers 200 before starting the proxy. The binary SHALL be resolved from `OVMS_BINARY`, then `PATH` (`ovms`, `ovms.exe`, `ovms_server`, `ovms_server.exe`), then a previously unpacked `bin/ovms-<version>/`, then an automatic download of the Windows release zip selected by `OVMS_VERSION` (default `2026.4.1`); where none can be resolved the suite skips.

#### Scenario: OVMS starts on free ports
- **WHEN** the e2e suite starts OVMS with a model directory
- **THEN** OVMS binds free localhost HTTP and gRPC ports and answers HTTP readiness within the startup budget (`OVMS_READY_TIMEOUT_S`, default 120 s)

#### Scenario: OVMS binary unavailable
- **WHEN** no OVMS binary can be resolved (no `OVMS_BINARY`, nothing in `PATH`, and no automatic download on this platform)
- **THEN** the e2e-proxy tests are skipped with an explanatory message rather than failing

#### Scenario: OVMS startup failure skips the suite
- **WHEN** OVMS cannot start (model missing, port conflict)
- **THEN** the e2e-proxy tests are skipped with a message that includes the OVMS log tail

### Requirement: Proxy server connects to local OVMS

The e2e suite SHALL start the agent in OpenAI proxy mode pointing at the local OVMS HTTP API (`--openai_base_url http://127.0.0.1:<ovms_http_port>/v3`) on a free local port, starting OVMS first. A placeholder API key is passed because the proxy CLI requires one; OVMS itself performs no authentication. The proxy is ready once `GET /v1/models` answers 200, within `OPENAI_PROXY_READY_TIMEOUT_S` (default 10 s).

#### Scenario: Proxy server starts and connects to OVMS
- **WHEN** the e2e suite starts the agent with `--openai_base_url` pointing at the local OVMS `/v3` endpoint
- **THEN** the proxy binds to a free localhost port and forwards requests to OVMS

#### Scenario: Proxy server ready
- **WHEN** the proxy server starts
- **THEN** it becomes ready as soon as the HTTP listener binds and `/v1/models` answers (no model loading), within the 10 s default budget

### Requirement: Non-streaming chat completions via proxy → OVMS

The proxy server SHALL answer `POST /v1/chat/completions` with `stream=false` by forwarding to the local OVMS instance. The response follows the OpenAI chat-completion contract.

#### Scenario: Single-shot chat question
- **WHEN** a client sends a chat completion with `stream=false` asking a simple question
- **THEN** the response contains exactly one choice with `role == "assistant"`, non-empty content, and `finish_reason` in `{stop, length}`

#### Scenario: Response contains expected phrase
- **WHEN** the OVMS returns a valid answer
- **THEN** the test asserts the content contains the expected phrase (e.g., "4" for "What is 2+2?")

### Requirement: Streaming chat completions via proxy → OVMS

The proxy server SHALL answer `POST /v1/chat/completions` with `stream=true` by forwarding OVMS SSE chunks. The stream ends with a chunk whose choice carries `finish_reason` (`stop` or `length`), followed by a final `data: [DONE]` frame. The suite concatenates deltas in frame order and reports whether the sentinel arrived.

#### Scenario: Streaming chat question
- **WHEN** a client sends a chat completion with `stream=true`
- **THEN** the client receives one or more `data:` SSE frames ending with a `finish_reason` frame then `data: [DONE]`, and the concatenated deltas contain the expected phrase

#### Scenario: Stream ends cleanly
- **WHEN** OVMS finishes generation
- **THEN** the terminal frame is `data: [DONE]` and the last chunk before it carries `finish_reason`

### Requirement: FIM completion via proxy → OVMS

The proxy server SHALL answer `POST /v1/completions` for a fill-in-the-middle prompt by forwarding to OVMS text completions, returning exactly one choice that contains the missing middle part of the code. Because the Qwen3.5-2B servable is a VLM that rejects `/completions`, the FIM tests SHALL use a second OVMS + proxy pair serving the text-only FIM model `models/Mellum-4b-base-int4-sym-g128-se-awq` with `<fim_prefix>`/`<fim_suffix>`/`<fim_middle>` tokens; when that model is not fetched locally the FIM tests skip with an explanatory message.

#### Scenario: FIM completion returns middle line
- **WHEN** a client sends a FIM prompt with a known missing middle line to the text-only FIM model
- **THEN** the completion text contains the missing middle line (compared whitespace-normalized) and does not leak literal `<fim_prefix>`, `<fim_suffix>` or `<fim_middle>` tokens

#### Scenario: FIM respects max_tokens
- **WHEN** a FIM request sets a small `max_tokens`
- **THEN** the response terminates with `finish_reason == length` within the request timeout

#### Scenario: FIM model unavailable
- **WHEN** the text-only FIM model is not present locally
- **THEN** the FIM tests are skipped with an explanatory message while the chat tests still run

### Requirement: Test isolation and cleanup

Each proxy e2e test session SHALL clean up after itself: terminate both the proxy and OVMS subprocesses (including their children) and release their ports. Failures or interruptions must not leave orphaned processes.

#### Scenario: Cleanup on success
- **WHEN** all tests pass
- **THEN** both the proxy and OVMS processes are terminated and no orphaned processes remain

#### Scenario: Cleanup on failure
- **WHEN** a test fails or is interrupted
- **THEN** both the proxy and OVMS processes are still terminated before the session ends
