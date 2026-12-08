# e2e-tests Specification

## Purpose

End-to-end smoke verification of the OpenAI-compatible agent server with a real OpenVINO model: fetch the model, start the server, and confirm that chat completions (streaming and non-streaming) and FIM text completions return contract-correct answers.

## Requirements

### Requirement: Model fetch into models directory
The e2e suite SHALL ensure the reference model `OpenVINO/Qwen3.5-2B-int4-ov` from Hugging Face is present in the local `models/Qwen3.5-2B-int4-ov` directory before any e2e test runs. Fetching MUST be idempotent: a complete local copy (the OpenVINO language-model IR files plus `config.json`) is reused and no download is repeated. The fetch MUST use `huggingface_hub` when it is installed and otherwise fall back to the `hf`/`huggingface-cli` executable. A fetch failure, a missing model, or `OPENVINO_E2E_SKIP_FETCH=1` SHALL cause the e2e suite to be skipped with an explanatory message rather than fail unrelated tests.

#### Scenario: Model already present
- **WHEN** the e2e suite starts and `models/Qwen3.5-2B-int4-ov` already contains a complete OpenVINO model copy
- **THEN** no network fetch runs and the tests proceed

#### Scenario: Model missing
- **WHEN** the e2e suite starts and the model directory is absent or incomplete
- **THEN** the model is downloaded from `OpenVINO/Qwen3.5-2B-int4-ov` into `models/`, and the tests proceed once the download finishes

#### Scenario: Fetch impossible
- **WHEN** the model cannot be fetched (no network, HF unreachable, neither `huggingface_hub` nor the CLI available)
- **THEN** the e2e tests are skipped, not failed, with a message naming the missing model

#### Scenario: Fetch disabled
- **WHEN** `OPENVINO_E2E_SKIP_FETCH=1` is set and no complete local copy exists
- **THEN** the e2e tests are skipped without touching the network

### Requirement: Server starts on the fetched model
The e2e suite SHALL start the agent server in OpenVINO mode serving the fetched model on a free localhost port and wait until `GET /v1/models` answers 200 before sending any test request. The suite MUST NOT modify server startup behavior: it launches `agent.py` with the model directory, the configured device (default `GPU`, overridable by `OPENVINO_E2E_DEVICE`), the chosen port and the typecheck skip. Server output SHALL be captured in `logs/e2e-<port>.log`.

#### Scenario: Server ready
- **WHEN** the server subprocess is started with the fetched model directory and `GET /v1/models` answers 200
- **THEN** subsequent e2e requests are sent to `http://127.0.0.1:<port>` endpoints

#### Scenario: Server fails to start
- **WHEN** the server exits or does not answer within the startup budget (`OPENVINO_E2E_READY_TIMEOUT_S`, default 300 s)
- **THEN** the e2e test fails with the tail of the captured server log included in the error

### Requirement: Non-streaming chat completions contract
The server serving the real model SHALL answer `POST /v1/chat/completions` with `stream=false` with a single JSON OpenAI chat-completion response having exactly one choice with an assistant message carrying non-empty text, `finish_reason` `stop` (or `length` when `max_tokens` is exhausted), and a `model` value starting with the served model family (`Qwen3.5-2B`).

#### Scenario: Single-shot chat question
- **WHEN** a client sends a chat completion with `stream=false` asking a question whose expected answer phrase is known
- **THEN** the response contains exactly one choice whose message role is `assistant`, whose content contains the expected phrase, and whose finish reason is `stop` or `length`

### Requirement: Streaming chat completions contract
The server SHALL answer `POST /v1/chat/completions` with `stream=true` by streaming Server-Sent Events: frames with `data: ` objects carrying content deltas and a terminal chunk whose choice has `finish_reason` set (`stop` or `length`), followed by a final `data: [DONE]` frame. The suite's parser MUST concatenate deltas in frame order, stop at `data: [DONE]` and report whether the sentinel arrived, and skip chunks without choices (usage/heartbeat frames).

#### Scenario: Streaming chat question
- **WHEN** a client sends a chat completion with `stream=true`
- **THEN** the client receives one or more `data:` SSE frames ending with a `finish_reason` frame followed by `data: [DONE]`, and the concatenated deltas contain the expected phrase

#### Scenario: Truncated stream is distinguishable
- **WHEN** the stream ends before a `data: [DONE]` frame arrives
- **THEN** the parser reports the accumulated deltas and finish reason but marks the stream as not done

### Requirement: FIM completion via v1/completions
The server SHALL answer `POST /v1/completions` for a fill-in-the-middle prompt built from Qwen3.5 FIM special tokens (`<|fim_prefix|>` + prefix code + `<|fim_suffix|>` + suffix code + `<|fim_middle|>`) with exactly one completion choice that contains the missing middle part of the code, without echoing the FIM control tokens as literal separator text.

#### Scenario: Fill-in-the-middle known code snippet
- **WHEN** a client sends a completion request whose prompt contains a code prefix, a known missing single line (e.g. a function return or assignment line), and a code suffix
- **THEN** the completion text contains the missing middle line (compared whitespace-normalized) and does not contain literal `<|fim_prefix|>`, `<|fim_suffix|>` or `<|fim_middle|>` markers

#### Scenario: FIM request bound by max_tokens
- **WHEN** a FIM completion request sets a small `max_tokens`
- **THEN** the response terminates with `finish_reason` `length` within the request timeout

### Requirement: Result comparison against expectation
Each e2e request SHALL compare the received result against a defined expected value and assert on it; a phrase-assertion failure MUST include the actual assistant text / completion text and the expected phrase in the error report so the failure is diagnosable from the pytest output alone.

#### Scenario: Mismatch is reported
- **WHEN** the model's answer does not contain the expected phrase
- **THEN** the test fails with a message showing both the expected phrase and the full actual output

### Requirement: Preparation and cleanup are transparent
The e2e suite SHALL shut down the server it started after tests finish, terminating the process and its children even when a test fails or the run is interrupted. Preparation stages (model fetch, server startup) and server output SHALL be written to `logs/e2e-<port>.log`, and a failed preparation SHALL carry the tail of that log in its error.

#### Scenario: Suite completes
- **WHEN** all e2e tests finish (pass, skip, or fail)
- **THEN** the server process and its children are terminated and none of the suite's processes remain

#### Scenario: Suite fails midway
- **WHEN** one test fails or the suite is interrupted
- **THEN** the server process is still shut down before the session ends

#### Scenario: Preparation failure is diagnosable
- **WHEN** the server cannot start
- **THEN** the raised error includes the tail of the captured server log
