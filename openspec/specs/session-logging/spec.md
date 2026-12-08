# session-logging Specification

## Purpose

Group server logs by client session: every record belonging to one client dialog lands in a single dialog log file, so the conversation can be reconstructed and read end to end.

## Requirements

### Requirement: Client session detection
The system SHALL determine the client session of an inbound chat request from its message history: a request whose messages share a prefix with the already seen history of a known session MUST belong to that session. A request whose history matches no known session MUST open a new session. Detection applies to every chat request with a non-empty message history, regardless of client.

#### Scenario: Continuing a dialog
- **WHEN** a request's message history extends the history of a known session
- **THEN** the request belongs to that session

#### Scenario: New dialog
- **WHEN** a request's history shares no prefix with any known session
- **THEN** a new session is opened

### Requirement: Session log file
When a session is determined, it keeps a single dialog log at `logs/<model>/<run-timestamp>/sessions/<YYYY-MM-DD_HH-MM-SS>_<session-id>.log`, where the date-time is the moment of the session's first message. The rest of the request logs (http log, application log) still go to the shared files of the run folder. When no session is determined, logs MUST go to the run folder as before.

#### Scenario: First message of a session
- **WHEN** a new session is opened for a request
- **THEN** a session file is created whose name starts with that (first) request's date and time

#### Scenario: Dialog is written to the session file
- **WHEN** a request belongs to a determined session
- **THEN** its inbound messages and the generated answer are appended to that session file

#### Scenario: Run logs are not duplicated into the session
- **WHEN** a request belongs to a determined session
- **THEN** its http log and application log are written only to the shared run-folder files, not to the session file

### Requirement: Single dialog log
For every determined session the system MUST keep a single sequential dialog log containing inbound messages and generated answers in the order they appeared. The old part of the history repeated by every request MUST be logged only once: when handling a request, only messages not yet in the log are appended.

#### Scenario: Incremental inbound writing
- **WHEN** a request's history contains messages already written to the session log
- **THEN** only the new (not yet written) messages are appended

#### Scenario: Answer lands in the dialog
- **WHEN** answer generation for a session request completes
- **THEN** the generated text is appended to the session log after the inbound messages

#### Scenario: Model reasoning lands in the dialog
- **WHEN** the model produced reasoning content along with the answer
- **THEN** the reasoning is appended to the session log in a `[thinking]...[/thinking]` block before the answer text

#### Scenario: Model tool call lands in the dialog
- **WHEN** the model ended its turn with a tool call
- **THEN** the call's name and arguments are appended to the session log in a `[tool_calls]...[/tool_calls]` block

### Requirement: Dialog record format
Every record in the session log MUST start with a directional header that tells inbound from outbound, like the http log: inbound messages are marked `-->`, generated answers `<--`. An inbound header MUST contain the message number within the dialog, the moment it was recorded and the message's token count; tool messages MUST also show the tool call id. A generated answer's header MUST contain the generation start time, the prefill duration and volume (including the share of tokens served from the prefix cache and the speed computed over actually computed tokens), the generation duration and volume with its speed, and the total number of generated tokens.

#### Scenario: Inbound message header
- **WHEN** an inbound message is written to the session log
- **THEN** its header contains the `-->` marker, the role, the message number, the time and the token count

#### Scenario: Generated answer header
- **WHEN** a generated answer is written to the session log
- **THEN** its header contains the `<--` marker, the generation start time, the prefill duration and tokens, the generation duration and tokens with speed, and the total token count

#### Scenario: Prefix cache accounting
- **WHEN** part of the prompt was served from the prefix cache
- **THEN** the answer header shows the cached token share and the prefill speed computed over actually computed tokens

### Requirement: prompt.log is retired
The system MUST stop writing prompt.log (the full repeated prompt of every request). The role of the inbound-message file is taken by the session dialog log.

#### Scenario: prompt.log is not created
- **WHEN** the server handles requests
- **THEN** no new prompt.log is created or appended

### Requirement: Separate generated-output log is retired
The system MUST stop writing a separate generated-output file: generated text MUST go to the shared application log of the run folder.

#### Scenario: Generated-output file is not created
- **WHEN** the server handles requests
- **THEN** no generated-output file is created and the generated text is visible in the application log

### Requirement: Fallback logging without a session
The system MUST log as before (into the shared run-folder files, without a session file) everything session detection does not apply to: requests without a message history (text completions, Ollama generate), logs outside request handling (startup, model loading, background events), requests with an empty history, and chat requests whose history could not be matched. Existing behavior MUST NOT change.

#### Scenario: Undetermined session
- **WHEN** a request could not be attributed to a session
- **THEN** its logs go to the shared run-folder files as before sessions were introduced
