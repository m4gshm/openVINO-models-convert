"""Client session detection from the stateless chat history.

The OpenAI protocol is stateless: every request repeats the whole conversation. A session is
a chain of requests where each history extends the previous one, so a request whose messages
share a prefix with a known session history belongs to that session. Everything that cannot
be matched (no history, a diverging/branched history) is not a session: its logs stay in the
run folder as before.
"""
import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

# Set once by configure() at server startup: the run log folder the session folders live in.
LOGS_BASE: str | None = None

# Optional token counter (wired to the model tokenizer by the controller); None = no counts.
TOKEN_COUNTER: Callable[[str], int] | None = None

MAX_SESSIONS = 50


def configure(logs_dir: str) -> None:
    """Remember the run log folder the session folders are created under."""
    global LOGS_BASE  # pylint: disable=global-statement
    LOGS_BASE = logs_dir


def set_token_counter(counter: Callable[[str], int] | None) -> None:
    """Wire the model tokenizer so dialog headers carry token counts."""
    global TOKEN_COUNTER  # pylint: disable=global-statement
    TOKEN_COUNTER = counter


def _tokens(text: str) -> int | None:
    """The token count of the text, or None when no tokenizer is wired."""
    return TOKEN_COUNTER(text) if TOKEN_COUNTER else None


def _stamp() -> str:
    """The current moment in the log timestamp format."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class Session:
    """One client dialog: its log folder name and how much of the history is already logged."""
    dir_name: str
    chain: list[str] = field(default_factory=list)
    logged_count: int = 0
    last_used: float = 0.0
    # the prompt token count of the previous request; the prefix-cache estimate when the
    # pipeline itself does not report cache hits (openvino_genai <= 2026.4.x)
    last_prompt_tokens: int | None = None


def _message_hash(message) -> str:
    """A stable hash of one message: role, content parts, tool calls and media as they came."""
    return hashlib.sha256(message.model_dump_json(exclude_none=True).encode("utf8")).hexdigest()


def _prefix_chain(messages) -> list[str]:
    """Cumulative hashes of every history prefix, so prefix comparison is O(1) per length."""
    chain: list[str] = []
    for message in messages:
        previous = chain[-1] if chain else ""
        chain.append(hashlib.sha256((previous + _message_hash(message)).encode("utf8")).hexdigest())
    return chain


def _dialog_path(session: Session) -> str:
    return f"{LOGS_BASE}/sessions/{session.dir_name}.log"


def _ensure_sessions_dir() -> None:
    os.makedirs(f"{LOGS_BASE}/sessions", exist_ok=True)


async def log_request_body(request) -> None:
    """Log the inbound chat body to the session http.log.

    The route-level inbound log runs before the session is known and falls back to the run
    folder, so repeat the body here to keep the session http.log self-contained.
    """
    logging.getLogger("http").debug("--> inbound chat %s body %s", request.url.path,
                                    (await request.body()).decode("utf-8", errors="replace"))


def _tool_calls_json(tool_calls) -> str:
    """The tool calls as JSON: name and arguments, the shape both directions log."""
    calls = [{"name": call.function.name, "arguments": call.function.arguments}
             for call in tool_calls]
    return json.dumps(calls, ensure_ascii=False)


def _format_message(message, number: int) -> str:
    """One dialog entry: a directed header (number, time, tokens) and the readable content."""
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        body = _tool_calls_json(tool_calls)
    else:
        content = message.content
        if content is None:
            body = ""
        elif isinstance(content, str):
            body = content
        else:
            # content parts: keep the text, mark media parts by type
            body = "\n".join(part.text or part.refusal or f"[{part.type}]" for part in content)
    tokens = _tokens(body)
    tool_id = f" ({message.tool_call_id})" if getattr(message, "tool_call_id", None) else ""
    header = (f"=== --> INCOMING: {message.role}{tool_id} #{number} "
              f"({f'{tokens} tokens, ' if tokens is not None else ''}{_stamp()}) ===")
    return f"{header}\n{body}"


class SessionRegistry:  # pylint: disable=too-few-public-methods
    """Threads-safe in-memory registry of the active client sessions."""

    def __init__(self, max_sessions: int = MAX_SESSIONS):
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._max_sessions = max_sessions
        self._lock = threading.Lock()

    def resolve(self, messages) -> tuple[Session, bool] | None:
        """Match the history against the registry.

        Returns the session and whether it was just created, or None when there is no
        history to match (the request logs to the run folder as before).
        """
        if not messages:
            return None
        chain = _prefix_chain(messages)
        with self._lock:
            for dir_name, session in self._sessions.items():
                if len(session.chain) <= len(chain) and session.chain == chain[:len(session.chain)]:
                    self._sessions.move_to_end(dir_name)
                    session.last_used = time.monotonic()
                    return session, False
            stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            session = Session(dir_name=f"{stamp}_{chain[-1][:8]}", chain=chain)
            session.last_used = time.monotonic()
            self._sessions[session.dir_name] = session
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
            return session, True


registry = SessionRegistry()


def resolve(messages) -> tuple[Session, bool] | None:
    """Match the request history through the shared registry."""
    return registry.resolve(messages)


def log_new_messages(session: Session, messages) -> None:
    """Append only the messages not logged yet: repeated history stays out of dialog.log."""
    new = messages[session.logged_count:]
    if not new:
        return
    if LOGS_BASE:
        _ensure_sessions_dir()
        with open(_dialog_path(session), "a", encoding="utf8", newline="") as dialog:
            for number, message in enumerate(new, start=session.logged_count + 1):
                dialog.write(_format_message(message, number) + "\n\n")
    session.logged_count = len(messages)


def log_answer(session: Session, text: str, reasoning: str = "", tool_calls=None,
               **stats) -> None:
    """Append the generated answer of the current turn to dialog.log.

    stats: started — the moment generation began; prefill/generation — durations in seconds;
    tokens — the completion tokens reported by the engine (fallback: token counter).
    """
    if (not text and not reasoning and not tool_calls) or not LOGS_BASE:
        return
    started, prefill, generation = stats.get("started"), stats.get("prefill"), stats.get("generation")
    tokens = stats.get("tokens")
    count = tokens if tokens is not None else _tokens(reasoning + text)
    cached_estimated = stats.get("cached_estimated")

    def prefill_part() -> str | None:
        """The prefill report; tok/s counts only the tokens actually computed."""
        if prefill is None:
            return None
        total, cached = stats.get("prefill_tokens"), stats.get("cached_tokens")
        if not total:
            return f"prefill {prefill:.1f} s"
        computed = max(total - (cached or 0), 0)
        if cached:
            mark = "~" if cached_estimated else ""
            speed = f", {mark}{cached} cached, computed {computed} @ {computed / prefill:.1f} tok/s"
        else:
            speed = f" @ {total / prefill:.1f} tok/s"
        return f"prefill {prefill:.1f} s ({total} tokens{speed})"

    details = [part for part in (
        started,
        prefill_part(),
        (f"generation {generation:.1f} s"
         + (f" ({tokens} tokens, {tokens / generation:.1f} tok/s)" if tokens and generation else ""))
        if generation is not None else None,
        # a missing count is omitted, not printed as "None tokens"
        f"{count} tokens" if count is not None else None,
    ) if part]
    header = (f"=== <-- OUTGOING: assistant (generated) ({', '.join(details)}) ===" if details
              else "=== <-- OUTGOING: assistant (generated) ===")
    _ensure_sessions_dir()
    with open(_dialog_path(session), "a", encoding="utf8", newline="") as dialog:
        dialog.write(header + "\n")
        if reasoning:
            dialog.write(f"[thinking]\n{reasoning}\n[/thinking]\n")
        if text:
            dialog.write(f"{text}\n")
        if tool_calls:
            dialog.write(f"[tool_calls]\n{_tool_calls_json(tool_calls)}\n[/tool_calls]\n")
        dialog.write("\n")
