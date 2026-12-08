"""Tests for session detection from chat history prefixes and dialog.log writing."""
import os
import tempfile
import unittest

from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCallFunction
from openai.types.completion_usage import PromptTokensDetails

from agent.openai.chat_completions_api import ChatCompletionMessageParam
from agent.openai.engine_rest_common import (new_chat_completion_chunk, new_tool_call,
                                             new_usage_chunk, recorded_chunks)
from agent.openai.session_registry import (Session, SessionRegistry, configure, log_answer,
                                           log_new_messages, set_token_counter)


def msg(role: str, text: str) -> ChatCompletionMessageParam:
    """One chat message with plain text content."""
    return ChatCompletionMessageParam(role=role, content=text)


def read(path: str) -> str:
    """The whole text file."""
    with open(path, encoding="utf8") as f:
        return f.read()


def must_resolve(registry: SessionRegistry, messages) -> tuple[Session, bool]:
    """Resolve or fail the test."""
    resolved = registry.resolve(messages)
    assert resolved
    return resolved


class SessionResolveCase(unittest.TestCase):
    """Prefix matching of request histories against the registry."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        configure(self._tmp.name)
        self.registry = SessionRegistry(max_sessions=2)

    def tearDown(self):
        self._tmp.cleanup()

    def test_new_dialog_opens_session(self):
        """An unseen history opens a new session named by time and history hash."""
        session, is_new = must_resolve(self.registry, [msg("system", "s"), msg("user", "hi")])
        self.assertTrue(is_new)
        self.assertRegex(session.dir_name, r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9a-f]{8}$")

    def test_extended_history_continues_session(self):
        """A request whose history extends a known one continues that session."""
        first = [msg("system", "s"), msg("user", "hi")]
        session, is_new = must_resolve(self.registry, first)
        self.assertTrue(is_new)
        extended, is_new = must_resolve(self.registry, first + [msg("assistant", "hello")])
        self.assertFalse(is_new)
        self.assertEqual(session.dir_name, extended.dir_name)

    def test_diverging_history_is_new_session(self):
        """A history diverging from every known one opens a new session."""
        session, _ = must_resolve(self.registry, [msg("system", "s"), msg("user", "hi")])
        diverged, is_new = must_resolve(self.registry, [msg("system", "s"), msg("user", "other")])
        self.assertTrue(is_new)
        self.assertNotEqual(session.dir_name, diverged.dir_name)

    def test_empty_history_is_not_a_session(self):
        """No messages: nothing to match, logging stays in the run folder."""
        self.assertIsNone(self.registry.resolve([]))

    def test_lru_eviction_closes_oldest(self):
        """Sessions above the limit are evicted oldest-first."""
        self.registry.resolve([msg("user", "one")])
        self.registry.resolve([msg("user", "two")])
        self.registry.resolve([msg("user", "three")])
        self.assertEqual(2, len(self.registry._sessions))  # pylint: disable=protected-access


class DialogLogCase(unittest.TestCase):
    """Incremental dialog.log writing of messages and answers."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        configure(self._tmp.name)
        self.registry = SessionRegistry()
        self.session = must_resolve(self.registry, [msg("user", "one"), msg("assistant", "two")])[0]

    def tearDown(self):
        self._tmp.cleanup()

    def dialog_path(self) -> str:
        """The session's dialog file."""
        return os.path.join(self._tmp.name, "sessions", self.session.dir_name + ".log")

    def test_only_new_messages_are_logged(self):
        """Repeated history is not written twice: only the delta is appended."""
        log_new_messages(self.session, [msg("user", "one"), msg("assistant", "two")])
        dialog = read(self.dialog_path())
        self.assertIn("one", dialog)
        self.assertIn("two", dialog)
        log_new_messages(self.session, [msg("user", "one"), msg("assistant", "two"),
                                        msg("user", "three")])
        dialog = read(self.dialog_path())
        self.assertEqual(1, dialog.count("one"))
        self.assertIn("three", dialog)

    def test_answer_is_appended(self):
        """The generated answer goes to dialog.log after the inbound messages."""
        log_new_messages(self.session, [msg("user", "one"), msg("assistant", "two")])
        log_answer(self.session, "the answer", reasoning="because")
        dialog = read(self.dialog_path())
        self.assertEqual(1, dialog.count("=== --> INCOMING: assistant #2 ("))
        self.assertEqual(1, dialog.count("=== <-- OUTGOING: assistant (generated)"))
        self.assertRegex(dialog, r"=== --> INCOMING: user #1 \(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\)")
        self.assertIn("[thinking]\nbecause\n[/thinking]", dialog)
        self.assertTrue(dialog.rstrip().endswith("the answer"))

    def test_answer_header_counts_tokens(self):
        """With a wired token counter the headers carry the token counts."""
        set_token_counter(lambda text: len(text.split()))
        try:
            log_new_messages(self.session, [msg("user", "one two three")])
            log_answer(self.session, "four five")
        finally:
            set_token_counter(None)
        dialog = read(self.dialog_path())
        self.assertIn("3 tokens, ", dialog)
        self.assertIn("2 tokens)", dialog)

    def test_answer_header_reports_timing(self):
        """With generation timing the header shows start, durations, tokens and speed."""
        log_answer(self.session, "text", reasoning="", started="2026-11-29 01:00:00",
                   prefill=0.5, generation=2.0, tokens=10, prefill_tokens=16, cached_tokens=11)
        dialog = read(self.dialog_path())
        self.assertIn("(2026-11-29 01:00:00, prefill 0.5 s (16 tokens, 11 cached, "
                      "computed 5 @ 10.0 tok/s), generation 2.0 s (10 tokens, 5.0 tok/s), "
                      "10 tokens)", dialog)

    def test_answer_header_marks_estimated_cache(self):
        """The session-estimated cache size is marked as an approximation."""
        log_answer(self.session, "text", reasoning="", started="2026-11-29 01:00:00",
                   prefill=0.5, generation=2.0, tokens=10, prefill_tokens=16,
                   cached_tokens=11, cached_estimated=True)
        dialog = read(self.dialog_path())
        self.assertIn("prefill 0.5 s (16 tokens, ~11 cached", dialog)

    def test_answer_logs_tool_calls(self):
        """The tool calls the model produced are part of the dialog."""
        log_answer(self.session, "", tool_calls=[
            new_tool_call(ChoiceDeltaToolCallFunction(name="read", arguments='{"path": "a.py"}'))])
        dialog = read(self.dialog_path())
        self.assertIn('[tool_calls]\n[{"name": "read", "arguments": "{\\"path\\": \\"a.py\\"}"}]\n'
                      "[/tool_calls]", dialog)

    def test_tool_call_only_answer_is_logged(self):
        """A turn that only calls a tool leaves an entry, not an empty file."""
        log_answer(self.session, "", tool_calls=[
            new_tool_call(ChoiceDeltaToolCallFunction(name="glob", arguments="{}"))])
        dialog = read(self.dialog_path())
        self.assertIn("=== <-- OUTGOING: assistant (generated)", dialog)
        self.assertIn('"name": "glob"', dialog)


class RecordedChunksCase(unittest.TestCase):
    """recorded_chunks captures the answer text and keeps the session visible."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        configure(self._tmp.name)
        self.registry = SessionRegistry()
        self.session = must_resolve(self.registry, [msg("user", "hi")])[0]

    def tearDown(self):
        self._tmp.cleanup()

    def test_deltas_are_captured_into_dialog(self):
        """Content deltas accumulate into the answer."""
        chunks = [new_chat_completion_chunk(content="hel", role="assistant"),
                  new_chat_completion_chunk(content="lo", role="assistant", finish_reason="stop")]
        for _chunk in recorded_chunks(chunks, self.session):
            pass
        self.assertIn("hello", read(os.path.join(self._tmp.name, "sessions",
                                                 self.session.dir_name + ".log")))

    def test_tool_call_deltas_are_captured_into_dialog(self):
        """Tool-call deltas of the stream land in the dialog, not only in the next history."""
        chunks = [new_chat_completion_chunk(content="", role="assistant", tool_calls=[
            new_tool_call(ChoiceDeltaToolCallFunction(name="read", arguments='{"path": "p"}'))])]
        for _chunk in recorded_chunks(chunks, self.session):
            pass
        dialog = read(os.path.join(self._tmp.name, "sessions", self.session.dir_name + ".log"))
        self.assertIn('"name": "read"', dialog)
        self.assertIn('"arguments": "{\\"path\\": \\"p\\"}"', dialog)

    def test_usage_chunk_gets_estimated_cached_tokens(self):
        """Without pipeline metrics the usage chunk still reports the cached prefix."""
        self.session.last_prompt_tokens = 15
        chunks = [new_chat_completion_chunk(content="hi", role="assistant", finish_reason="stop"),
                  new_usage_chunk(prompt_tokens=20, completion_tokens=2, model="m")]
        out = list(recorded_chunks(chunks, self.session))
        usage = out[-1].usage
        assert usage is not None and usage.prompt_tokens_details is not None
        self.assertIsInstance(usage.prompt_tokens_details, PromptTokensDetails)
        self.assertEqual(15, usage.prompt_tokens_details.cached_tokens)


if __name__ == '__main__':
    unittest.main()
