"""Builders for openai SDK chat completion objects, attaching extension fields where needed."""
import itertools
import time
import uuid
from typing import Literal

import openai
from beartype import beartype
from openai.types import CompletionUsage
from openai.types.completion_usage import PromptTokensDetails
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessage
from openai.types.chat.chat_completion_chunk import ChoiceDelta, ChoiceDeltaToolCall, ChoiceDeltaToolCallFunction
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageFunctionToolCall, \
    ChatCompletionMessageToolCallUnion, Function
from pydantic import BaseModel

from agent.openai.chat_completions_api import CHAT_COMPLETION_CHUNK, CHAT_COMPLETION

EMPTY_CONTENT = ' '

tool_call_counter = itertools.count(start=0)

Role = Literal["developer", "system", "user", "assistant", "tool"]
FinishReason = Literal["stop", "length", "tool_calls", "content_filter"]

ROLE_TOOL: Role = "tool"
ROLE_ASSISTANT: Role = "assistant"
ROLE_USER: Role = "user"


@beartype
def new_stop_response(role: Role | None, response_id: str | None = None, model: str = "",
                      finish_reason: FinishReason = "stop",
                      content: str | None = None) -> ChatCompletionChunk:
    """Build a final chunk carrying only role and finish reason."""
    return new_chat_completion_chunk(role=role, content=content, response_id=response_id, model=model,
                                     finish_reason=finish_reason)


# Signature mirrors the openai request field set.
@beartype
def new_chat_completion(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        content: str,
        reasoning_content: str | None = None,
        tool_calls: list[ChoiceDeltaToolCall] | None = None,
        response_id: str | None = None,
        finish_reason: FinishReason = "stop",
        model: str = "",
        usage: CompletionUsage | None = None) -> ChatCompletion:
    """Build a non-streaming chat completion with a single assistant choice."""
    if not response_id:
        response_id = str(uuid.uuid4())
    return ChatCompletion(object=CHAT_COMPLETION, id=response_id, created=int(time.perf_counter()),
                          model=model, choices=[new_choice_message(content=content,
                                                                   reasoning_content=reasoning_content,
                                                                   finish_reason=finish_reason,
                                                                   tool_calls=tool_calls)],
                          usage=usage)


# Signature mirrors the openai chunk field set.
@beartype
def new_chat_completion_chunk(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        role: Role | None, response_id: str | None = None, content: str | None = None,
        thinking: bool = False, tool_calls: list[ChoiceDeltaToolCall] | None = None,
        finish_reason: FinishReason | None = None, model: str = "") -> ChatCompletionChunk:
    """Build one streaming chunk holding a single choice delta."""
    if not response_id:
        response_id = str(uuid.uuid4())
    if not role:  # a raw completion stream has no role: '' is not a valid openai role
        role = None
    return ChatCompletionChunk(object=CHAT_COMPLETION_CHUNK, id=response_id, created=int(time.perf_counter()),
                               model=model, choices=[new_choice_delta(content=content if not thinking else None,
                                                                      reasoning_content=content if thinking else None,
                                                                      role=role,
                                                                      finish_reason=finish_reason,
                                                                      tool_calls=tool_calls)])


@beartype
def new_usage_chunk(prompt_tokens: int, completion_tokens: int, response_id: str | None = None,
                    model: str = "", cached_tokens: int | None = None) -> ChatCompletionChunk:
    """Build the final streaming chunk that carries only the token usage."""
    if not response_id:
        response_id = str(uuid.uuid4())
    details = (PromptTokensDetails(cached_tokens=cached_tokens)
               if cached_tokens is not None else None)
    return ChatCompletionChunk(object=CHAT_COMPLETION_CHUNK, id=response_id, created=int(time.perf_counter()),
                               model=model, choices=[],
                               usage=CompletionUsage(prompt_tokens=prompt_tokens,
                                                     completion_tokens=completion_tokens,
                                                     total_tokens=prompt_tokens + completion_tokens,
                                                     prompt_tokens_details=details))


@beartype
def new_tool_call(function: ChoiceDeltaToolCallFunction,
                  call_id: str | None = None,
                  ts: int | None = None,
                  index: int = 0) -> ChoiceDeltaToolCall:
    """Build a tool-call delta entry, generating a call id when none is given."""
    if not call_id:
        call_id = generate_tool_call_id(function.name or "", ts)
    # clients aggregate streamed tool calls by index: parallel calls must not share one
    return ChoiceDeltaToolCall(id=call_id, function=function, type="function", index=index)


@beartype
def generate_tool_call_id(func_name: str, ts: int | None = None) -> str:
    """Return a unique tool-call id encoding time, sequence number and function name."""
    if ts is None:
        ts = int(time.time())
    return f"call_{ts}_{next(tool_call_counter)}_{func_name}"


@beartype
def new_choice_delta(role: Role | None = None,
                     content: str | None = None,
                     reasoning_content: str | None = None,
                     tool_calls: list[ChoiceDeltaToolCall] | None = None,
                     finish_reason: FinishReason | None = None):
    """Build one Choice of a streaming chunk out of a delta."""
    delta = new_delta(role, content, reasoning_content, tool_calls)
    return openai.types.chat.chat_completion_chunk.Choice(delta=delta, finish_reason=finish_reason, index=0)


@beartype
def _add_extra(model: BaseModel, key: str, value: str) -> None:
    """Attach an extension field; openai SDK models use extra="allow", so model_extra is a dict."""
    extras = model.model_extra
    if extras is None:
        raise TypeError(f"{type(model).__name__} does not accept extra fields")
    extras[key] = value


@beartype
def new_delta(role: Role | None, content: str | None,
              reasoning_content: str | None, tool_calls: list[ChoiceDeltaToolCall] | None) -> ChoiceDelta:
    """Build ChoiceDelta, attaching reasoning_content as an extension field."""
    delta = ChoiceDelta(role=role, content=content, tool_calls=tool_calls)
    if reasoning_content:
        _add_extra(delta, "reasoning_content", reasoning_content)
    return delta


@beartype
def new_choice_message(content: str | None = None,
                       reasoning_content: str | None = None,
                       tool_calls: list[ChoiceDeltaToolCall] | None = None,
                       finish_reason: FinishReason = "stop"):
    """Build a non-streaming Choice, attaching reasoning_content as an extension field."""
    message = ChatCompletionMessage(role="assistant", content=content,
                                    tool_calls=message_tool_calls(tool_calls))
    if reasoning_content:
        _add_extra(message, "reasoning_content", reasoning_content)
    return openai.types.chat.chat_completion.Choice(message=message, finish_reason=finish_reason, index=0)


@beartype
def message_tool_calls(delta_tool_calls: list[ChoiceDeltaToolCall] | None) -> list[ChatCompletionMessageToolCallUnion]:
    """Convert the aggregated delta tool calls into the shape a chat message requires.

    A streaming delta carries an index and no required fields, while the message tool call the
    non-streaming response validates is a different, stricter model: it rejects a delta outright.
    """
    calls: list[ChatCompletionMessageToolCallUnion] = []
    for call in delta_tool_calls or []:
        function = call.function
        if function is None:
            continue
        calls.append(ChatCompletionMessageFunctionToolCall(id=call.id or generate_tool_call_id(function.name or ""),
                                                           type="function",
                                                           function=Function(name=function.name or "",
                                                                             arguments=function.arguments or "")))
    return calls
