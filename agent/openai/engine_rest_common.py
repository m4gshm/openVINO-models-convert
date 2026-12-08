"""Shared plumbing of the REST engines: config, request preparation, generation config and streaming."""
# pylint: disable=too-many-lines  # single REST module shared by the chat, completions and Ollama APIs
import asyncio
import logging
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from typing import Any, Callable, Literal, Iterable, Iterator

from fastapi.exceptions import RequestValidationError
from openai.types import CompletionUsage
from openai.types.completion_usage import PromptTokensDetails
from openai.types.chat import ChatCompletionChunk, ChatCompletion
from openai.types.chat.chat_completion_chunk import ChoiceDeltaToolCall, Choice
from openvino_genai import ChatHistory
from openvino_genai import Tokenizer
from openvino_genai.py_openvino_genai import \
    GenerationConfig  # pylint: disable=no-name-in-module  # compiled extension module
from pydantic import BaseModel
from starlette import status
from starlette.requests import Request
from starlette.responses import StreamingResponse, JSONResponse

from agent import inference
from agent.client.tool_select_options import detect_select_options
from agent.client.user_context import UserContext
from agent.client.veai import is_veai_agent, get_veai_context
from agent.client.veai.tool_call_fixer import veai_fix_tool_definition_optional_property_as_null_type, \
    veai_fix_incorrect_arguments
from agent.common.markdown import markdown_bold, markdown_back_tick, markdown_json, markdown_file_content, \
    markdown_stripped
from agent.inference.token_handler import StopSignal, get_finish_str, TokenHandler, \
    TokenHandlerConfig
from agent.multimodal.content_parts import content_text
from agent.multimodal.media_error import MediaError
from agent.multimodal.media_inputs import MediaInputs, MediaLimits
from agent.multimodal.modality import Modalities, Modality
from agent.multimodal.request_media import prepare_messages
from agent.openai import GenerateOpts, completions_api
from agent.openai.chat_api import ROLE_TOOL, ROLE_ASSISTANT, ROLE_USER, new_stop_response
from agent.openai.chat_api import new_chat_completion, new_tool_call, new_chat_completion_chunk, \
    new_usage_chunk
from agent.openai.chat_completions_api import ChatCompletionRequest, ChatCompletionMessageParam, \
    ChatCompletionFunctionToolParam, FunctionDefinitionParameters
from agent.openai.interrupt import InterruptRegistry
from agent.openai.middleware_checkpoint import is_middleware_checkpoint, new_middleware_call_id, \
    checkpoint_answer
from agent.openai.models_api import ModelsListResponse, ModelObject
from agent.openai import session_registry
from agent.openai.session_registry import Session
from agent.parser import Parser
from agent.preprocess.prompt_escape import PromptEscaper, MEDIA_TAGS_ONLY
from agent.preprocess.tool_call import PreprocessToolCall

STOP: Literal["stop"] = "stop"
LENGTH: Literal["length"] = "length"

log = logging.getLogger(__name__)
log_client_generated = logging.getLogger(log.name + ".client.generated")

WARN_GENERATION_IS_INTERRUPTED_ = "Generating is interrupted."

USER_SELECT_CONTINUE = "continue"
USER_SELECT_INTERRUPT = "interrupt"

LOOP_RETRY_ATTEMPTS = 2
LOOP_RETRY_TEMPERATURE_DELTA = 0.2
# greedy retries ignore the temperature: the counting penalty grows with every repeated token
# and shifts the argmax of a long loop, together with the prompt nudge appended below
LOOP_RETRY_FREQUENCY_PENALTY_STEP = 0.3
# how much of a looped attempt stays in the retry context: the full text is mostly
# repeated garbage, the tail is enough for the warning to refer to real output
LOOP_RETRY_CONTEXT_CHARS = 2000
# the schema maximum: it never lowers a user-provided temperature, it only keeps the
# retry temperature valid when the user's own value is already at the top
MAX_TEMPERATURE = 2.0


def new_ask_user_call(body: ChatCompletionRequest, question: str) -> ChoiceDeltaToolCall | None:
    """Build the middleware continue/interrupt question, when the client supports select options."""
    detected = detect_select_options(body.tools)
    if not detected:
        return None
    # the question UIs of the clients render plain text, not markdown
    select = detected.tool.new_call(markdown_stripped(question) + "\n\nWhat to do next?",
                                    [USER_SELECT_CONTINUE, USER_SELECT_INTERRUPT])
    return new_tool_call(call_id=new_middleware_call_id(), function=select.to_openai_function_call())


def exhausted_loop_chunks(body: ChatCompletionRequest, loop_errors: list[str],
                          held: ChatCompletionChunk | None) -> Iterable[ChatCompletionChunk]:
    """Yield the closing chunks of a stream whose generation kept looping after all retries.

    With a select-capable client the stream ends with the continue/interrupt question instead of
    the content_filter finish of the cancelled attempt.
    """
    question = new_ask_user_call(
        body, "\n\n".join(loop_errors)
        + "\n\nThe generation kept repeating itself and was interrupted after retries.") \
        if loop_errors else None
    if held is not None:
        if question is not None:
            for choice in held.choices:
                choice.finish_reason = None
        yield held
    if question is not None:
        yield new_chat_completion_chunk(finish_reason=STOP,
                                        role=ROLE_ASSISTANT,
                                        content="",
                                        tool_calls=[question])


class TokenizeRequest(BaseModel):
    """Request body of the /tokenize endpoint."""
    input: str


class DetokenizeRequest(BaseModel):
    """Request body of the /detokenize endpoint."""
    tokens: list[int]


class ControllerConfig(BaseModel):
    """Static per-model configuration shared by all endpoints."""
    model_name: str | None = None
    max_prompt_len: int | None = None
    model_architectures: set[str]
    response_timeout: timedelta = timedelta(minutes=20)
    is_fix_tool_type: bool = True
    is_detect_cycled_tool_call: bool = True
    detect_cycled_tool_call_exclusions: list[str] = []
    chat_template: str = ''
    modalities: set[str] = {Modality.TEXT.value}
    max_media_bytes: int = 20 * 1024 * 1024
    max_media_items: int = 16
    allow_local_media_files: bool = False
    media_http_timeout: float = 30.0
    media_audio_sample_rate: int = 16000
    interrupt_completions: bool = False

    def modalities_of(self) -> Modalities:
        """Accepted input modalities of the configured model."""
        return Modalities(frozenset(Modality(name) for name in self.modalities | {Modality.TEXT.value}))

    def media_limits(self) -> MediaLimits:
        """Media size and count limits of a single request."""
        return MediaLimits(max_bytes=self.max_media_bytes, max_items=self.max_media_items,
                           allow_local_files=self.allow_local_media_files,
                           http_timeout=self.media_http_timeout,
                           audio_sample_rate=self.media_audio_sample_rate)


def is_stream_request(body: completions_api.CompletionRequest | ChatCompletionRequest) -> bool:
    """Return True when the client asked for a streaming response."""
    return body.stream is True


async def new_http_response_chat(stream: bool,
                                 chunk_generator: Iterable[ChatCompletionChunk],
                                 session: Session | None = None) -> StreamingResponse | ChatCompletion:
    """Wrap chunks into an SSE streaming or aggregated chat completion response."""
    if session:
        chunk_generator = recorded_chunks(chunk_generator, session)
    if stream:
        return StreamingResponse(stream_generator(chunk_generator), media_type="text/event-stream")
    # Aggregate off the event loop: pumping the inference generator here stalls the loop, and the
    # per-token is_disconnected() check (0.5s timeout) then throttles every token of the generation.
    return await asyncio.to_thread(new_chat_completion_union, chunk_generator)


def _estimate_cached(session: Session, stats: dict) -> int | None:
    """Estimate the cached prefix by the previous request's prompt size.

    Used when the pipeline reports no cache metric (openvino_genai <= 2026.4.x): the dialog
    grows by extension only, so the previous prompt is the cached prefix.
    """
    if not session.last_prompt_tokens:
        return None
    return min(session.last_prompt_tokens,
               stats.get("prefill_tokens") or session.last_prompt_tokens)


def recorded_chunks(chunk_generator: Iterable[ChatCompletionChunk],
                    session: Session) -> Iterable[ChatCompletionChunk]:
    """Capture the answer (text, reasoning and tool calls) of the turn for dialog.log."""
    content: list[str] = []
    reasoning: list[str] = []
    tool_calls: list[ChoiceDeltaToolCall] = []
    stats: dict = {}
    try:
        began = time.monotonic()
        for chunk in chunk_generator:
            if "started" not in stats:
                stats["started"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                stats["prefill"] = time.monotonic() - began
            usage = chunk.usage
            if usage:
                _capture_usage(usage, session, stats)
            for choice in chunk.choices:
                delta_content = getattr(choice.delta, "content", None)
                if delta_content:
                    content.append(delta_content)
                delta_reasoning = getattr(choice.delta, "reasoning_content", None)
                if delta_reasoning:
                    reasoning.append(delta_reasoning)
                if choice.delta.tool_calls:
                    tool_calls.extend(choice.delta.tool_calls)
            yield chunk
    finally:
        if "started" in stats:
            stats["generation"] = time.monotonic() - began - stats["prefill"]
        estimate = _estimate_cached(session, stats) if stats.get("cached_tokens") is None else None
        if estimate is not None:
            stats["cached_tokens"], stats["cached_estimated"] = estimate, True
        if stats.get("prefill_tokens"):
            session.last_prompt_tokens = stats["prefill_tokens"]
        session_registry.log_answer(session, "".join(content), "".join(reasoning),
                                    tool_calls=tool_calls, **stats)


def _capture_usage(usage: CompletionUsage, session: Session, stats: dict) -> None:
    """Record the token counts of the usage chunk; estimate the cache hit when unreported."""
    # cached prefix tokens are included in prompt_tokens: the cache only speeds the prefill up
    stats["tokens"] = usage.completion_tokens or stats.get("tokens")
    stats["prefill_tokens"] = usage.prompt_tokens or stats.get("prefill_tokens")
    details = usage.prompt_tokens_details
    cached = details.cached_tokens if details else None
    if cached is not None:
        stats["cached_tokens"] = cached
        return
    estimate = _estimate_cached(session, stats) if stats.get("cached_tokens") is None else None
    if estimate is not None:
        # report the estimate to the client too: prompt_tokens_details is where it is read from
        stats["cached_tokens"], stats["cached_estimated"] = estimate, True
        usage.prompt_tokens_details = PromptTokensDetails(cached_tokens=estimate)


async def new_http_response_completions(stream: bool,
                                        chunk_generator: Iterable[ChatCompletionChunk]) -> (
        StreamingResponse | ChatCompletion | completions_api.CompletionResponse):
    """Wrap chunks into an SSE streaming or aggregated text-completions response."""

    def chunk_converter(chunk_generator: Iterable[ChatCompletionChunk]) -> Iterable[
        completions_api.CompletionResponse]:
        """Convert chat chunks into text-completion responses."""

        def convert_response(r: ChatCompletionChunk) -> completions_api.CompletionResponse:
            """Map one chat chunk to a completions response."""
            return completions_api.CompletionResponse(model=r.model, id=r.id, choices=[
                convert_choice(c) for c in r.choices])

        def convert_choice(chat_completion_choice: Choice) -> completions_api.CompletionChoice:
            """Map one chat choice to a text choice carrying the delta content."""
            delta = chat_completion_choice.delta
            content = delta.content if delta and delta.content else ""
            reason = chat_completion_choice.finish_reason
            mapped: Literal["stop", "length", "content_filter"] | None = (
                None if reason is None
                else "length" if reason == "length" else
                "content_filter" if reason == "content_filter" else "stop")
            return completions_api.CompletionChoice(text=content, finish_reason=mapped)

        for c in chunk_generator:
            yield convert_response(c)

    if stream:
        return StreamingResponse(stream_generator(chunk_converter(chunk_generator)), media_type="text/event-stream")

    def aggregate() -> completions_api.CompletionResponse:
        # completions endpoint must answer the completions schema (choices[].text), not the chat one
        stream = CapturedChunkStream(chunk_generator)
        finish_reason, full_content, _, _ = make_union(stream)
        mapped_reason: Literal["stop", "length"] = "length" if finish_reason == "length" else "stop"
        return completions_api.CompletionResponse(id=str(uuid.uuid4()), created=int(time.time()),
                                                  model=stream.model,
                                                  choices=[completions_api.CompletionChoice(
                                                      text=full_content,
                                                      finish_reason=mapped_reason)])

    # same as new_http_response_chat: keep the event loop free while the generator is consumed
    response: completions_api.CompletionResponse = await asyncio.to_thread(aggregate)
    return response


class CapturedChunkStream:  # pylint: disable=too-few-public-methods  # a stream wrapper only iterates
    """Wraps a chunk stream and captures the model name and usage of the aggregated response."""

    def __init__(self, chunks: Iterable[ChatCompletionChunk]):
        self.chunks = iter(chunks)
        self.model = ""
        self.usage: CompletionUsage | None = None

    def __iter__(self) -> Iterator[ChatCompletionChunk]:
        for chunk in self.chunks:
            if chunk.model:
                self.model = chunk.model
            if chunk.usage:
                self.usage = chunk.usage
            yield chunk


def new_chat_completion_union(chunk_generator: Iterable[ChatCompletionChunk]) -> ChatCompletion:
    """Aggregate a chunk stream into a single non-streaming ChatCompletion."""
    stream = CapturedChunkStream(chunk_generator)
    finish_reason, full_content, full_reasoning_content, full_tool_calls = make_union(stream)
    response_id = str(uuid.uuid4())
    return new_chat_completion(response_id=response_id, finish_reason=finish_reason, content=full_content,
                               reasoning_content=full_reasoning_content, tool_calls=full_tool_calls,
                               model=stream.model, usage=stream.usage)


@dataclass
class GenerationRequest:  # pylint: disable=too-many-instance-attributes  # flat DTO of the request fields
    """Generation parameters of a single request, as sent by the client.

    A request overrides the server defaults only for the fields it actually sets;
    every unset field falls back to the matching field of :class:`GenerateOpts`.
    """

    temperature: float | None = None
    max_completion_tokens: int | None = None
    max_prompt_tokens: int | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    apply_chat_template: bool = False
    logprobs: bool | None = None
    stop: list[str] | str | None = None
    seed: int | None = None

    @staticmethod
    def of_chat_request(body: ChatCompletionRequest) -> "GenerationRequest":
        """Generation parameters of a chat completion request."""
        return GenerationRequest(temperature=body.temperature,
                                 max_completion_tokens=body.max_tokens or body.max_completion_tokens,
                                 top_p=body.top_p,
                                 frequency_penalty=body.frequency_penalty,
                                 logprobs=body.logprobs,
                                 stop=body.stop,
                                 seed=body.seed)

    @staticmethod
    def of_completion_request(body: completions_api.CompletionRequest) -> "GenerationRequest":
        """Generation parameters of a legacy text completion request."""
        return GenerationRequest(temperature=body.temperature, max_completion_tokens=body.max_tokens,
                                 stop=body.stop)

    def stop_strings(self) -> set[str]:
        """Stop phrases of the request, normalized to a set."""
        stop = self.stop
        if isinstance(stop, list):
            return set(stop)
        if isinstance(stop, str):
            return {stop}
        return set()


def body_stop_strings(body: completions_api.CompletionRequest | ChatCompletionRequest) -> tuple[str, ...]:
    """Stop phrases of the request body in the token handler filter form."""
    return tuple(body.stop) if isinstance(body.stop, list) \
        else ((body.stop,) if body.stop else ())


def new_generation_config(generate_opts: GenerateOpts, request: GenerationRequest) -> GenerationConfig:
    """Translate the request parameters and the server defaults into a GenerationConfig.

    The request wins over the server defaults; the defaults fill in what the request left unset.
    """
    generation_config = GenerationConfig()
    _apply_generate_opts(generation_config, generate_opts)
    _apply_request(generation_config, request)
    return generation_config


def _apply_generate_opts(generation_config: GenerationConfig, generate_opts: GenerateOpts) -> None:
    """Copy the server defaults into the generation config.

    Only the options that are actually set are copied, so that the defaults of
    the GenerationConfig itself stay in place for the rest.
    """
    generation_config.do_sample = generate_opts.do_sample
    _set_if_set(generation_config, "max_new_tokens", generate_opts.max_new_tokens)
    _set_if_set(generation_config, "max_length", generate_opts.max_prompt_tokens)
    _set_if_set(generation_config, "temperature", generate_opts.temperature)
    _set_if_set(generation_config, "top_p", generate_opts.top_p)
    _set_if_set(generation_config, "top_k", generate_opts.top_k)
    _set_if_set(generation_config, "min_p", generate_opts.min_p)
    _set_if_set(generation_config, "repetition_penalty", generate_opts.repetition_penalty)
    _set_if_set(generation_config, "frequency_penalty", generate_opts.frequency_penalty)
    _set_if_set(generation_config, "presence_penalty", generate_opts.presence_penalty)
    _set_if_set(generation_config, "num_assistant_tokens", generate_opts.num_assistant_tokens)
    _set_if_set(generation_config, "tree_depth", generate_opts.tree_depth)
    _set_if_set(generation_config, "branching_factor", generate_opts.branching_factor)
    _set_if_set(generation_config, "max_ngram_size", generate_opts.max_ngram_size)
    _set_if_set(generation_config, "num_return_sequences", generate_opts.num_return_sequences)
    _set_if_set(generation_config, "num_beams", generate_opts.num_beams)
    _set_if_set(generation_config, "num_beam_groups", generate_opts.num_beam_groups)
    _set_if_set(generation_config, "diversity_penalty", generate_opts.diversity_penalty)
    _set_if_set(generation_config, "length_penalty", generate_opts.length_penalty)
    _set_if_set(generation_config, "no_repeat_ngram_size", generate_opts.no_repeat_ngram_size)


def _set_if_set(generation_config: GenerationConfig, name: str, value) -> None:
    """Copy the value into the generation config unless it is unset."""
    if not value is None:
        setattr(generation_config, name, value)


def _apply_request(generation_config: GenerationConfig, request: GenerationRequest) -> None:
    """Override the generation config with the parameters of the request."""
    if request.max_completion_tokens:
        generation_config.max_new_tokens = request.max_completion_tokens
    if request.max_prompt_tokens:
        generation_config.max_length = request.max_prompt_tokens
    if request.temperature:
        generation_config.temperature = request.temperature
    if request.top_p:
        generation_config.top_p = request.top_p
    if not request.frequency_penalty is None:
        generation_config.frequency_penalty = request.frequency_penalty
    # GenerationConfig seeds its RNG with a constant (rng_seed=0): without this, every
    # sampled request produces the identical output; seed=0 keeps the deterministic behavior
    if request.seed:
        generation_config.rng_seed = request.seed
    if request.logprobs:
        generation_config.logprobs = 1
    generation_config.apply_chat_template = request.apply_chat_template


def get_tokens_size(tokenizer: Tokenizer, prompt: str) -> int:
    """Return the number of tokens the tokenizer produces for a prompt."""
    encode_size = tokenizer.encode(prompt).input_ids.size
    return encode_size


class BaseController(ABC):  # pylint: disable=too-many-instance-attributes  # dependency bundle of shared state
    """Endpoint-independent plumbing shared by all engines."""

    def __init__(self, config: ControllerConfig,
                 handler_config: TokenHandlerConfig,
                 generate_opts: GenerateOpts,
                 stop_signal: threading.Event):
        """Store config, handlers and the stop signal shared by the endpoints."""
        # self.parser = parser
        self.generate_opts = generate_opts
        self.handler_config = handler_config
        self.config = config
        # self.tokenizer = tokenizer
        self.log_inference_token_metrics = logging.getLogger(inference.log.name + ".token_metrics")
        self.log_inference = inference.log
        self.closed = threading.Event()
        self.stop_signal = stop_signal
        self.interrupt_registry = InterruptRegistry()

    def begin_interruptible_request(self) -> threading.Event | None:
        """Start an interruptible request.

        Returns the stop event of the new request when the interrupt mode is on: a newer
        request sets the event of the running one, so the older generation stops and
        releases the device. Returns None when the mode is off.
        """
        if not self.config.interrupt_completions:
            return None
        return self.interrupt_registry.start()

    def guard_generation(self, chunk_generator: Iterable[ChatCompletionChunk],
                         interrupt_event: threading.Event) -> Iterable[ChatCompletionChunk]:
        """Wrap the chunk generator so the interrupt slot is released when it ends."""

        def guarded() -> Iterable[ChatCompletionChunk]:
            try:
                yield from chunk_generator
            finally:
                self.interrupt_registry.finish(interrupt_event)

        return guarded()

    async def health(self) -> JSONResponse:
        """Simple health check — always returns 200 OK."""
        return JSONResponse(content={"status": "ok"})

    def shutdown(self):
        """Mark the controller closed so stop checks start returning True."""
        self.closed.set()

    # `request` is part of the starlette exception-handler contract even though unused.
    def validation_exception_handler(self, request: Request,  # pylint: disable=unused-argument
                                     exc: RequestValidationError):
        """Convert request validation errors into a 422 JSON response."""
        log.error("request validation error: %s", exc.errors())

        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": exc.errors()},
        )

    def validate_messages(self, body: ChatCompletionRequest) -> ChatCompletionChunk | None:
        """Handle cycled tool calls: warn the model and continue, or ask the user when it keeps looping."""
        if not self.config.is_detect_cycled_tool_call:
            return None
        messages = body.messages
        preprocess_tool_call = PreprocessToolCall(self.config.detect_cycled_tool_call_exclusions)
        looped_function, count = preprocess_tool_call.check_loop_tool_calls(messages)
        # every bucket of `max_repeated_tool_calls_with_the_same_result` repeats is one attempt:
        # the first attempt is answered with an injected user warning and a raised temperature while
        # the generation continues; from the second attempt on the user is asked to continue or interrupt.
        # the injected message is not part of the client history, so the repeat count itself
        # carries the escalation state (an answered middleware checkpoint resets detection).
        if looped_function and count >= 2 * preprocess_tool_call.max_repeated_tool_calls_with_the_same_result:
            msg = looped_function.render_markdown()
            question = new_ask_user_call(
                body, msg + "\n\n" + "Repeated: "
                + markdown_back_tick(str(count) + " " + ("time" if count == 1 else "times")))
            if question:
                content = ""
                tool_calls = [question]
            else:
                content = msg + "\n\n" + WARN_GENERATION_IS_INTERRUPTED_
                tool_calls = []
            return new_chat_completion_chunk(finish_reason=STOP,
                                             role=ROLE_ASSISTANT,
                                             content=content,
                                             tool_calls=tool_calls)
        injections = []
        if looped_function:
            injections.append(looped_function.render_markdown() + "\n\n"
                              + "You keep repeating the same tool call with the same result. "
                              + "Change your approach or try a different tool.")
        already_applied = preprocess_tool_call.check_already_applied_tool_calls(messages)
        if already_applied:
            injections.append(markdown_bold("WARNING: The tool call already succeeded.") + "\n\n"
                              + f"Tool name: {markdown_back_tick(already_applied.name)}\n\n"
                              + f"Arguments: {markdown_json(already_applied.arguments)}\n\n"
                              + "Result of the latest repeat: "
                              + markdown_file_content(already_applied.result, "json") + "\n\n"
                              + "These exact arguments succeeded earlier, so the change is already applied "
                              + "(for example, an edit is already in the file). Do not repeat this call — "
                              + "continue with the next step.")
        if injections:
            body.messages = messages + [ChatCompletionMessageParam(role=ROLE_USER,
                                                                   content="\n\n".join(injections))]
            body.temperature = max(body.temperature or 0.0, 0.8)
        return None

    async def chat(self, body: ChatCompletionRequest, request: Request):
        """Shared /v1/chat/completions entry: checkpoint guard, validation, dispatch."""
        headers = request.headers
        host = headers.get("host")
        user_agent = headers.get("user-agent")
        x_device_id = headers.get("x-device-id")
        x_request_id = headers.get("x-request-id")

        log.debug("http request: host='%s', user_agent='%s', x_device_id=%s, x_request_id=%s",
                  host, user_agent, x_device_id, x_request_id)

        stream = is_stream_request(body)
        messages = body.messages
        log.info("inbound history messages %s", len(messages))

        resolved = session_registry.resolve(messages)
        session = None
        if resolved:
            session, is_new = resolved
            log.info("client session: %s (%s)", session.dir_name, "new" if is_new else "continued")
            tokenizer = getattr(self, "tokenizer", None)
            if tokenizer is not None:
                session_registry.set_token_counter(partial(get_tokens_size, tokenizer))
            session_registry.log_new_messages(session, messages)
            await session_registry.log_request_body(request)
        else:
            log.debug("client session: undefined, logging to the run folder")

        return await self._chat_checked(body, request, messages, stream, session)

    async def _chat_checked(self, body: ChatCompletionRequest, request: Request, messages,
                            stream: bool, session: Session | None):
        last_message = messages[-1] if messages else None
        if last_message:
            if is_middleware_checkpoint(last_message) \
                    and checkpoint_answer(last_message).strip().lower() == USER_SELECT_INTERRUPT:
                return await new_http_response_chat(stream, [
                    new_chat_completion_chunk(content="Interrupted", role=ROLE_ASSISTANT, finish_reason="stop")])
            if last_message.role == ROLE_TOOL:
                log_client_generated.debug(content_text(last_message.content))

        invalid_response = self.validate_messages(body)
        return (await new_http_response_chat(stream, [invalid_response])) if invalid_response \
            else await self.handle_chat_completion(body, request, session)

    @abstractmethod
    async def chat_chunks(self, body: ChatCompletionRequest,
                          request: Request) -> Iterable[ChatCompletionChunk]:
        """Produce the chunks of a chat completion request; implemented per engine.

        The chunks are the engine-neutral intermediate form: the OpenAI endpoint wraps
        them into SSE or a aggregated response, the Ollama endpoint into JSON lines.
        """

    async def handle_chat_completion(self, body: ChatCompletionRequest,
                                     request: Request,
                                     session: Session | None = None) -> StreamingResponse | ChatCompletion:
        """Run a chat completion request and wrap its chunks into an HTTP response."""
        chunks = await self.chat_chunks(body, request)
        return await new_http_response_chat(is_stream_request(body), chunks, session)

    @abstractmethod
    async def completions(self, body: completions_api.CompletionRequest, request: Request):
        """Produce chunks for a legacy text completion request; implemented per engine."""

    @abstractmethod
    async def models(self) -> ModelsListResponse:
        """List the served models."""


class BaseOVController(BaseController):
    """Base for OpenVINO-backed engines: prompt building and shared endpoints."""

    # Constructor wires the OpenVINO engine context; grouping into a config is a separate refactor.
    def __init__(self, config: ControllerConfig, parser: Parser, tokenizer: Tokenizer,  # pylint: disable=R0913,R0917
                 handler_config: TokenHandlerConfig,
                 generate_opts: GenerateOpts, stop_signal: threading.Event):
        """Wire parser, tokenizer and the shared controller state."""
        super().__init__(config, handler_config, generate_opts, stop_signal)
        self.parser = parser
        self.tokenizer = tokenizer
        self.prompt_escaper = PromptEscaper.of_tokenizer(tokenizer)

    async def models(self) -> ModelsListResponse:
        """Report the single configured model with its modalities."""
        current_time = int(time.time())
        return ModelsListResponse(data=[ModelObject(
            id=self.config.model_name,
            max_model_len=self.config.max_prompt_len,
            supported_modalities=self.config.modalities_of().names(),
            created=current_time,
        )])

    async def tokenize(self, request: TokenizeRequest) -> JSONResponse:
        """tokenize endpoint — tokenizes text and returns token IDs."""
        tokens = self.tokenizer.encode(request.input).input_ids.data[0].tolist()
        return JSONResponse(content={"tokens": tokens})

    async def detokenize(self, request: DetokenizeRequest) -> JSONResponse:
        """detokenize endpoint — detokenizes token IDs back to text."""
        text = self.tokenizer.decode(request.tokens).strip()
        return JSONResponse(content={"text": text})

    async def chat_chunks(self, body: ChatCompletionRequest,
                          request: Request) -> Iterable[ChatCompletionChunk]:
        """Run the full local pipeline: prepare messages, build prompt, generate chunks.

        A generation ended by the loop detector is restarted with an injected user warning
        and a raised temperature, so the model gets a chance to continue differently.
        """
        messages: list[ChatCompletionMessageParam] = body.messages
        is_veai = is_veai_agent(messages)
        tools_raw, function_parameters = self.prepare_tools(body.tools, is_veai)

        try:
            prepared = await asyncio.to_thread(
                prepare_messages, messages, self.config.modalities_of(), self.config.media_limits(),
                self.prompt_escaper)
        except MediaError as e:
            log.info("multimodal request rejected: %s", e)
            return [new_chat_completion_chunk(
                response_id=str(uuid.uuid4()), role=ROLE_ASSISTANT, model=self.config.model_name or "",
                content=str(e), finish_reason=STOP)]

        user_context = (get_veai_context(messages) or UserContext()) if is_veai else UserContext()
        user_context.messages = messages
        user_context.model_architectures = self.config.model_architectures

        # pylint: disable-next=too-many-locals  # pre-existing retry closure, borderline at 16/15
        def generate_with_loop_retries() -> Iterable[ChatCompletionChunk]:
            # shortcut: usage counts only the tokens of the last attempt; the exact per-attempt
            # metrics stay in the log. Upgrade if clients start reconciling the numbers.
            attempt_messages = prepared.messages
            base_temperature = 0.0  # replaced with the resolved temperature of the first attempt
            for attempt in range(1 + LOOP_RETRY_ATTEMPTS):
                prompt = self.build_prompt(attempt_messages, tools_raw)
                generation_config = new_generation_config(self.generate_opts,
                                                          GenerationRequest.of_chat_request(body))
                # the resolved temperature of the first attempt (the user's one or the server
                # default) is the base each loop retry raises by the delta
                if not attempt:
                    base_temperature = float(generation_config.temperature)
                    retry_frequency_penalty = float(generation_config.frequency_penalty or 0.0)
                else:
                    if generation_config.do_sample:
                        retry_temperature = base_temperature + LOOP_RETRY_TEMPERATURE_DELTA
                        if retry_temperature > MAX_TEMPERATURE:
                            log.info("loop retry temperature %s is capped to %s (base %s)",
                                     retry_temperature, MAX_TEMPERATURE, base_temperature)
                            retry_temperature = MAX_TEMPERATURE
                        generation_config.temperature = retry_temperature
                    else:
                        # greedy decoding ignores the temperature: escalate the counting penalty instead
                        # (LogitProcessor applies it before the argmax) — the appended prompt nudge does
                        # the rest. The pipeline (prefix caching) is left untouched: rebuilding it would
                        # reload the model, and sampling on linear-attention draft builds asserts.
                        retry_frequency_penalty += LOOP_RETRY_FREQUENCY_PENALTY_STEP
                        generation_config.frequency_penalty = retry_frequency_penalty
                over_limit_response, prompt_tokens_amount = self.check_prompt_of(prompt, generation_config,
                                                                                 prepared.media)
                if over_limit_response:
                    yield over_limit_response
                    return
                token_handler = self.new_token_handler(prompt, request,
                                                       init_chat_events=True,
                                                       tool_fixer=(veai_fix_incorrect_arguments if is_veai
                                                                   else None),
                                                       user_context=user_context,
                                                       supported_functions=function_parameters)
                held = None
                attempt_text = ""
                stats: dict = {}
                for chunk in self.chunk_generator(prompt=prompt, generation_config=generation_config,
                                                  token_handler=token_handler, media=prepared.media,
                                                  stats=stats):
                    # the finish chunk closes the attempt: hold it back until we know whether the
                    # looped generation is retried — the retry must not finish the whole stream
                    if any(choice.finish_reason for choice in chunk.choices):
                        held = chunk
                    else:
                        # reasoning_content is an optional extra field: read via getattr
                        attempt_text += "".join(
                            f"{getattr(choice.delta, 'content', None) or ''}"
                            f"{getattr(choice.delta, 'reasoning_content', None) or ''}"
                            for choice in chunk.choices if choice.delta)
                        yield chunk
                if not (token_handler.processor.loop_errors and attempt < LOOP_RETRY_ATTEMPTS):
                    # exhausted retries (or no loop): greedy attempts now retry with an escalated
                    # counting penalty and the appended prompt nudge; sampling ones raise the temperature
                    yield from exhausted_loop_chunks(body, token_handler.processor.loop_errors, held)
                    yield new_usage_chunk(prompt_tokens=prompt_tokens_amount,
                                          cached_tokens=stats.get("cached_tokens"),
                                          completion_tokens=token_handler.processor.token_counter,
                                          model=self.config.model_name or "")
                    return
                log.warning("generation looped, restarting with a warning (attempt %s of %s)",
                            attempt + 1, LOOP_RETRY_ATTEMPTS)
                if held is not None:  # keep the visible loop warning, drop its finish reason
                    for choice in held.choices:
                        choice.finish_reason = None
                    yield held
                warning = ("\n\n".join(token_handler.processor.loop_errors)
                           + "\n\nYour generation was repeating itself and was interrupted. "
                             "Start your next reasoning by acknowledging what you were repeating, "
                             "then continue from a different angle.")
                # the looped attempt stays in the retry context (its tail): without it the warning
                # refers to output the model never saw and it restarts the same reasoning from scratch
                attempt_tail = attempt_text[-LOOP_RETRY_CONTEXT_CHARS:]
                attempt_messages = attempt_messages + (
                    [ChatCompletionMessageParam(role=ROLE_ASSISTANT, content=attempt_tail).model_dump()]
                    if attempt_tail.strip() else []) + [
                    ChatCompletionMessageParam(role=ROLE_USER, content=warning).model_dump()]

        return generate_with_loop_retries()

    def with_usage(self, chunks: Iterable[ChatCompletionChunk], prompt_tokens: int,
                   token_handler: TokenHandler) -> Iterable[ChatCompletionChunk]:
        """Append a final usage chunk built from the prompt size and the generated token count."""
        def generate() -> Iterable[ChatCompletionChunk]:
            response_id = None
            for chunk in chunks:
                response_id = chunk.id or response_id
                yield chunk
            # shortcut: counts every decoded token, stop/special ones included; the exact pipeline
            # metrics are only in the log. Upgrade if clients start reconciling the numbers.
            yield new_usage_chunk(prompt_tokens=prompt_tokens,
                                  completion_tokens=token_handler.processor.token_counter,
                                  response_id=response_id,
                                  model=self.config.model_name or "")
        return generate()

    def check_prompt_of(self, prompt: str, generation_config: GenerationConfig,
                        media: MediaInputs) -> tuple[ChatCompletionChunk | None, int]:
        """Check the size of the prompt, log the generation parameters and return the prompt size."""
        prompt_tokens_amount = get_tokens_size(self.tokenizer, prompt)
        over_limit_response = self.check_prompt_limit(max_length=generation_config.max_length,
                                                      encode_size=prompt_tokens_amount,
                                                      response_id=str(uuid.uuid4()))
        if over_limit_response:
            return over_limit_response, prompt_tokens_amount
        self.log_inference_start(prompt_tokens_amount, generation_config, media)
        return None, prompt_tokens_amount

    def prepare_tools(self, tools, is_veai: bool) -> tuple[list[dict[str, Any]],
    dict[str, FunctionDefinitionParameters]]:
        """Split the tools of the request into their raw form and their function parameters."""
        tools_raw, function_parameters = get_function_parameters_by_name(tools, is_veai,
                                                                         self.config.is_fix_tool_type)
        return self.prompt_escaper.escape_in(tools_raw), function_parameters

    def build_prompt(self, messages: list[dict], tools_raw: list[dict[str, Any]]) -> str:
        """Render the prompt of the request out of its messages and tools."""
        extra_context = self.generate_opts.model_parameters or {}
        chat_history = new_chat_history(messages, tools_raw)
        log.debug("chat history: messages=%s, tools=%s, extra_context=%s",
                  len(chat_history.get_messages()), len(chat_history.get_tools()), extra_context)
        prompt = self.tokenizer.apply_chat_template(history=chat_history,
                                                    tools=tools_raw,
                                                    add_generation_prompt=True,
                                                    extra_context=extra_context,
                                                    chat_template=self.config.chat_template)
        return prompt

    def log_inference_start(self, prompt_tokens_amount: int, generation_config: GenerationConfig,
                            media: MediaInputs) -> None:
        """Report the parameters of the generation before it starts."""
        if self.log_inference.isEnabledFor(logging.DEBUG):
            self.log_inference.debug(
                "inference start: "
                "prompt_tokens_amount=%s, "
                "do_sample=%s, "
                "max_length=%s, "
                "max_new_tokens=%s, "
                "temperature=%.2f, "
                "top_p=%.2f, top_k=%s, "
                "min_p=%.2f, repetition_penalty=%.2f, "
                "presence_penalty=%.2f, "
                "frequency_penalty=%.2f, "
                "media='%s'",
                prompt_tokens_amount, generation_config.do_sample, generation_config.max_length,
                generation_config.max_new_tokens, generation_config.temperature, generation_config.top_p,
                generation_config.top_k, generation_config.min_p, generation_config.repetition_penalty,
                generation_config.presence_penalty, generation_config.frequency_penalty, media.summary())
        else:
            self.log_inference.info("inference start, media='%s'", media.summary())

    def new_token_handler(self, prompt: str, request: Request, init_chat_events: bool,
                          interrupt_event: threading.Event | None = None,
                          config: TokenHandlerConfig | None = None, **handler_kwargs) -> TokenHandler:
        """Wire the shared stop conditions and build a token handler of one request."""
        is_client_gone = disconnect_probe(request)

        def is_stop():
            return (self.stop_signal.is_set() or self.closed.is_set() or is_client_gone()
                    or (interrupt_event is not None and interrupt_event.is_set()))

        return TokenHandler(tokenizer=self.tokenizer,
                            prompt=prompt,
                            parser=self.parser,
                            init_chat_events=init_chat_events,
                            is_stop=is_stop,
                            config=config if config is not None else self.handler_config,
                            **handler_kwargs,
                            )

    @abstractmethod
    def chunk_generator(self, prompt: str, generation_config: GenerationConfig, token_handler: TokenHandler,
                        media: MediaInputs, stats: dict | None = None) -> Iterable[ChatCompletionChunk]:
        """Run generation for the prepared prompt and stream chat completion chunks.

        Args:
            prompt: rendered prompt text, may contain OpenVINO media tags.
            generation_config: generation parameters of this call.
            token_handler: streaming token handler of the response.
            media: decoded image/video/audio inputs referenced by the prompt tags.
            stats: optional dict the engine may fill with pipeline facts (e.g. cached_tokens).
        """

    async def completions(self, body: completions_api.CompletionRequest, request: Request):
        """Run the legacy completions pipeline on top of the same chunk generator."""
        # a raw prompt is the client's own template, so special tokens are intended there,
        # but no media is attached to it and a media tag would only fail generation
        prompt = MEDIA_TAGS_ONLY.escape(body.prompt or "")

        # in the interrupt mode a new request stops the running one, so the device is
        # freed for the fresh request instead of being shared by two generations
        interrupt_event = self.begin_interruptible_request()

        generation_config = new_generation_config(self.generate_opts,
                                                  GenerationRequest.of_completion_request(body))

        # a completion prompt has no chat role events, so the handler runs in the
        # non-chat mode: tokens stream raw and no assistant-role check applies
        stop_strings = body_stop_strings(body)
        handler_config = (self.handler_config.model_copy(update={"stop_strings": stop_strings})
                          if stop_strings else self.handler_config)
        token_handler = self.new_token_handler(prompt, request,
                                               init_chat_events=False,
                                               interrupt_event=interrupt_event,
                                               config=handler_config)

        stream = is_stream_request(body)
        prompt_tokens_amount = get_tokens_size(self.tokenizer, prompt)
        over_limit_response = self.check_prompt_limit(max_length=generation_config.max_length,
                                                      encode_size=prompt_tokens_amount,
                                                      response_id=str(uuid.uuid4()))
        if over_limit_response:
            return await new_http_response_chat(stream, [over_limit_response])

        chunk_generator = self.chunk_generator(prompt=prompt, generation_config=generation_config,
                                               token_handler=token_handler, media=MediaInputs.empty())
        if interrupt_event is not None:
            chunk_generator = self.guard_generation(chunk_generator, interrupt_event)
        return await new_http_response_completions(stream, chunk_generator)

    def check_prompt_limit(self, max_length: int, encode_size: int, response_id: str) -> ChatCompletionChunk | None:
        """Return a length-stop chunk when the prompt does not fit, else None."""
        if encode_size >= max_length:
            return new_chat_completion_chunk(response_id=response_id, role=ROLE_ASSISTANT,
                                             model=self.config.model_name or "", finish_reason=LENGTH,
                                             content=f"prompt exceeds limit: {encode_size} >= {max_length}")
        return None


def make_union(chunk_generator: Iterable[ChatCompletionChunk]) -> tuple[
    Literal["stop", "length", "tool_calls", "content_filter"], str, str, list[ChoiceDeltaToolCall]]:
    """Aggregate chunks into finish reason, content, reasoning content and tool calls."""
    full_content = ""
    full_reasoning_content = ""
    full_tool_calls: list[ChoiceDeltaToolCall] = []
    finish_reason: Literal["stop", "length", "tool_calls", "content_filter"] = "stop"

    for chunk_data in chunk_generator:
        choices = chunk_data.choices
        if choices:
            raw_reason = choices[-1].finish_reason
            # legacy remote chunks finish tool calls with 'function_call' — same meaning as tool_calls
            finish_reason = "tool_calls" if raw_reason == "function_call" else (raw_reason or finish_reason)
            for choice in choices:
                delta = choice.delta
                delta_content = delta.content
                if delta_content:
                    full_content += delta_content
                # reasoning_content is an optional extra field (openai models use extra="allow"):
                # plain deltas never carry it and pydantic __getattr__ raises AttributeError
                delta_reasoning_content = getattr(delta, "reasoning_content", None)
                if delta_reasoning_content:
                    full_reasoning_content += delta_reasoning_content
                delta_tool_calls = delta.tool_calls
                if delta_tool_calls:
                    full_tool_calls += delta_tool_calls
    return finish_reason, full_content, full_reasoning_content, full_tool_calls


def is_disconnected(request: Request) -> bool:
    """Check with a short timeout whether the client connection is gone."""
    disconnected = False
    try:
        loop = request.app.state.main_loop
        disconnected = asyncio.run_coroutine_threadsafe(request.is_disconnected(), loop).result(0.1)
        if disconnected:
            log.debug("disconnected http request")
    except asyncio.TimeoutError:
        pass
        # log.debug(f"disconnected http request check timeout")
    return disconnected


def disconnect_probe(request: Request, interval: float = 0.25) -> Callable[[], bool]:
    """Throttled client-disconnect probe for the per-token stop check.

    is_disconnected() costs a roundtrip to the event loop; probing it on every token lets a busy
    loop stall the generation. The probe checks at most once per `interval` and latches the first
    positive result. stop_signal/closed are checked by the caller on every call regardless.
    """
    next_check = 0.0
    disconnected = False

    def probe() -> bool:
        nonlocal next_check, disconnected
        if disconnected:
            return True
        now = time.monotonic()
        if now < next_check:
            return False
        next_check = now + interval
        disconnected = is_disconnected(request)
        return disconnected

    return probe


def new_chat_history(messages: list[ChatCompletionMessageParam] | list[dict],
                     tools_raw: list[dict[str, Any]] | None = None) -> ChatHistory:
    """Build an openvino_genai.ChatHistory from request messages and tools."""
    chat_history = ChatHistory()
    for message in messages:
        model_dump = message.model_dump() if hasattr(message, "model_dump") else message
        chat_history.append(model_dump)
    if tools_raw:
        chat_history.set_tools(tools_raw)
    return chat_history


def is_function_tool(tool: Any) -> bool:
    """Return True when the tool entry is a function tool."""
    return getattr(tool, "type", None) == "function"


def get_function_parameters_by_name(tools: list[ChatCompletionFunctionToolParam] | None, is_veai: bool,
                                    is_fix_tool_type: bool = False) -> tuple[
    list[dict[str, Any]], dict[str, FunctionDefinitionParameters]]:
    """Split tools into raw dicts and a name-to-parameters map, applying the veai fix when asked."""
    function_parameters: dict[str, FunctionDefinitionParameters] = {}
    tools_raw: list[dict[str, Any]] = []
    is_fix = is_veai and is_fix_tool_type
    for tool in (tools or []):
        tool_ = veai_fix_tool_definition_optional_property_as_null_type(tool) if is_fix else tool
        tools_raw.append(tool_.model_dump(mode="json"))
        if is_function_tool(tool_):
            function = tool_.function
            parameters = function.parameters
            if parameters:
                # parameters = deepcopy(parameters)
                # for param_desc in parameters.values():
                #     if "description" in param_desc:
                #         del param_desc["description"]
                function_name = function.name
                function_parameters[function_name] = parameters
    return tools_raw, function_parameters


def stream_generator(chunk_generator: Iterable[BaseModel]) -> Iterable[str]:
    """Serialize chunks as SSE data lines, ending with the [DONE] sentinel."""
    for chunk in chunk_generator:
        yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
    yield "data: [DONE]\n\n"


def add_stop_signal(responses: list[ChatCompletionChunk], stop_signal: StopSignal):
    """Attach the finish reason to the last choice or append a final stop response."""
    choices = responses[-1].choices if responses else None
    finish_reason = get_finish_str(stop_signal)
    if choices:
        last_choice = choices[-1]
        last_choice.finish_reason = finish_reason
        log.debug("add finish_reason to the last choice, finish_reason=%s", finish_reason)
    else:
        log.debug("add stop message at the end, finish_reason=%s", finish_reason)
        responses.append(new_stop_response(finish_reason=finish_reason, role=None))
    return responses
