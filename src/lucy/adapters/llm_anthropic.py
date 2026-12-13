"""LLM adapter for the Anthropic Messages API (Claude), through the official `anthropic` SDK.

Streams with `AsyncAnthropic().messages.stream`. Every provider quirk stays in
here (ADR 0009): the core's messages are translated to the Messages API's
content blocks, tool-input JSON deltas are assembled into complete calls, and
stop reasons are mapped onto the core's `FinishReason`.

Credentials are resolved by the SDK's zero-argument client: `ANTHROPIC_API_KEY`,
`ANTHROPIC_AUTH_TOKEN`, or the profile `ant auth login` saved. There is no
`api_key` option, so no key ends up in `lucy.toml`, and none is ever logged.

Message translation:

- Leading system messages become the top-level `system`. A system message later
  in the list (the per-turn block of the `stable_prefix` layout, ADR 0009's
  context builder) is sent as a mid-conversation `{"role": "system"}` entry,
  which Claude Sonnet 5.5 accepts without a beta header. The API wants it right
  after a user message and either last or followed by an assistant turn; where
  that does not hold, its text is folded into the preceding user message as a
  text block instead (or sent as a user message of its own when an assistant
  message precedes it).
- Tool messages become `tool_result` blocks; consecutive ones share one user
  message, as the API expects for parallel calls.
- Assistant tool calls become `tool_use` blocks after the message's text.
- Images become base64 `image` blocks before the text. Messages without images
  keep their plain-string content, so the cached prefix stays byte-identical.

Response schemas are sent as `output_config.format` (`json_schema`). Structured
outputs need `additionalProperties: false` on every object and reject numeric
and string-length constraints, so the schema is rewritten here: every object
gets `additionalProperties: false`, and `minimum`, `maximum`,
`exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `minLength`, `maxLength`,
`maxItems` and a `minItems` above 1 are dropped. The caller still validates the
reply against its own model, so the dropped constraints are checked there.

Limitation: thinking blocks are neither shown nor replayed. The core `Message`
has no field for them, so they are skipped in the stream and an assistant turn
goes back without them; the model then runs that later turn without its earlier
reasoning (the API accepts this). With `thinking = "between_tools"`, the short
notes the model writes between tool calls arrive as thinking blocks too and are
likewise dropped.

A declined request (`stop_reason == "refusal"`, HTTP 200) raises `LLMError`
naming the `stop_details` category, as does `pause_turn` (Lucy offers no
server-side tools, so a paused turn is unexpected). There is no residency
support: the model is not Lucy's to load or unload.
"""

from __future__ import annotations

import base64
import copy
import functools
import inspect
import json
import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from lucy.adapters.llm_errors import LLMError
from lucy.core import registry
from lucy.core.types import (
    FinishReason,
    Image,
    LLMCaps,
    LLMChunk,
    Message,
    Role,
    ToolCall,
    ToolSpec,
)

if TYPE_CHECKING:
    import anthropic
    import httpx2

logger = logging.getLogger(__name__)

THINKING_MODES: Final = frozenset({"between_tools"})
"""Values accepted for the `thinking` option (None leaves thinking adaptive)."""

_FINISH_REASONS: Final[dict[str, FinishReason]] = {
    "end_turn": FinishReason.STOP,
    "stop_sequence": FinishReason.STOP,
    "tool_use": FinishReason.TOOL_CALLS,
    "max_tokens": FinishReason.LENGTH,
    "model_context_window_exceeded": FinishReason.LENGTH,
}

_SIGN_IN: Final = "run `ant auth login`, or set ANTHROPIC_API_KEY"


@functools.cache
def _stream_params() -> frozenset[str]:
    """Request fields the SDK's `messages.stream` takes as keywords; others go in `extra_body`."""
    from anthropic.resources.messages import AsyncMessages

    names = frozenset(inspect.signature(AsyncMessages.stream).parameters)
    return names - {"self", "extra_headers", "extra_query", "extra_body", "timeout"}


# --- Schema rewriting ---------------------------------------------------------

_DROPPED_KEYWORDS: Final = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "maxItems",
    }
)
_SCHEMA_MAPS: Final = frozenset({"properties", "$defs", "definitions", "patternProperties"})
"""Keywords whose value maps names to schemas (the names are not keywords)."""
_LITERALS: Final = frozenset({"default", "const", "enum", "examples"})
"""Keywords whose value is data, not a schema."""


def _strict_schema(schema: Any) -> Any:
    """`schema` rewritten for structured outputs (see the module docstring)."""
    if isinstance(schema, list):
        return [_strict_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _DROPPED_KEYWORDS:
            continue
        if key == "minItems" and isinstance(value, int) and value > 1:
            continue
        if key in _LITERALS:
            out[key] = copy.deepcopy(value)
        elif key in _SCHEMA_MAPS and isinstance(value, dict):
            out[key] = {name: _strict_schema(sub) for name, sub in value.items()}
        else:
            out[key] = _strict_schema(value)
    if out.get("type") == "object" or "properties" in out:
        out["additionalProperties"] = False
    return out


# --- Wire format --------------------------------------------------------------


def _image_block(image: Image) -> dict[str, Any]:
    data = base64.b64encode(image.data).decode("ascii")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": image.media_type, "data": data},
    }


def _user_content(message: Message) -> str | list[dict[str, Any]]:
    if not message.images:
        return message.content
    blocks = [_image_block(image) for image in message.images]
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    return blocks


def _assistant_content(message: Message) -> str | list[dict[str, Any]]:
    if not message.tool_calls:
        return message.content
    blocks: list[dict[str, Any]] = []
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    blocks.extend(
        {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
        for call in message.tool_calls
    )
    return blocks


def _is_tool_results(wire: dict[str, Any]) -> bool:
    content = wire["content"]
    return (
        wire["role"] == "user"
        and isinstance(content, list)
        and all(block.get("type") == "tool_result" for block in content)
    )


def _append_text(wire: dict[str, Any], text: str) -> None:
    """Add `text` to the user message `wire` as a text block after its content."""
    content = wire["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}] if content else []
    wire["content"] = [*content, {"type": "text", "text": text}]


def _to_wire(
    messages: Sequence[Message],
) -> tuple[str | list[dict[str, Any]] | None, list[dict[str, Any]]]:
    """The top-level `system` and the `messages` array for `messages`."""
    start = 0
    leading: list[str] = []
    while start < len(messages) and messages[start].role is Role.SYSTEM:
        if messages[start].content:
            leading.append(messages[start].content)
        start += 1
    system: str | list[dict[str, Any]] | None = None
    if len(leading) == 1:
        system = leading[0]
    elif leading:
        system = [{"type": "text", "text": text} for text in leading]

    wire: list[dict[str, Any]] = []
    index = start
    while index < len(messages):
        message = messages[index]
        index += 1
        if message.role is Role.SYSTEM:
            # Merge a run of later system messages, then place it (see the module docstring).
            texts = [message.content] if message.content else []
            while index < len(messages) and messages[index].role is Role.SYSTEM:
                if messages[index].content:
                    texts.append(messages[index].content)
                index += 1
            if not texts:
                continue
            text = "\n\n".join(texts)
            after_user = bool(wire) and wire[-1]["role"] == "user"
            next_ok = index == len(messages) or messages[index].role is Role.ASSISTANT
            if after_user and next_ok:
                wire.append({"role": "system", "content": text})
            elif after_user:
                _append_text(wire[-1], text)
            else:
                wire.append({"role": "user", "content": text})
        elif message.role is Role.USER:
            wire.append({"role": "user", "content": _user_content(message)})
        elif message.role is Role.ASSISTANT:
            wire.append({"role": "assistant", "content": _assistant_content(message)})
        elif message.role is Role.TOOL:
            if message.tool_call_id is None:
                raise ValueError("a tool message needs a tool_call_id")
            result = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
            }
            if wire and _is_tool_results(wire[-1]):
                wire[-1]["content"].append(result)
            else:
                wire.append({"role": "user", "content": [result]})
    return system, wire


def _tool_to_wire(tool: ToolSpec) -> dict[str, Any]:
    return {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}


def _api_message(exc: anthropic.APIStatusError) -> str:
    """The API's own error message from a failed request."""
    body = exc.body
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    return exc.message


# --- Stream assembly ----------------------------------------------------------


@dataclass
class _PartialCall:
    id: str
    name: str
    parts: list[str] = field(default_factory=list)

    def complete(self) -> ToolCall:
        raw = "".join(self.parts).strip() or "{}"
        try:
            arguments = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError(
                f"model returned invalid JSON input for tool {self.name!r}: {raw[:200]!r}"
            ) from exc
        if not isinstance(arguments, dict):
            raise LLMError(f"model returned non-object input for tool {self.name!r}: {arguments!r}")
        return ToolCall(id=self.id, name=self.name, arguments=arguments)


# --- Adapter ------------------------------------------------------------------


@registry.register("llm", "anthropic")
class AnthropicLLM:
    """A Claude model served over the Anthropic Messages API.

    Options come from config. `effort` is sent as `output_config.effort`
    (`low`, `medium`, `high`, `xhigh`, `max`; unset leaves the model's
    default). `thinking` unset leaves thinking adaptive; `"between_tools"`
    turns it off on Claude Sonnet 5.5 (accepted only at effort `high` or
    below). `cache` sets top-level `cache_control` so the API caches the
    longest stable prefix. There is no sampling option: Claude Sonnet 5.5
    rejects non-default `temperature`. `extra` is merged into every request
    last (it wins over the adapter's own fields). `transport` is for tests:
    an `httpx2` async transport for the SDK's HTTP client.
    """

    def __init__(
        self,
        *,
        model: str,
        max_tokens: int = 1024,
        effort: str | None = None,
        thinking: str | None = None,
        context_window: int = 200_000,
        native_tools: bool = True,
        json_schema: bool = True,
        cache: bool = True,
        timeout: float = 120,
        extra: dict[str, Any] | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> None:
        import anthropic  # deferred: the SDK takes about 0.4 s to import

        if thinking is not None and thinking not in THINKING_MODES:
            raise ValueError(
                f"thinking must be unset (adaptive) or one of {sorted(THINKING_MODES)}, "
                f"not {thinking!r}"
            )
        self.model = model
        self.capabilities = LLMCaps(
            native_tools=native_tools,
            json_schema=json_schema,
            streaming=True,
            context_window=context_window,
        )
        self._max_tokens = max_tokens
        self._effort = effort
        self._thinking = thinking
        self._cache = cache
        self._timeout = timeout
        self._extra = dict(extra or {})
        http_client = (
            anthropic.DefaultAsyncHttpxClient(transport=transport)
            if transport is not None
            else None
        )
        try:
            self._client = anthropic.AsyncAnthropic(
                timeout=anthropic.Timeout(timeout, connect=min(timeout, 10.0)),
                http_client=http_client,
            )
        except anthropic.CredentialsError as exc:
            # A broken sign-in profile (missing or unsafe config file) fails here.
            raise LLMError(f"no working Anthropic credentials ({exc}); {_SIGN_IN}") from exc

    async def aclose(self) -> None:
        """Close the SDK client."""
        await self._client.close()

    def _request_body(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        system, wire = _to_wire(messages)
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "messages": wire,
        }
        if system is not None:
            body["system"] = system
        if tools:
            body["tools"] = [_tool_to_wire(t) for t in tools]
        output_config: dict[str, Any] = {}
        if self._effort is not None:
            output_config["effort"] = self._effort
        if response_schema is not None:
            output_config["format"] = {
                "type": "json_schema",
                "schema": _strict_schema(response_schema),
            }
        if output_config:
            body["output_config"] = output_config
        if self._thinking is not None:
            body["thinking"] = {"type": self._thinking}
        if self._cache:
            body["cache_control"] = {"type": "ephemeral"}
        body.update(self._extra)
        return body

    async def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> AsyncIterator[LLMChunk]:
        """Stream the response to `messages` as core `LLMChunk`s; see the `LLM` port."""
        if self._client.is_closed():
            raise LLMError(f"the LLM adapter for {self.model!r} has been closed")
        if tools and not self.capabilities.native_tools:
            raise LLMError(
                "tools were passed but native_tools is off; "
                "prompt-based tool calling is not implemented yet"
            )
        if response_schema is not None and not self.capabilities.json_schema:
            raise LLMError(
                f"a response schema was passed but json_schema is off for model {self.model!r}; "
                "use LLMGateway.generate, which falls back to prompting, or enable json_schema"
            )
        body = self._request_body(messages, tools, response_schema)
        import anthropic

        params = _stream_params()
        known = {k: v for k, v in body.items() if k in params}
        unknown = {k: v for k, v in body.items() if k not in params}
        model = self.model
        try:
            async with self._client.messages.stream(**known, extra_body=unknown or None) as events:
                async for chunk in self._parse(events):
                    yield chunk
        except anthropic.AuthenticationError as exc:
            raise LLMError(
                f"no working Anthropic credentials (HTTP 401: {_api_message(exc)}); {_SIGN_IN}"
            ) from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMError(
                f"the Anthropic credentials in use may not call model {model!r} "
                f"(HTTP 403: {_api_message(exc)}); check the workspace or key permissions "
                "in the Claude Console"
            ) from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(
                f"the Anthropic API does not know model {model!r} (HTTP 404: "
                f"{_api_message(exc)}); check the model name in [llm.roles]"
            ) from exc
        except anthropic.RateLimitError as exc:
            raise LLMError(
                f"the Anthropic API is still rate limiting model {model!r} after retries "
                f"(HTTP 429: {_api_message(exc)}); wait a minute, or check the usage limits "
                "in the Claude Console"
            ) from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code == 200:
                # An error event in the middle of a stream.
                raise LLMError(
                    f"the Anthropic API reported an error mid-stream for model {model!r} "
                    f"({exc.type or 'unknown'}): {_api_message(exc)}"
                ) from exc
            raise LLMError(
                f"the Anthropic API returned HTTP {exc.status_code} for model {model!r} "
                f"({exc.type or 'unknown'}): {_api_message(exc)}"
            ) from exc
        except anthropic.APITimeoutError as exc:
            raise LLMError(
                f"the Anthropic API did not respond within {self._timeout:g}s (model {model!r})"
            ) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(
                f"cannot reach the Anthropic API; check the network connection ({exc})"
            ) from exc
        except anthropic.CredentialsError as exc:
            raise LLMError(f"no working Anthropic credentials ({exc}); {_SIGN_IN}") from exc
        except TypeError as exc:
            # The SDK raises a bare TypeError when it finds no credentials at all.
            if "authentication" not in str(exc):
                raise
            raise LLMError(f"no Anthropic credentials found; {_SIGN_IN}") from exc
        except ValueError as exc:
            # The SDK's stream accumulator raises ValueError on tool input it cannot parse.
            raise LLMError(f"model {model!r} returned malformed tool input: {exc}") from exc

    async def _parse(self, events: AsyncIterator[Any]) -> AsyncIterator[LLMChunk]:
        calls: dict[int, _PartialCall] = {}
        made_calls = False
        stop_reason: str | None = None
        stop_details: Any = None
        async for event in events:
            kind = event.type
            if kind == "content_block_start":
                block = event.content_block
                if block.type == "tool_use":
                    calls[event.index] = _PartialCall(id=block.id, name=block.name)
                elif block.type == "text" and block.text:
                    yield LLMChunk(text=block.text)
                # Thinking and other blocks are dropped (see the module docstring).
            elif kind == "content_block_delta":
                delta = event.delta
                if delta.type == "text_delta":
                    if delta.text:
                        yield LLMChunk(text=delta.text)
                elif delta.type == "input_json_delta":
                    call = calls.get(event.index)
                    if call is not None:
                        call.parts.append(delta.partial_json)
            elif kind == "content_block_stop":
                call = calls.pop(event.index, None)
                if call is not None:
                    made_calls = True
                    yield LLMChunk(tool_call=call.complete())
            elif kind == "message_delta":
                if event.delta.stop_reason is not None:
                    stop_reason = event.delta.stop_reason
                    stop_details = getattr(event.delta, "stop_details", None)
            # message_start, message_stop and the SDK's derived events
            # ("text", "input_json", "thinking", ...) carry nothing new.
        if stop_reason is None:
            raise LLMError(
                f"the Anthropic stream for model {self.model!r} ended before the response "
                "was complete"
            )
        if stop_reason == "refusal":
            category = getattr(stop_details, "category", None)
            raise LLMError(
                f"model {self.model!r} declined the request (refusal category: "
                f"{category or 'not given'})"
            )
        if stop_reason == "pause_turn":
            raise LLMError(
                f"model {self.model!r} paused its turn (pause_turn), which only server-side "
                "tools cause; Lucy offers none"
            )
        if calls:
            names = ", ".join(repr(c.name) for c in calls.values())
            raise LLMError(f"the Anthropic stream ended inside tool call(s) {names}")
        reason = _FINISH_REASONS.get(stop_reason)
        if reason is None:
            logger.warning(
                "model %r stopped with unknown reason %r; treating it as a normal stop",
                self.model,
                stop_reason,
            )
            reason = FinishReason.STOP
        if made_calls and reason is FinishReason.STOP:
            reason = FinishReason.TOOL_CALLS
        yield LLMChunk(finish_reason=reason)
