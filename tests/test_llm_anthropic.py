"""Tests for the Anthropic Messages API adapter.

The canned streams follow the Messages API's server-sent events (`message_start`,
`content_block_start` / `_delta` / `_stop`, `message_delta`, `message_stop`),
served through a mock `httpx2` transport to the real SDK client. No request
leaves the machine.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel, Field

from lucy.adapters.llm_anthropic import AnthropicLLM
from lucy.adapters.llm_errors import LLMError
from lucy.adapters.llm_openai_compat import LLMError as ReexportedLLMError
from lucy.core import registry
from lucy.core.ports import LLM
from lucy.core.types import (
    FinishReason,
    Image,
    LLMChunk,
    Message,
    Role,
    ToolCall,
    ToolSpec,
)

MODEL = "claude-sonnet-5-5"
USER = [Message(role=Role.USER, content="hi")]
WEATHER = ToolSpec(
    name="get_weather",
    description="Get current weather for a city",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}},
)


# --- Canned events ------------------------------------------------------------


def message_start() -> dict[str, Any]:
    return {
        "type": "message_start",
        "message": {
            "id": "msg_01",
            "type": "message",
            "role": "assistant",
            "model": MODEL,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    }


def block_start(index: int, block: dict[str, Any]) -> dict[str, Any]:
    return {"type": "content_block_start", "index": index, "content_block": block}


def delta(index: int, payload: dict[str, Any]) -> dict[str, Any]:
    return {"type": "content_block_delta", "index": index, "delta": payload}


def block_stop(index: int) -> dict[str, Any]:
    return {"type": "content_block_stop", "index": index}


def text_block(index: int, *pieces: str) -> list[dict[str, Any]]:
    return [
        block_start(index, {"type": "text", "text": ""}),
        *(delta(index, {"type": "text_delta", "text": p}) for p in pieces),
        block_stop(index),
    ]


def tool_block(index: int, call_id: str, name: str, *parts: str) -> list[dict[str, Any]]:
    return [
        block_start(index, {"type": "tool_use", "id": call_id, "name": name, "input": {}}),
        *(delta(index, {"type": "input_json_delta", "partial_json": p}) for p in parts),
        block_stop(index),
    ]


def thinking_block(index: int, thought: str) -> list[dict[str, Any]]:
    return [
        block_start(index, {"type": "thinking", "thinking": "", "signature": ""}),
        delta(index, {"type": "thinking_delta", "thinking": thought}),
        delta(index, {"type": "signature_delta", "signature": "sig"}),
        block_stop(index),
    ]


def finish(reason: str, details: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return [
        {
            "type": "message_delta",
            "delta": {"stop_reason": reason, "stop_sequence": None, "stop_details": details},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    ]


def sse(*groups: dict[str, Any] | list[dict[str, Any]]) -> bytes:
    events: list[dict[str, Any]] = [message_start()]
    for group in groups:
        events.extend(group if isinstance(group, list) else [group])
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


Handler = Callable[[httpx2.Request], httpx2.Response]


def make_llm(handler: Handler | bytes, **options: Any) -> tuple[AnthropicLLM, list[dict[str, Any]]]:
    """An adapter whose requests are answered by `handler` (or a canned stream)."""
    bodies: list[dict[str, Any]] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        if isinstance(handler, bytes):
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, content=handler
            )
        return handler(request)

    options.setdefault("model", MODEL)
    return AnthropicLLM(transport=httpx2.MockTransport(record), **options), bodies


@pytest.fixture(autouse=True)
def fake_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the SDK a credential so it builds requests; the transport is mocked."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


async def collect(llm: AnthropicLLM, **kwargs: Any) -> list[LLMChunk]:
    kwargs.setdefault("messages", USER)
    return [c async for c in llm.stream(**kwargs)]


def texts(chunks: list[LLMChunk]) -> str:
    return "".join(c.text for c in chunks if c.text)


# --- Registry and options -----------------------------------------------------


def test_satisfies_protocol_and_is_registered() -> None:
    assert isinstance(AnthropicLLM(model=MODEL), LLM)
    assert registry.get("llm", "anthropic") is AnthropicLLM
    assert ReexportedLLMError is LLMError


def test_constructor_options() -> None:
    llm = registry.create("llm", "anthropic", model=MODEL, context_window=1_000_000)
    assert llm.capabilities.context_window == 1_000_000
    assert llm.capabilities.native_tools and llm.capabilities.json_schema
    assert llm.capabilities.streaming and not llm.capabilities.residency
    with pytest.raises(TypeError):
        registry.create("llm", "anthropic", model=MODEL, temperature=0.2)
    with pytest.raises(TypeError):
        registry.create("llm", "anthropic", model=MODEL, api_key="sk")


def test_unknown_thinking_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="thinking"):
        AnthropicLLM(model=MODEL, thinking="disabled")


# --- Request shape ------------------------------------------------------------


async def test_minimal_request_body() -> None:
    llm, bodies = make_llm(sse(text_block(0, "ok"), finish("end_turn")), cache=False)
    await collect(llm)
    assert bodies[0] == {
        "model": MODEL,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }


async def test_thinking_effort_and_cache_fields() -> None:
    llm, bodies = make_llm(
        sse(text_block(0, "ok"), finish("end_turn")),
        thinking="between_tools",
        effort="low",
        max_tokens=4000,
    )
    await collect(llm)
    body = bodies[0]
    assert body["thinking"] == {"type": "between_tools"}
    assert body["output_config"] == {"effort": "low"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["max_tokens"] == 4000


async def test_extra_is_merged_last() -> None:
    llm, bodies = make_llm(
        sse(text_block(0, "ok"), finish("end_turn")),
        extra={"max_tokens": 77, "inference_geo": "us", "some_new_field": {"x": 1}},
    )
    await collect(llm)
    assert bodies[0]["max_tokens"] == 77
    assert bodies[0]["inference_geo"] == "us"
    assert bodies[0]["some_new_field"] == {"x": 1}


async def test_system_split_and_mid_conversation_system_message() -> None:
    # The stable_prefix layout: stable system, history, latest user, per-turn block.
    messages = [
        Message(role=Role.SYSTEM, content="You are Lucy."),
        Message(role=Role.USER, content="earlier"),
        Message(role=Role.ASSISTANT, content="reply"),
        Message(role=Role.USER, content="now"),
        Message(role=Role.SYSTEM, content="Today is Friday."),
    ]
    llm, bodies = make_llm(sse(text_block(0, "ok"), finish("end_turn")))
    await collect(llm, messages=messages)
    assert bodies[0]["system"] == "You are Lucy."
    assert bodies[0]["messages"] == [
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "now"},
        {"role": "system", "content": "Today is Friday."},
    ]


async def test_mid_system_message_followed_by_assistant_turn_stays_a_system_entry() -> None:
    call = ToolCall(id="toolu_1", name="get_weather", arguments={"city": "Pune"})
    messages = [
        Message(role=Role.SYSTEM, content="persona"),
        Message(role=Role.USER, content="weather?"),
        Message(role=Role.SYSTEM, content="turn block"),
        Message(role=Role.ASSISTANT, content="", tool_calls=[call]),
        Message(role=Role.TOOL, content="31C", tool_call_id="toolu_1"),
    ]
    llm, bodies = make_llm(sse(text_block(0, "ok"), finish("end_turn")))
    await collect(llm, messages=messages, tools=[WEATHER])
    assert bodies[0]["messages"] == [
        {"role": "user", "content": "weather?"},
        {"role": "system", "content": "turn block"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Pune"},
                }
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "31C"}],
        },
    ]


async def test_misplaced_system_message_is_folded_into_the_user_message() -> None:
    messages = [
        Message(role=Role.SYSTEM, content="persona"),
        Message(role=Role.SYSTEM, content="more persona"),
        Message(role=Role.USER, content="one"),
        Message(role=Role.SYSTEM, content="note"),
        Message(role=Role.USER, content="two"),
    ]
    llm, bodies = make_llm(sse(text_block(0, "ok"), finish("end_turn")))
    await collect(llm, messages=messages)
    assert bodies[0]["system"] == [
        {"type": "text", "text": "persona"},
        {"type": "text", "text": "more persona"},
    ]
    assert bodies[0]["messages"] == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "note"}],
        },
        {"role": "user", "content": "two"},
    ]


async def test_system_message_after_an_assistant_turn_becomes_a_user_message() -> None:
    messages = [
        Message(role=Role.USER, content="one"),
        Message(role=Role.ASSISTANT, content="reply"),
        Message(role=Role.SYSTEM, content="note"),
    ]
    llm, bodies = make_llm(sse(text_block(0, "ok"), finish("end_turn")))
    await collect(llm, messages=messages)
    assert "system" not in bodies[0]
    assert bodies[0]["messages"][-1] == {"role": "user", "content": "note"}


async def test_consecutive_tool_results_share_one_user_message() -> None:
    calls = [
        ToolCall(id="toolu_a", name="get_weather", arguments={"city": "Pune"}),
        ToolCall(id="toolu_b", name="get_weather", arguments={"city": "Goa"}),
    ]
    messages = [
        Message(role=Role.USER, content="both?"),
        Message(role=Role.ASSISTANT, content="Checking.", tool_calls=calls),
        Message(role=Role.TOOL, content="31C", tool_call_id="toolu_a"),
        Message(role=Role.TOOL, content="29C", tool_call_id="toolu_b"),
    ]
    llm, bodies = make_llm(sse(text_block(0, "ok"), finish("end_turn")))
    await collect(llm, messages=messages, tools=[WEATHER])
    wire = bodies[0]["messages"]
    assert wire[1]["content"][0] == {"type": "text", "text": "Checking."}
    assert [b["type"] for b in wire[1]["content"]] == ["text", "tool_use", "tool_use"]
    assert wire[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_a", "content": "31C"},
            {"type": "tool_result", "tool_use_id": "toolu_b", "content": "29C"},
        ],
    }
    assert len(wire) == 3
    assert bodies[0]["tools"] == [
        {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "input_schema": WEATHER.parameters,
        }
    ]


async def test_tool_message_without_call_id_raises() -> None:
    llm, _ = make_llm(sse(finish("end_turn")))
    with pytest.raises(ValueError, match="tool_call_id"):
        await collect(llm, messages=[*USER, Message(role=Role.TOOL, content="x")])


async def test_images_become_base64_blocks() -> None:
    image = Image(data=b"\xff\xd8jpeg", media_type="image/jpeg")
    messages = [
        Message(role=Role.USER, content="before"),
        Message(role=Role.USER, content="what is this?", images=(image,)),
    ]
    llm, bodies = make_llm(sse(text_block(0, "a cat"), finish("end_turn")))
    await collect(llm, messages=messages)
    wire = bodies[0]["messages"]
    assert wire[0] == {"role": "user", "content": "before"}
    assert wire[1]["content"] == [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9hqcGVn"},
        },
        {"type": "text", "text": "what is this?"},
    ]


class Reply(BaseModel):
    answer: str = Field(max_length=200)
    score: int = Field(ge=0, le=10)
    tags: list[str] = Field(min_length=2)


async def test_response_schema_request_shape() -> None:
    llm, bodies = make_llm(sse(text_block(0, '{"answer": "x"}'), finish("end_turn")), effort="low")
    schema = Reply.model_json_schema()
    await collect(llm, response_schema=schema)
    output_config = bodies[0]["output_config"]
    assert output_config["effort"] == "low"
    fmt = output_config["format"]
    assert fmt["type"] == "json_schema"
    sent = fmt["schema"]
    assert sent["additionalProperties"] is False
    assert set(sent["properties"]) == {"answer", "score", "tags"}
    assert "maxLength" not in sent["properties"]["answer"]
    assert "minimum" not in sent["properties"]["score"]
    assert "maximum" not in sent["properties"]["score"]
    assert "minItems" not in sent["properties"]["tags"]
    assert sent["required"] == schema["required"]
    assert "additionalProperties" not in schema  # the caller's schema is not changed


async def test_nested_schema_objects_are_closed() -> None:
    class Inner(BaseModel):
        minimum: int  # a property named like a keyword is kept

    class Outer(BaseModel):
        inner: Inner
        maybe: Inner | None = None

    llm, bodies = make_llm(sse(text_block(0, "{}"), finish("end_turn")))
    await collect(llm, response_schema=Outer.model_json_schema())
    sent = bodies[0]["output_config"]["format"]["schema"]
    assert sent["$defs"]["Inner"]["additionalProperties"] is False
    assert "minimum" in sent["$defs"]["Inner"]["properties"]


async def test_response_schema_without_capability_raises() -> None:
    llm, _ = make_llm(sse(finish("end_turn")), json_schema=False)
    with pytest.raises(LLMError, match="json_schema"):
        await collect(llm, response_schema={"type": "object"})


async def test_tools_without_native_support_raise() -> None:
    llm, _ = make_llm(sse(finish("end_turn")), native_tools=False)
    with pytest.raises(LLMError, match="native_tools"):
        await collect(llm, tools=[WEATHER])


# --- Stream parsing -----------------------------------------------------------


async def test_text_streaming() -> None:
    llm, _ = make_llm(sse(text_block(0, "Hello", ", how", " are you?"), finish("end_turn")))
    chunks = await collect(llm)
    assert texts(chunks) == "Hello, how are you?"
    assert chunks[-1] == LLMChunk(finish_reason=FinishReason.STOP)


async def test_thinking_blocks_are_ignored() -> None:
    llm, _ = make_llm(
        sse(thinking_block(0, "secret reasoning"), text_block(1, "Answer."), finish("end_turn"))
    )
    chunks = await collect(llm)
    assert texts(chunks) == "Answer."
    assert all("secret" not in (c.text or "") for c in chunks)


async def test_tool_call_assembled_across_deltas() -> None:
    llm, _ = make_llm(
        sse(
            text_block(0, "Let me check."),
            tool_block(1, "toolu_1", "get_weather", '{"ci', 'ty": "Pu', 'ne"}'),
            tool_block(2, "toolu_2", "get_weather", ""),
            finish("tool_use"),
        )
    )
    chunks = await collect(llm, tools=[WEATHER])
    calls = [c.tool_call for c in chunks if c.tool_call]
    assert calls == [
        ToolCall(id="toolu_1", name="get_weather", arguments={"city": "Pune"}),
        ToolCall(id="toolu_2", name="get_weather", arguments={}),
    ]
    assert texts(chunks) == "Let me check."
    assert chunks[-1].finish_reason is FinishReason.TOOL_CALLS


@pytest.mark.parametrize("parts", [('{"city": ',), ("[1, 2]",)])
async def test_bad_tool_input_raises(parts: tuple[str, ...]) -> None:
    llm, _ = make_llm(sse(tool_block(0, "toolu_1", "get_weather", *parts), finish("tool_use")))
    with pytest.raises(LLMError, match="get_weather|tool input"):
        await collect(llm, tools=[WEATHER])


@pytest.mark.parametrize(
    ("wire", "expected"),
    [
        ("end_turn", FinishReason.STOP),
        ("stop_sequence", FinishReason.STOP),
        ("tool_use", FinishReason.TOOL_CALLS),
        ("max_tokens", FinishReason.LENGTH),
    ],
)
async def test_finish_reason_mapping(wire: str, expected: FinishReason) -> None:
    llm, _ = make_llm(sse(text_block(0, "x"), finish(wire)))
    chunks = await collect(llm)
    assert [c.finish_reason for c in chunks if c.finish_reason] == [expected]


async def test_refusal_raises_with_category() -> None:
    details = {"type": "refusal", "category": "cyber", "explanation": "no"}
    llm, _ = make_llm(sse(text_block(0, "I"), finish("refusal", details)))
    with pytest.raises(LLMError, match="cyber"):
        await collect(llm)


async def test_pause_turn_raises() -> None:
    llm, _ = make_llm(sse(text_block(0, "x"), finish("pause_turn")))
    with pytest.raises(LLMError, match="pause_turn"):
        await collect(llm)


async def test_truncated_stream_raises() -> None:
    llm, _ = make_llm(sse(text_block(0, "x")))
    with pytest.raises(LLMError, match="ended before"):
        await collect(llm)


# --- Errors -------------------------------------------------------------------


def error_response(status: int, kind: str, message: str) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status, json={"type": "error", "error": {"type": kind, "message": message}}
        )

    return handler


async def test_authentication_error_is_actionable() -> None:
    llm, _ = make_llm(error_response(401, "authentication_error", "invalid x-api-key"))
    with pytest.raises(LLMError, match="ant auth login") as info:
        await collect(llm)
    assert "invalid x-api-key" in str(info.value)
    assert "test-key" not in str(info.value)


async def test_not_found_names_the_model() -> None:
    llm, _ = make_llm(error_response(404, "not_found_error", "model: nope"), model="nope")
    with pytest.raises(LLMError, match="'nope'"):
        await collect(llm)


async def test_bad_request_includes_the_api_message() -> None:
    llm, _ = make_llm(error_response(400, "invalid_request_error", "thinking.type is wrong"))
    with pytest.raises(LLMError, match="HTTP 400.*thinking.type is wrong"):
        await collect(llm)


async def test_error_event_mid_stream_raises() -> None:
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    body = sse(text_block(0, "x")) + f"event: error\ndata: {json.dumps(error)}\n\n".encode()
    llm, _ = make_llm(body)
    with pytest.raises(LLMError, match="Overloaded"):
        await collect(llm)


async def test_missing_credentials_are_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_PROFILE", raising=False)
    monkeypatch.delenv("ANTHROPIC_CONFIG_DIR", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("HOME", "/nonexistent-lucy-test-home")
    llm, bodies = make_llm(sse(text_block(0, "x"), finish("end_turn")))
    with pytest.raises(LLMError, match="ant auth login"):
        await collect(llm)
    assert bodies == []  # nothing was sent


def test_broken_sign_in_profile_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", "/nonexistent-lucy-test-home")
    with pytest.raises(LLMError, match="ant auth login"):
        AnthropicLLM(model=MODEL)


async def test_aclose() -> None:
    llm, _ = make_llm(sse(finish("end_turn")))
    await llm.aclose()
    with pytest.raises(LLMError, match="closed"):
        await collect(llm)
