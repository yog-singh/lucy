"""The core's own normalised data types (ADR 0009).

Adapters translate model- and engine-specific formats into these types and back.
Nothing model-specific (chat templates, thinking tags, native audio formats) may
appear here.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    """Base for immutable core value types."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --- Messages and tools -------------------------------------------------------


class Role(StrEnum):
    """Who authored a message."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ToolCall(_Frozen):
    """A request from the LLM to run a tool with the given arguments."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolOutput(_Frozen):
    """What a tool returns. The orchestrator turns it into a `ToolResult`."""

    content: str
    is_error: bool = False


class ToolResult(_Frozen):
    """The outcome of running a tool, fed back to the LLM."""

    call_id: str
    content: str
    is_error: bool = False


class ToolSpec(_Frozen):
    """What the LLM is told about a tool: its name, purpose and JSON-schema parameters."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class Image(_Frozen):
    """A still image for a model that can see (ADR 0026): encoded bytes and their type."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", ser_json_bytes="base64", val_json_bytes="base64"
    )

    data: bytes = Field(repr=False)
    media_type: str = "image/jpeg"


class Message(_Frozen):
    """One message in the core's single conversation format.

    An assistant message may carry `tool_calls`; a tool message carries the
    `tool_call_id` it answers. A user message may carry `images` for a model that
    can see (ADR 0026); they are left out when a message is serialised (traces,
    logs), so a frame never reaches storage.
    """

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    images: tuple[Image, ...] = Field(default=(), exclude=True, repr=False)


class Risk(StrEnum):
    """Tool risk tier (ADR 0006). The orchestrator enforces it."""

    READ = "read"
    ACT = "act"
    DANGEROUS = "dangerous"


class FinishReason(StrEnum):
    """Why an LLM stopped generating, normalised across models."""

    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"


class LLMChunk(_Frozen):
    """One streamed piece of LLM output.

    Any combination of fields may be set. `tool_call` is only ever a *completed*
    call: adapters assemble partial tool-call deltas internally. `finish_reason`
    is set on the last chunk of a response.
    """

    text: str | None = None
    tool_call: ToolCall | None = None
    finish_reason: FinishReason | None = None


# --- Audio and speech ---------------------------------------------------------

#: Core input audio format: what STT adapters receive (16 kHz mono 16-bit PCM).
INPUT_SAMPLE_RATE: Final = 16_000
INPUT_CHANNELS: Final = 1
#: Core output audio format: what TTS adapters produce (24 kHz mono 16-bit PCM).
#: 24 kHz is the native rate of common neural TTS engines such as Kokoro.
OUTPUT_SAMPLE_RATE: Final = 24_000
OUTPUT_CHANNELS: Final = 1
#: All core audio is signed 16-bit little-endian PCM.
SAMPLE_WIDTH_BYTES: Final = 2


class AudioChunk(_Frozen):
    """Raw signed 16-bit little-endian PCM audio.

    Adapters resample to the core formats above; the core never resamples.
    Bytes are base64-encoded when serialised to JSON.
    """

    model_config = ConfigDict(
        frozen=True, extra="forbid", ser_json_bytes="base64", val_json_bytes="base64"
    )

    data: bytes
    sample_rate: int
    channels: int = 1

    @property
    def frames(self) -> int:
        """Number of sample frames (samples per channel); a trailing partial frame is ignored."""
        return len(self.data) // (SAMPLE_WIDTH_BYTES * self.channels)

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return self.frames / self.sample_rate if self.sample_rate > 0 else 0.0


class Transcript(_Frozen):
    """The text recognised from an utterance."""

    text: str
    language: str | None = None


# --- Memory -------------------------------------------------------------------


MemoryMode = Literal["full", "relevant"]
"""What memory a chat prompt carries (`[context] memory`, ADR 0030 section 5)."""


class MemoryContext(_Frozen):
    """What memory hands to the context builder for one turn.

    `profile` is the generated profile in the `"full"` mode and the short core (the
    user's name) in the `"relevant"` mode; the builder puts either in the profile
    section. `statement_ids` are the ids of `statements`, in the same order (empty
    when the context was built without them, e.g. in a test)."""

    profile: str = ""
    instructions: list[str] = Field(default_factory=list)
    statements: list[str] = Field(default_factory=list)
    statement_ids: list[int] = Field(default_factory=list)
    mode: MemoryMode = "full"
    #: The sensitivity tag of each of `statements` ("none", "health", "money",
    #: "relationships", or None when not classified); empty when not known.
    statement_sensitivities: list[str | None] = Field(default_factory=list)
    #: Statements the sensitivity gate kept out of this turn (ids only).
    withheld_ids: list[int] = Field(default_factory=list)
    #: Whether the query included the user's previous message (a follow-up).
    follow_up: bool = False


# --- Capabilities (ADR 0008) --------------------------------------------------


class LLMCaps(_Frozen):
    """What an LLM adapter's model supports.

    `residency`: the adapter can unload its model from the server, load it
    without generating, report its loaded size and pre-fill a prompt
    (`lucy.core.ports.ResidentLLM`), so Lucy can bound the server's memory
    (`lucy.core.residency`). Off unless an adapter declares it.
    """

    native_tools: bool
    json_schema: bool
    streaming: bool
    context_window: int = Field(gt=0)
    residency: bool = False


class Prefill(_Frozen):
    """What a pre-fill request (`ResidentLLM.prefill`) cost the server, when it says."""

    prompt_tokens: int | None = None
    cached_tokens: int | None = None


class PromptPrefix(_Frozen):
    """How the next turn's first model request will start: the `role` it goes to, its
    first `messages` (everything before the new user message) and the `tools` offered."""

    role: str
    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=list)


class STTCaps(_Frozen):
    """What an STT adapter supports."""

    streaming: bool


class TTSCaps(_Frozen):
    """What a TTS adapter supports. A non-streaming TTS is sent whole sentences.

    `languages` are the reply languages the voice can speak ("en", "hi"): the app
    asks the chat model for Hindi replies only when the configured voice lists "hi"
    (Devanagari, ADR 0024). Declare it on the class so it can be read without
    creating the adapter."""

    streaming: bool
    languages: frozenset[str] = frozenset({"en"})


class EmbedderCaps(_Frozen):
    """An embedder's vector size and model id; vectors are only comparable within one model."""

    dimensions: int = Field(gt=0)
    model: str
