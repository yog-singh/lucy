"""Typed, immutable events: every input to and output from the core (ADR 0003).

The persisted event stream is the episode log, so these classes are a long-lived
schema. Each concrete event has a unique `type` literal used as the JSON
discriminator.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from lucy.core.types import ToolCall, ToolResult


def _new_id() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(UTC)


class Event(BaseModel):
    """Base for all events. Not used directly; subclasses fix `type`.

    `schema_version` is the version of this event type's schema. It is bumped
    when the type's fields change incompatibly, so persisted events can be
    migrated. JSON without it parses as version 1.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    schema_version: int = 1
    id: str = Field(default_factory=_new_id)
    ts: AwareDatetime = Field(default_factory=_now)
    session_id: str
    turn_id: str | None = None

    @field_validator("ts")
    @classmethod
    def _to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)


# --- Inbound ------------------------------------------------------------------


class SeenFace(BaseModel):
    """An enrolled person recognised in a glance, with the match's similarity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    score: float


class Seen(BaseModel):
    """Who the camera saw in the glance at the start of a voice turn (ADR 0026, stage 3).

    `people` are the recognised, enrolled people; `unknown` counts the faces that
    matched nobody. No image or embedding is kept. A face match is a tag, never an
    authorisation: a photo matches like the person, so nothing may gate an action,
    a tool, a confirmation or memory on it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    people: tuple[SeenFace, ...] = ()
    unknown: int = Field(default=0, ge=0)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.people]


class UserMessage(Event):
    """The user said or typed something.

    `source` is how it reached Lucy: typed, spoken, or a correction the user made
    with a memory tool (`lucy memory correct`), which is logged as a message so
    that the episode log stays the source of truth for what the user said.
    """

    type: Literal["user_message"] = "user_message"
    text: str
    source: Literal["text", "voice", "correction"] = "text"
    speaker: str | None = None
    """Voice only: the enrolled speaker the voice matched, or None (unknown, not
    identified, or typed). A label for later analysis, never an authorisation; the
    prompt, history, memory and tools ignore it (ADR 0021)."""
    speaker_score: float | None = None
    """The best match's score, when identification ran."""
    audio_path: str | None = None
    """The utterance clip, relative to the workspace, while it is kept."""
    audio_s: float | None = None
    """Length of the utterance audio in seconds (voice only)."""
    seen: Seen | None = None
    """Voice only, with `[vision] glance`: who the camera saw as the user finished
    speaking, or None when no glance ran or it was not ready in time (ADR 0026,
    stage 3). The chat model is told the names for this turn only. A tag, never an
    authorisation: memory, confirmations and tools must not act on it."""


class Interrupt(Event):
    """Cancel the running turn (barge-in)."""

    type: Literal["interrupt"] = "interrupt"


class PlaybackInterrupted(Event):
    """Spoken playback of a turn's reply was cut short (ADR 0016).

    Published by a voice client when the user stops Lucy while she is speaking
    (or thinking). `spoken_text` is the reply text actually heard: whole
    sentences played plus an approximate part of the sentence in progress, for
    the turn's final LLM step. The orchestrator only persists it; rebuilding the
    conversation replaces that turn's reply with `spoken_text`
    (`lucy.core.history.events_to_messages`).
    """

    type: Literal["playback_interrupted"] = "playback_interrupted"
    spoken_text: str


class TimerFired(Event):
    """A scheduled timer elapsed; lets Lucy start a turn on her own."""

    type: Literal["timer_fired"] = "timer_fired"
    name: str
    payload: dict[str, Any] = Field(default_factory=dict)


class ClientConnected(Event):
    """A client attached to the session."""

    type: Literal["client_connected"] = "client_connected"
    client_id: str


# --- Outbound -----------------------------------------------------------------


class TextDelta(Event):
    """A piece of assistant text as it streams from the LLM."""

    type: Literal["text_delta"] = "text_delta"
    text: str


class SentenceReady(Event):
    """A complete sentence of assistant text, ready for TTS."""

    type: Literal["sentence_ready"] = "sentence_ready"
    text: str


class ToolStarted(Event):
    """A tool call is about to run."""

    type: Literal["tool_started"] = "tool_started"
    call: ToolCall


class ToolFinished(Event):
    """A tool call finished, successfully or not."""

    type: Literal["tool_finished"] = "tool_finished"
    result: ToolResult


class AssistantMessage(Event):
    """The assistant's complete output for one LLM step.

    Emitted once per LLM step, after its streaming finishes, so the conversation
    can be rebuilt from the log as UserMessage / AssistantMessage / ToolFinished
    without stitching `TextDelta` fragments. `text` is the text actually
    delivered; on interruption, only the part that was delivered.
    """

    type: Literal["assistant_message"] = "assistant_message"
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    interrupted: bool = False


class ConfirmationRequested(Event):
    """A dangerous tool call is waiting for the user's yes (ADR 0006).

    Persisted. `call` is the exact call the model made; only it can run, and only
    if the user's very next message in this session confirms it before
    `expires_at`. `question` is the tool's preview, which is what the user was
    asked (`lucy.core.confirm`).

    `private_sources` is set when the private-data guard asked (ADR 0022): the
    private sources then visible to the model, which the question names. The call
    may be of a tool that is not dangerous.
    """

    type: Literal["confirmation_requested"] = "confirmation_requested"
    call: ToolCall
    question: str
    expires_at: AwareDatetime
    private_sources: list[str] = Field(default_factory=list)

    @field_validator("expires_at")
    @classmethod
    def _expiry_to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)


ConfirmationOutcome = Literal[
    "confirmed", "declined", "superseded", "expired", "unheard", "changed", "not_owner"
]
"""`not_owner` (ADR 0027): a guest's turn came next, and a guest cannot answer a question
asked in the owner's turn; the request is cancelled and nothing runs."""


class ConfirmationResolved(Event):
    """What became of a `ConfirmationRequested` (`request_id` is its event id).

    Written before the tool runs, so a crash can lose a run but never repeat one.
    """

    type: Literal["confirmation_resolved"] = "confirmation_resolved"
    request_id: str
    outcome: ConfirmationOutcome


class TurnEnded(Event):
    """A turn is over. `error` is set when `reason` is "error"."""

    type: Literal["turn_ended"] = "turn_ended"
    reason: Literal["completed", "interrupted", "error"]
    error: str | None = None


# --- Records ------------------------------------------------------------------


class ToolsConfigured(Event):
    """The names of the tools the orchestrator was configured with, from this point
    of the log on (ADR 0025, amendment 2026-11-17).

    Written at the start of a turn, before its `UserMessage`, when the session's
    latest record in the window of history differs or there is none: all configured
    tools, not the subset offered on a step. Persisted, never published on the bus,
    and never a message: history, memory extraction and clients ignore it. Used to
    leave out of the prompt exchanges that a newly configured tool made stale
    (`lucy.core.toolchanges`).
    """

    type: Literal["tools_configured"] = "tools_configured"
    names: tuple[str, ...]


PresenceRole = Literal["owner", "guest"]
"""Who a turn is with (ADR 0027): the owner named in `[people] owner`, or anyone else."""

PresenceBasis = Literal["typed", "voice", "face", "carried", "none"]
"""Which rule decided a turn's `PresenceRole` (ADR 0027, `lucy.core.presence`):
typed in `lucy chat`; the voice tag; the glance; carried over from a recent decision;
or nothing to go on (a guest)."""


class TurnWith(Event):
    """Who the turn whose `UserMessage` follows is with (ADR 0027, `lucy.core.presence`).

    Written by the orchestrator at the start of every user turn while `[people]` is
    enabled, before the turn's `UserMessage` (after any `ToolsConfigured`), with the
    same `turn_id`; `message_id` is that message's id. A record like `ToolsConfigured`:
    persisted, never published on the bus, never a message, ignored by history,
    memory extraction and clients. What acts on who is present (guest restrictions,
    what is learned) reads this record rather than deciding again. Not an
    authentication: a recording or a photo of the owner passes (ADR 0027, Security).
    """

    type: Literal["turn_with"] = "turn_with"
    role: PresenceRole
    name: str | None = None
    """The recognised person's name; the owner's configured name for the owner; None
    for a guest nobody recognised."""
    basis: PresenceBasis
    message_id: str


class NotLearned(Event):
    """Nothing is to be learned from the turn whose `UserMessage` follows (`--no-learn`,
    ADR 0030 section 9).

    Written by the orchestrator at the start of every user turn of a session started
    with `--no-learn`, before the turn's `UserMessage` (after any `ToolsConfigured`
    and `TurnWith`), with the same `turn_id`; `message_id` is that message's id. A
    record like `TurnWith`: persisted, never published on the bus, never a message.
    Extraction skips the turn as it skips a guest's, and reflection leaves its
    messages out. Being in the log, the mark survives `lucy memory rebuild`. Its `ts`
    is its message's, so a query by time finds the two together.
    """

    type: Literal["not_learned"] = "not_learned"
    message_id: str


# --- Transient ----------------------------------------------------------------


class SpeechActivity(Event):
    """What a voice client's listener is doing, for components that must not get in
    the way of speech (the model residency policy, `lucy.core.residency`).

    `speaking`: the user has started speaking; `transcribing`: the utterance is
    being transcribed; `idle`: neither (listening, or the turn has been handed
    over as a `UserMessage`); `ended`: the voice session has stopped.

    Transient: it is not one of `AnyEvent`, so it is never written to the
    episode log, and it has no `turn_id`.
    """

    type: Literal["speech_activity"] = "speech_activity"
    state: Literal["speaking", "transcribing", "idle", "ended"]


INBOUND_EVENTS: tuple[type[Event], ...] = (
    UserMessage,
    Interrupt,
    PlaybackInterrupted,
    TimerFired,
    ClientConnected,
)
OUTBOUND_EVENTS: tuple[type[Event], ...] = (
    TextDelta,
    SentenceReady,
    ToolStarted,
    ToolFinished,
    AssistantMessage,
    ConfirmationRequested,
    ConfirmationResolved,
    TurnEnded,
)
RECORD_EVENTS: tuple[type[Event], ...] = (ToolsConfigured, TurnWith, NotLearned)
"""Persisted bookkeeping: never published, never part of the conversation."""

AnyEvent = Annotated[
    UserMessage
    | Interrupt
    | PlaybackInterrupted
    | TimerFired
    | ClientConnected
    | TextDelta
    | SentenceReady
    | ToolStarted
    | ToolFinished
    | AssistantMessage
    | ConfirmationRequested
    | ConfirmationResolved
    | TurnEnded
    | ToolsConfigured
    | TurnWith
    | NotLearned,
    Field(discriminator="type"),
]
"""Any concrete event, discriminated by its `type` field."""

_ANY_EVENT: TypeAdapter[AnyEvent] = TypeAdapter(AnyEvent)


def event_to_json(event: Event) -> str:
    """Serialise an event to a JSON string."""
    return event.model_dump_json()


def event_from_json(data: str | bytes) -> AnyEvent:
    """Parse a JSON string back into the concrete event class named by its `type`.

    Raises `pydantic.ValidationError` for unknown types or invalid fields.
    """
    return _ANY_EVENT.validate_json(data)
