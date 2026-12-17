"""The knowledge graph's data model (docs/memory.md, ADR 0011).

Entities are the things statements are about; statements are typed, temporal
edges from a subject entity to an object entity or a literal value, each with a
natural-language `text` that is the retrieval surface, and links to the
episodes they were learned from.

All datetimes are timezone-aware and normalised to UTC.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Final, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from lucy.core.events import AnyEvent

#: The id of the entity representing the user. It is created by migration 4,
#: is never deleted, merged away or renumbered, and survives `reset_graph`.
USER_ENTITY_ID: Final = 1
#: The user entity's name until the real name is learned (`rename_entity`).
DEFAULT_USER_NAME: Final = "User"


class StatementKind(StrEnum):
    """What sort of belief a statement is (docs/memory.md "Kinds")."""

    FACT = "fact"
    PREFERENCE = "preference"
    HABIT = "habit"
    DECISION = "decision"
    GOAL = "goal"
    INSTRUCTION = "instruction"
    FOCUS = "focus"
    """On the user's mind now; inferred by code from observations (`lucy.memory.focus`)."""
    INTEREST = "interest"
    """Lasting: stated, or inferred when a focus keeps coming back."""
    OPINION = "opinion"
    """What the user thinks of a topic; stated only."""


class Sensitivity(StrEnum):
    """Whether a statement touches a private subject (ADR 0030, section 5). In the
    `"relevant"` memory mode a statement tagged `HEALTH`, `MONEY` or
    `RELATIONSHIPS`, or not yet classified (None), reaches the hosted chat model only
    when the user's own words retrieve it directly."""

    NONE = "none"
    HEALTH = "health"
    MONEY = "money"
    RELATIONSHIPS = "relationships"


_SENSITIVITY_RANK: Final[dict[Sensitivity | None, int]] = {Sensitivity.NONE: 0, None: 1}


def stricter(a: Sensitivity | None, b: Sensitivity | None) -> Sensitivity | None:
    """The more sensitive of two tags: a category over unclassified (None) over
    `none`; `a` when both are categories."""
    return a if _SENSITIVITY_RANK.get(a, 2) >= _SENSITIVITY_RANK.get(b, 2) else b


class Origin(StrEnum):
    """Whether the user said it or Lucy concluded it."""

    STATED = "stated"
    INFERRED = "inferred"


class ObservationType(StrEnum):
    """What an observation records happened in a turn (ADR 0030)."""

    ASKED_ABOUT = "asked_about"
    MENTIONED = "mentioned"
    REQUEST = "request"
    REACTION = "reaction"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _utc(value: datetime | None) -> datetime | None:
    return None if value is None else value.astimezone(UTC)


class Entity(_Model):
    """Anything statements can be about: a person, place, project, decision, topic...

    `type` is free text (e.g. "person", "place", "decision", "topic"). A topic
    entity may have no statements at all: observations about it are its link
    to the user (ADR 0030), and they keep it in use. `aliases` never
    contain `name` (compared case-insensitively). `merged_into` is set when the
    entity was merged into another; such an entity has no statements of its own
    and resolves to the surviving entity in every lookup.
    """

    id: int
    type: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    summary: str | None = None
    merged_into: int | None = None
    created_at: AwareDatetime
    updated_at: AwareDatetime

    @property
    def names(self) -> list[str]:
        """The canonical name followed by the aliases."""
        return [self.name, *self.aliases]


class NewStatement(_Model):
    """Input for creating a statement (`SQLiteGraphStore.add_statement`).

    At most one of `object_id` (an entity) and `object_value` (a literal) may be
    set; both may be absent when the predicate says it all ("is vegetarian").
    `observed_at` is when the evidence was observed (usually the source
    episode's time) and becomes `last_observed_at`; it defaults to now.
    `invalid_at`, if known at creation ("lived in Pune until 2020"), must not be
    before `valid_from`.
    """

    subject_id: int
    predicate: str = Field(min_length=1)
    object_id: int | None = None
    object_value: str | None = None
    text: str = Field(min_length=1)
    kind: StatementKind
    origin: Origin
    confidence: float = Field(ge=0.0, le=1.0)
    valid_from: AwareDatetime | None = None
    invalid_at: AwareDatetime | None = None
    observed_at: AwareDatetime | None = None
    #: None: not classified yet (a statement written by code; the backfill tags it).
    sensitivity: Sensitivity | None = None

    @field_validator("valid_from", "invalid_at", "observed_at")
    @classmethod
    def _to_utc(cls, value: datetime | None) -> datetime | None:
        return _utc(value)

    @field_validator("text", "predicate")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.object_id is not None and self.object_value is not None:
            raise ValueError("set at most one of object_id and object_value")
        if (
            self.valid_from is not None
            and self.invalid_at is not None
            and self.invalid_at < self.valid_from
        ):
            raise ValueError("invalid_at is before valid_from")
        return self


class Statement(_Model):
    """One thing Lucy believes, with provenance (ADR 0011).

    `valid_from`/`invalid_at` are when it was true in the world (either may be
    unknown); `recorded_at` is when Lucy learned it and `last_observed_at` when
    evidence for it was last seen. `superseded_by` points to the statement that
    replaced it (and implies `invalid_at`). `sources` are the ids of the
    episodes it was learned from, ascending.
    """

    id: int
    subject_id: int
    predicate: str
    object_id: int | None = None
    object_value: str | None = None
    text: str
    kind: StatementKind
    origin: Origin
    confidence: float
    evidence_count: int
    valid_from: AwareDatetime | None = None
    invalid_at: AwareDatetime | None = None
    superseded_by: int | None = None
    recorded_at: AwareDatetime
    last_observed_at: AwareDatetime
    sources: list[int] = Field(default_factory=list)
    #: None: not classified yet (`lucy.memory.sensitivity`).
    sensitivity: Sensitivity | None = None

    def is_current(self, at: datetime) -> bool:
        """True unless the statement stopped being true at or before `at`."""
        return self.invalid_at is None or self.invalid_at > at


class NewObservation(_Model):
    """Input for recording an observation (`SQLiteGraphStore.add_observations`).

    `topic_id` is the entity it is about (often of type "topic"), or None (a
    reaction such as "asked for a shorter answer"). `note` is one short
    sentence saying what happened. `observed_at` is the time of the turn, not
    of processing; `conversation_start` is the time of the first turn of the
    conversation it belongs to, which identifies that conversation.
    """

    type: ObservationType
    topic_id: int | None = None
    note: str = Field(min_length=1)
    turn_id: str = Field(min_length=1)
    observed_at: AwareDatetime
    conversation_start: AwareDatetime

    @field_validator("observed_at", "conversation_start")
    @classmethod
    def _to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @field_validator("note", "turn_id")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.conversation_start > self.observed_at:
            raise ValueError("conversation_start is after observed_at")
        return self


class Observation(_Model):
    """A note that something happened in a turn; evidence to count, not a belief.

    Never retrieved into a chat prompt (ADR 0030). `sources` are the ids of
    the episodes it came from, ascending; `recorded_at` is when it was stored.
    """

    id: int
    type: ObservationType
    topic_id: int | None = None
    note: str
    turn_id: str
    observed_at: AwareDatetime
    conversation_start: AwareDatetime
    recorded_at: AwareDatetime
    sources: list[int] = Field(default_factory=list)


class ObservationCount(_Model):
    """How many observations matched, in how many turns and conversations."""

    observations: int = 0
    turns: int = 0
    conversations: int = 0


class ScoredStatement(_Model):
    """A search hit. `score` is cosine similarity (vector search) or -bm25 (keyword)."""

    statement: Statement
    score: float


class ScoredEntity(_Model):
    """A search hit; `score` is cosine similarity in [-1, 1]."""

    entity: Entity
    score: float


class ProfileVersion(_Model):
    """One generated version of the core profile."""

    id: int
    created_at: AwareDatetime
    content: str


class EpisodeRecord(_Model):
    """A persisted event with its row id (the id statement sources refer to)."""

    id: int
    event: AnyEvent
    extracted_at: AwareDatetime | None = None


class ForgetResult(_Model):
    """What `forget_statements` deleted or changed (all id lists ascending).

    - `statement_ids`: every deleted statement: the requested ones plus those
      left without any source episode.
    - `episode_ids`: deleted episodes (every episode of each affected turn).
    - `trace_turn_ids`: turns whose stored trace was deleted.
    - `entity_ids`: entities deleted because nothing referred to them any more.
    - `cleared_summary_entity_ids`: surviving entities whose summary was cleared
      because it may have been generated from forgotten statements.
    - `reopened_statement_ids`: statements that had been superseded by a deleted
      statement with no surviving successor; they are current again.
    - `repointed_statement_ids`: statements superseded by a deleted statement
      whose `superseded_by` now points at the deleted one's surviving successor.
    - `profile_versions_deleted`: profile versions created since the earliest
      deleted statement was recorded; the profile should be regenerated.
    - `observation_ids`: observations deleted because one of their source
      episodes was deleted.
    """

    statement_ids: list[int] = Field(default_factory=list)
    episode_ids: list[int] = Field(default_factory=list)
    trace_turn_ids: list[str] = Field(default_factory=list)
    entity_ids: list[int] = Field(default_factory=list)
    cleared_summary_entity_ids: list[int] = Field(default_factory=list)
    reopened_statement_ids: list[int] = Field(default_factory=list)
    repointed_statement_ids: list[int] = Field(default_factory=list)
    profile_versions_deleted: int = 0
    observation_ids: list[int] = Field(default_factory=list)


class VectorStatus(_Model):
    """How many items lack a vector for the current embedder's model and dimensions."""

    model: str
    dimensions: int
    statements_missing: int
    entities_missing: int


class ResetResult(_Model):
    """What `reset_graph` cleared."""

    statements_deleted: int
    entities_deleted: int
    profile_versions_deleted: int
    episodes_reset: int
    observations_deleted: int = 0


class GraphStats(_Model):
    """Counts for an overview of memory (`lucy memory status`).

    - `episodes`: every persisted event; `episodes_unextracted`: content
      episodes (user, assistant, tool result) not yet processed by extraction.
    - `statements_current` / `statements_invalidated`: statements current now,
      and those whose `invalid_at` has passed; `current_by_kind`: the current
      ones per kind (kinds with none are absent).
    - `entities`: surviving entities (the user included); `entities_merged`:
      entities merged into another.
    - `observations`: every stored observation.
    - `current_by_sensitivity`: current statements per sensitivity tag other than
      `none` (tags with none are absent); `current_unclassified`: current
      statements not yet classified.
    """

    episodes: int
    episodes_unextracted: int
    statements_current: int
    statements_invalidated: int
    current_by_kind: dict[StatementKind, int] = Field(default_factory=dict)
    entities: int
    entities_merged: int
    profile_versions: int
    observations: int = 0
    current_by_sensitivity: dict[Sensitivity, int] = Field(default_factory=dict)
    current_unclassified: int = 0
