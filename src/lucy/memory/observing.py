"""The observation pass: what the user asked about, brought up, asked for and how
they took the answers, one pass per closed conversation (ADR 0030 sections 2-3).

For a closed conversation (`conversations.Conversation`) whose turns are not yet
observed, the `extraction` role is asked in one structured call per chunk of at
most `chunk_turns` user turns (prompt `observations`) what the user did in each
numbered turn (an entry per turn, each with its notes): an observation type, a
topic (name and type) or none, an optional broader topic, and a one-sentence
note. Only what the user said or did
is observed; Lucy's replies and tool results are context.

In code, whatever the model says:

- a `PlaybackInterrupted` episode in a turn gives a `reaction` ("Interrupted
  Lucy's reply"), with no model call;
- an item whose note is empty or whose turn number is not in the chunk is
  dropped and counted (`ObservationReport.dropped`);
- topics resolve to entities with `EntityResolver.resolve(any_type=True)`: an
  existing entity with that name or alias is used whatever its type, otherwise
  a new one is created with the model's type ("topic" when the type is empty or
  a null-like string such as "null" or "none");
- some topics are dropped, and the observation is kept without a topic
  (`ObservationReport.untopiced` lists them): a topic that is the user (by
  entity resolution), that names the user ("user", "user's location", "the
  user's ...", "my ...", or the user's name alone) or Lucy ("Lucy", "Lucy's
  features"), or whose name is on the stop-list of everyday look-ups and of
  Lucy's own functions (`EVERYDAY_TOPICS`: the time, the date, the weather,
  the calendar, email, reminders, timers, alarms and close variants; the
  `stop_topics` argument replaces it). Names are compared lower-cased, without
  punctuation, a leading "the", "today's", "current" or "your", and a plural
  "s". These are look-ups through Lucy's tools, not subjects on the user's
  mind (ADR 0030 section 4, as built);
- a broader topic is resolved the same way and linked once by a statement
  `topic part_of broader` (kind fact, origin inferred), skipped when a current
  one exists; no reconciliation call.

After the pass, focus and interest statements are brought up to date with the
observation log (`focus.sync_focus`, code only).

Turns nothing is learned from (a guest's, a `--no-learn` one) and turns without
a user message are neither shown as turns to observe nor given observations.

Each observation's sources are its turn's user messages (plus the
`PlaybackInterrupted` episode for an interruption), `observed_at` is the turn's
first user message, and `conversation_start` the conversation's start, the same
for all its turns. Writing a chunk replaces the observations its turns already
have (`replace_observations`), and a turn is marked observed (a derived meta key,
cleared by a rebuild) only afterwards, so a retried pass does not double them.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final, Literal

from pydantic import BaseModel

from lucy.core.events import AssistantMessage, PlaybackInterrupted, ToolFinished, UserMessage
from lucy.core.gateway import LLMGateway, Priority
from lucy.core.jobs import utc_now
from lucy.core.types import Message, Role
from lucy.memory.conversations import Conversation, TurnSpan
from lucy.memory.focus import FocusSyncResult, sync_focus
from lucy.memory.models import (
    DEFAULT_USER_NAME,
    USER_ENTITY_ID,
    EpisodeRecord,
    NewObservation,
    NewStatement,
    Observation,
    ObservationType,
    Origin,
    StatementKind,
)
from lucy.memory.policy import FocusPolicy, MemoryPolicy
from lucy.memory.ports import DERIVED_META_PREFIX, GraphStore
from lucy.memory.resolution import EntityResolver
from lucy.prompts import load_prompt

log = logging.getLogger(__name__)

#: User turns shown to the model per call at most.
CHUNK_TURNS: Final = 10
#: Earlier content episodes of the conversation shown as context per chunk.
CONTEXT_EPISODES: Final = 6
#: Replies and tool results are cut to this many characters in the prompt.
MAX_CONTEXT_CHARS: Final = 400
#: Tool results are cut shorter: they matter least for what the user did.
MAX_TOOL_CHARS: Final = 160
#: Known entities listed in the prompt at most.
MAX_ENTITIES_SHOWN: Final = 20
#: Longest note and topic name kept.
MAX_NOTE_CHARS: Final = 200
MAX_NAME_CHARS: Final = 80
#: The predicate linking a topic to a broader one.
PART_OF: Final = "part_of"
#: The note of an interruption.
INTERRUPTED_NOTE: Final = "Interrupted Lucy's reply"
#: Meta key marking a turn observed (cleared by `reset_graph`).
OBSERVED_META: Final = f"{DERIVED_META_PREFIX}observed:"
#: Topic types the model writes for "no type"; such a topic is a "topic".
NULL_TYPES: Final = frozenset({"", "null", "none", "nil", "n/a"})
#: Everyday look-ups and Lucy's own functions: never a topic (module docstring).
#: Compared after `topic_key`; override with `Observer(stop_topics=...)`.
EVERYDAY_TOPICS: Final = frozenset(
    {
        "time",
        "current time",
        "local time",
        "time now",
        "date",
        "day",
        "today",
        "today's date",
        "weather",
        "weather forecast",
        "forecast",
        "temperature",
        "calendar",
        "schedule",
        "agenda",
        "appointment",
        "calendar event",
        "event",
        "meeting",
        "email",
        "e-mail",
        "mail",
        "inbox",
        "unread email",
        "reminder",
        "timer",
        "alarm",
        "to-do",
        "todo",
        "to-do list",
    }
)
#: Leading words removed before comparing with the stop-list.
_LEADING: Final = ("the ", "today's ", "todays ", "current ", "your ", "lucy's ")
#: The first words of a topic name that refer to the user themself.
_SELF_PREFIXES: Final = ("user ", "user's ", "users ", "the user", "my ", "myself", "me ")
_SELF_NAMES: Final = frozenset({"user", "the user", "me", "myself", "i", "lucy", "lucy's"})


# --- What the model returns ---------------------------------------------------


class TopicMention(BaseModel):
    """A subject as the model names it."""

    name: str
    type: str


class Note(BaseModel):
    """One thing the user did, as the model writes it."""

    type: Literal["asked_about", "mentioned", "request", "reaction"]
    topic: TopicMention | None = None
    broader_topic: TopicMention | None = None
    note: str


class TurnNotes(BaseModel):
    """The notes for one numbered turn (possibly none)."""

    turn: int
    observations: list[Note]


class Noticing(BaseModel):
    """The model's output for one chunk of turns: an entry for every turn, so the
    model goes through them one by one (with a flat list, gemma4:12b-mlx often
    returned nothing for a chunk that began with small talk)."""

    turns: list[TurnNotes]


class Noticed(Note):
    """A `Note` with the number of the turn it belongs to."""

    turn: int


# --- Results ------------------------------------------------------------------


@dataclass
class ObservationReport:
    """What one observation pass over a conversation did."""

    conversation: str
    turns: int = 0
    """Turns shown to the model as turns to observe."""
    calls: int = 0
    stored: list[Observation] = field(default_factory=list)
    dropped: list[tuple[Noticed, str]] = field(default_factory=list)
    links: int = 0
    """Broader-topic statements written."""
    skipped: str | None = None
    focus: FocusSyncResult | None = None
    """What bringing focus and interest up to date did afterwards."""
    untopiced: list[tuple[str, str]] = field(default_factory=list)
    """Topic names dropped (the observation kept without a topic), with why."""


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def _cut(text: str, limit: int = MAX_CONTEXT_CHARS) -> str:
    text = _clean(text)
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _day(value: datetime) -> str:
    return f"{value.isoformat()[:10]} ({value.strftime('%A')})"


def _render(record: EpisodeRecord) -> str | None:
    event = record.event
    if isinstance(event, UserMessage):
        return f"User: {_clean(event.text)}"
    if isinstance(event, AssistantMessage):
        return f"Lucy: {_cut(event.text)}" if event.text.strip() else None
    if isinstance(event, ToolFinished):
        return f"Tool result: {_cut(event.result.content, MAX_TOOL_CHARS)}"
    return None


def _user_messages(span: TurnSpan) -> list[EpisodeRecord]:
    return [r for r in span.episodes if isinstance(r.event, UserMessage)]


def topic_key(name: str) -> str:
    """`name` as compared with the stop-list: lower-cased, without punctuation
    (apostrophes and hyphens kept), a leading "the", "today's", "current",
    "your" or "Lucy's", or a plural "s"."""
    key = " ".join(re.sub(r"[^\w'\- ]+", " ", name.lower().replace("\u2019", "'")).split())
    changed = True
    while changed:
        changed = False
        for word in _LEADING:
            if key.startswith(word) and len(key) > len(word):
                key, changed = key[len(word) :], True
    if len(key) > 3 and key.endswith("s") and not key.endswith("ss"):
        key = key[:-1]
    return key


def self_reference(name: str, user_names: Collection[str] = ()) -> bool:
    """Whether the topic `name` refers to the user themself ("user", "the user's
    location", "my schedule", the user's name alone) or to Lucy."""
    text = " ".join(re.sub(r"[^\w' ]+", " ", name.lower().replace("\u2019", "'")).split())
    if text in _SELF_NAMES or text.startswith("lucy ") or text.startswith("lucy's "):
        return True
    if any(text.startswith(p) for p in _SELF_PREFIXES):
        return True
    return text in {" ".join(n.lower().split()) for n in user_names if n != DEFAULT_USER_NAME}


def _turn_ref(span: TurnSpan) -> str:
    return span.turn_id if span.turn_id is not None else span.key


class Observer:
    """Runs the observation pass over closed conversations (see the module docstring)."""

    def __init__(
        self,
        graph: GraphStore,
        gateway: LLMGateway,
        *,
        policy: MemoryPolicy | None = None,
        role: str = "extraction",
        priority: Priority = Priority.BACKGROUND,
        clock: Callable[[], datetime] = utc_now,
        chunk_turns: int = CHUNK_TURNS,
        resolver: EntityResolver | None = None,
        focus_policy: FocusPolicy | None = None,
        sync: bool = True,
        stop_topics: Collection[str] = EVERYDAY_TOPICS,
    ) -> None:
        if chunk_turns < 1:
            raise ValueError("chunk_turns must be at least 1")
        self._graph = graph
        self._gateway = gateway
        self.policy = policy or MemoryPolicy()
        self.role = role
        self.priority = priority
        self._clock = clock
        self.chunk_turns = chunk_turns
        self.resolver = resolver or EntityResolver(
            graph, gateway, policy=self.policy, role=role, priority=priority
        )
        self.focus_policy = focus_policy or FocusPolicy()
        self.sync = sync
        self.stop_topics = frozenset(topic_key(t) for t in stop_topics)
        self._prompt = load_prompt("observations")

    async def unobserved(self, conversation: Conversation) -> list[TurnSpan]:
        """The turns of `conversation` with unextracted content not yet marked observed."""
        pending = [t for t in conversation.turns if any(r.extracted_at is None for r in t.episodes)]
        marks = await self._graph.get_meta_many(OBSERVED_META + t.key for t in pending)
        return [t for t in pending if OBSERVED_META + t.key not in marks]

    async def mark(self, turns: Sequence[TurnSpan]) -> None:
        """Mark `turns` observed (also used to skip a conversation whose pass keeps failing)."""
        if turns:
            await self._graph.write_meta({OBSERVED_META + t.key: "1" for t in turns})

    async def observe(
        self, conversation: Conversation, unlearned: Sequence[str] = ()
    ) -> ObservationReport:
        """Observe the unobserved turns of the closed `conversation`. `unlearned` are
        the turn ids nothing is learned from (`Extractor.unlearned_turns`)."""
        report = ObservationReport(conversation=conversation.key)
        pending = await self.unobserved(conversation)
        skip = set(unlearned)
        shown = [t for t in pending if t.turn_id not in skip and _user_messages(t)]
        report.turns = len(shown)
        self.resolver.reset()
        for at in range(0, len(shown), self.chunk_turns):
            chunk = shown[at : at + self.chunk_turns]
            items = await self._observe_chunk(conversation, chunk, skip, report)
            report.stored += await self._graph.replace_observations(
                [_turn_ref(t) for t in chunk], items
            )
        await self.mark(pending)
        if self.sync:
            report.focus = await sync_focus(
                self._graph, now=self._clock(), policy=self.focus_policy
            )
        log.info(
            "conversation %s: %d observation(s) from %d turn(s), %d dropped, %d link(s)",
            conversation.key,
            len(report.stored),
            report.turns,
            len(report.dropped),
            report.links,
        )
        return report

    # --- One chunk ------------------------------------------------------------

    async def build_messages(
        self, conversation: Conversation, chunk: Sequence[TurnSpan], skip: set[str]
    ) -> list[Message]:
        """The prompt for `chunk` (numbered from 1) with the conversation before it."""
        user = await self._graph.user_entity()
        first = conversation.turns.index(chunk[0])
        before = [
            r for t in conversation.turns[:first] if t.turn_id not in skip for r in t.episodes
        ]
        context = [line for r in before if (line := _render(r))][-CONTEXT_EPISODES:]
        said = "\n".join(r.event.text for t in chunk for r in _user_messages(t))  # type: ignore[attr-defined]
        known = [
            e for e in await self._graph.entities_mentioned_in(said) if e.id != USER_ENTITY_ID
        ][:MAX_ENTITIES_SHOWN]

        lines = [
            f"Today: {_day(self._clock())}",
            f"Date of this conversation: {_day(conversation.start)}",
        ]
        if user.name != DEFAULT_USER_NAME:
            lines.append(f"The user's name: {user.name}")
        if known:
            lines += ["", "Known people and things mentioned:"]
            lines += [f"- {e.name} ({e.type})" for e in known]
        if context:
            lines += ["", "Earlier in this conversation (context only):", *context]
        lines += ["", "Turns to observe:"]
        for number, span in enumerate(chunk, start=1):
            rendered = [line for r in span.episodes if (line := _render(r))]
            lines += ["", f"Turn {number}:", *rendered]
        lines += [
            "",
            f"Say what the user did in each of turns 1 to {len(chunk)}: every question and"
            " every request gets a note.",
        ]
        return [
            Message(role=Role.SYSTEM, content=self._prompt),
            Message(role=Role.USER, content="\n".join(lines)),
        ]

    async def _observe_chunk(
        self,
        conversation: Conversation,
        chunk: Sequence[TurnSpan],
        skip: set[str],
        report: ObservationReport,
    ) -> list[tuple[NewObservation, list[int]]]:
        messages = await self.build_messages(conversation, chunk, skip)
        result = await self._gateway.generate(self.role, messages, Noticing, priority=self.priority)
        report.calls += 1
        items: list[tuple[NewObservation, list[int]]] = []
        flat = [
            Noticed(turn=t.turn, **n.model_dump()) for t in result.turns for n in t.observations
        ]
        for noticed in flat:
            note = _clean(noticed.note)[:MAX_NOTE_CHARS].strip()
            reason = None
            if not note:
                reason = "empty note"
            elif not 1 <= noticed.turn <= len(chunk):
                reason = f"no turn {noticed.turn} in this chunk"
            if reason is not None:
                log.info("dropped observation %r: %s", noticed.note, reason)
                report.dropped.append((noticed, reason))
                continue
            span = chunk[noticed.turn - 1]
            sources = [r.id for r in _user_messages(span)]
            when = _user_messages(span)[0].event.ts
            topic = await self._topic(noticed.topic, note, report)
            if topic is not None and noticed.broader_topic is not None:
                broader = await self._topic(noticed.broader_topic, note, report)
                if broader is not None and broader != topic:
                    report.links += await self._link(topic, broader, sources, when)
            items.append(
                (
                    NewObservation(
                        type=ObservationType(noticed.type),
                        topic_id=topic,
                        note=note,
                        turn_id=_turn_ref(span),
                        observed_at=when,
                        conversation_start=conversation.start,
                    ),
                    sources,
                )
            )
        for span in chunk:
            cut = [r.id for r in span.episodes if isinstance(r.event, PlaybackInterrupted)]
            if not cut:
                continue
            users = _user_messages(span)
            items.append(
                (
                    NewObservation(
                        type=ObservationType.REACTION,
                        note=INTERRUPTED_NOTE,
                        turn_id=_turn_ref(span),
                        observed_at=users[0].event.ts,
                        conversation_start=conversation.start,
                    ),
                    [r.id for r in users] + cut,
                )
            )
        return items

    def dropped_topic(self, name: str, user_names: Collection[str] = ()) -> str | None:
        """Why the topic `name` is not kept as a topic (module docstring), or None."""
        if self_reference(name, user_names):
            return "the user or Lucy"
        if topic_key(name) in self.stop_topics:
            return "an everyday look-up"
        return None

    async def _topic(
        self, mention: TopicMention | None, note: str, report: ObservationReport | None = None
    ) -> int | None:
        """The entity id of a topic mention, or None (no topic, or a dropped one)."""
        if mention is None:
            return None
        name = _clean(mention.name)
        if not name or len(name) > MAX_NAME_CHARS or name.lower() in NULL_TYPES:
            return None
        user = await self._graph.user_entity()
        reason = self.dropped_topic(name, user.names)
        if reason is not None:
            log.info("topic %r dropped: %s", name, reason)
            if report is not None:
                report.untopiced.append((name, reason))
            return None
        kind = _clean(mention.type)
        if kind.lower() in NULL_TYPES:
            kind = "topic"
        resolved = await self.resolver.resolve(name, kind, context=note, any_type=True)
        entity_id = resolved.entity.id
        return None if entity_id == USER_ENTITY_ID else entity_id

    async def _link(self, topic: int, broader: int, sources: list[int], when: datetime) -> int:
        """Record `topic part_of broader` once; returns 1 if written, else 0."""
        current = await self._graph.current_statements(topic)
        if any(s.predicate == PART_OF and s.object_id == broader for s in current):
            return 0
        entities = {e.id: e for e in await self._graph.get_entities([topic, broader])}
        if topic not in entities or broader not in entities:
            return 0
        await self._graph.add_statement(
            NewStatement(
                subject_id=topic,
                predicate=PART_OF,
                object_id=broader,
                text=f"{entities[topic].name} is part of {entities[broader].name}",
                kind=StatementKind.FACT,
                origin=Origin.INFERRED,
                confidence=self.policy.initial_confidence(Origin.INFERRED),
                observed_at=when,
            ),
            sources,
        )
        return 1
