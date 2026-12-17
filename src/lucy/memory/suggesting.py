"""Writing suggestions on the local model (ADR 0030 section 6; docs/memory.md
"Suggestions").

The daily `SUGGEST_JOB` (after focus and the sensitivity backfill, before the
profile) runs `write_suggestions`:

1. Pending suggestions past their expiry are marked expired; pending ones whose
   topic is now suppressed are marked suppressed.
2. **Candidates are chosen in code** (`select_candidates`): current focus
   statements, interests observed in the last `interest_window`, open goals, and
   facts, decisions or goals whose `valid_from` falls within the next
   `date_horizon` (a dated thing coming up). Only statements tagged
   `Sensitivity.NONE` qualify: a suggestion is said aloud, maybe with others in
   the room, and once said it is in the history a hosted model sees, so a
   sensitive or not yet classified statement is never a candidate (nor a
   supporting line). Excluded: a topic (or, without a topic, a statement) that
   has a pending suggestion or question, or whose latest delivered item is
   within the topic's cool-off (`core.suggestions.cooling_topics`: `cooloff`,
   doubled for each ignored, declined or interrupted item on it in a row, up to
   `max_cooloff`; ADR 0030 section 8); suppressed topics. One candidate per
   topic, at most `max_candidates`, and none at all while `max_pending`
   suggestions are pending or while suggestions are paused (three in a row
   ignored, declined or interrupted: `core.suggestions.paused_until`).
3. The `summary` model gets the candidates with their supporting statements and
   writes at most one suggestion each, or none (`prompts/suggestions.md`).
4. **Code checks each text**: not empty, at most `max_chars` and two sentences,
   and every number and capitalised word must occur in the candidate's lines
   (`profile.unsupported_terms`, the profile's invented-content check, plus a
   short list of sentence openers that are not names). A text that fails is
   rejected and logged, never stored.

Suppression (`suppressed_topics`): a current standing instruction whose text
contains one of `STOP_PHRASES` ("stop talking about", "don't mention", ...)
suppresses a topic when the instruction's object entity is the topic, or the
topic's name or one of its aliases occurs in the instruction's text as whole
words (ignoring case). It also suppresses every narrower topic linked under it
by `part_of`. Limits: an instruction worded otherwise ("I'm tired of hearing
about X") is not recognised, and a topic named differently in the instruction
than in the graph is missed; a short topic name can over-match (that only
silences more).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel

from lucy.core.gateway import LLMGateway, Priority
from lucy.core.jobs import Handler, Job, utc_now
from lucy.core.suggestions import (
    FeedbackPolicy,
    NewSuggestion,
    Suggestion,
    SuggestionKind,
    SuggestionStatus,
    SuggestionStore,
    SuggestionTrigger,
    Vet,
    cooling_topics,
    paused_until,
)
from lucy.core.types import Message, Role
from lucy.memory.focus import broader_topics, part_of_links
from lucy.memory.models import USER_ENTITY_ID, Entity, Sensitivity, Statement, StatementKind
from lucy.memory.ports import GraphStore
from lucy.memory.profile import plain_text, sentences, unsupported_terms
from lucy.prompts import load_prompt

if TYPE_CHECKING:
    from lucy.memory.asking import QuestionPolicy

log = logging.getLogger(__name__)

SUGGEST_JOB: Final = "memory.suggestions"

#: Phrases that make a standing instruction a "stop talking about it" one.
STOP_PHRASES: Final = (
    "stop talking about",
    "stop mentioning",
    "stop bringing up",
    "stop asking about",
    "stop suggesting",
    "don't talk about",
    "do not talk about",
    "don't mention",
    "do not mention",
    "don't bring up",
    "do not bring up",
    "don't ask about",
    "do not ask about",
    "never mention",
    "never bring up",
    "never talk about",
    "avoid talking about",
    "avoid mentioning",
    "avoid bringing up",
    "no more talk about",
)
_STOP: Final = re.compile(
    "|".join(re.escape(p).replace("'", "['’]") for p in STOP_PHRASES), re.IGNORECASE
)

#: Words a spoken offer may start with that are not names (added to what the
#: invented-content check accepts).
OPENERS: Final = (
    "want would shall fancy need remember ready hope good nice great quick how about "
    "you've you're you'd you'll i'll i'd i'm i've let's don't shall maybe perhaps "
    "tomorrow tonight morning evening weekend week"
)


@dataclass(frozen=True)
class SuggestionPolicy:
    """Starting values, chosen without data."""

    max_candidates: int = 4
    max_pending: int = 3
    cooloff: timedelta = timedelta(days=7)
    expiry: timedelta = timedelta(days=3)
    interest_window: timedelta = timedelta(days=14)
    date_horizon: timedelta = timedelta(days=3)
    supporting: int = 3
    max_chars: int = 200
    max_sentences: int = 2


@dataclass(frozen=True)
class Candidate:
    """One thing that could be brought up, chosen in code."""

    statement: Statement
    topic: Entity | None
    supporting: tuple[Statement, ...]
    trigger: SuggestionTrigger = SuggestionTrigger.CONVERSATION_START
    on: date | None = None
    """For a dated candidate: the local date it happens."""

    @property
    def statements(self) -> tuple[Statement, ...]:
        return (self.statement, *self.supporting)

    def lines(self) -> list[str]:
        lines = [" ".join(s.text.split()) for s in self.statements]
        if self.on is not None:
            lines.append(f"It is on {self.on.strftime('%A')} {self.on.day} {self.on:%B %Y}.")
        return lines


@dataclass
class SuggestionRun:
    """What one `write_suggestions` run did (and, with `dry_run`, would have stored)."""

    candidates: list[Candidate] = field(default_factory=list)
    written: list[tuple[Candidate, str]] = field(default_factory=list)
    rejected: list[tuple[Candidate | None, str, str]] = field(default_factory=list)
    """(candidate, text, reason)."""
    skipped: list[Candidate] = field(default_factory=list)
    expired: int = 0
    suppressed: int = 0
    calls: int = 0


def _safe(statement: Statement) -> bool:
    return statement.sensitivity == Sensitivity.NONE


def _local(at: datetime, zone: tzinfo | None) -> datetime:
    return at.astimezone(zone) if zone is not None else at.astimezone()


def _day_start(day: date, zone: tzinfo | None) -> datetime:
    local_zone = zone if zone is not None else datetime.now().astimezone().tzinfo
    return datetime.combine(day, time(0), tzinfo=local_zone).astimezone(UTC)


def stop_instructions(instructions: Iterable[Statement]) -> list[Statement]:
    """The instructions that ask Lucy to stop talking about something."""
    return [s for s in instructions if _STOP.search(s.text)]


def _names_in(entity: Entity, text: str) -> bool:
    for name in (entity.name, *entity.aliases):
        name = name.strip()
        if len(name) >= 2 and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE):
            return True
    return False


async def suppressed_topics(graph: GraphStore, topic_ids: Iterable[int], now: datetime) -> set[int]:
    """The topics among `topic_ids` that a current stop instruction covers, directly or
    through a broader topic they are `part_of` (see the module docstring)."""
    wanted = sorted(set(topic_ids))
    if not wanted:
        return set()
    stops = stop_instructions(await graph.active_instructions())
    if not stops:
        return set()
    links = await part_of_links(graph, now)
    chains = {t: broader_topics(t, links) for t in wanted}
    entities = {e.id: e for e in await graph.get_entities({i for c in chains.values() for i in c})}
    covered: dict[int, bool] = {}

    def covers(entity_id: int) -> bool:
        if entity_id not in covered:
            entity = entities.get(entity_id)
            covered[entity_id] = any(
                s.object_id == entity_id or (entity is not None and _names_in(entity, s.text))
                for s in stops
            )
        return covered[entity_id]

    return {t for t, chain in chains.items() if any(covers(i) for i in chain)}


async def apply_suppression(
    graph: GraphStore, store: SuggestionStore, now: datetime
) -> list[Suggestion]:
    """Mark pending suggestions whose topic is suppressed; returns them."""
    pending = await store.list(statuses=[SuggestionStatus.PENDING])
    topics = {s.topic_id for s in pending if s.topic_id is not None}
    hit = await suppressed_topics(graph, topics, now)
    ids = [s.id for s in pending if s.topic_id in hit]
    return await store.set_status(ids, SuggestionStatus.SUPPRESSED) if ids else []


async def still_valid(graph: GraphStore, suggestion: Suggestion, now: datetime) -> str | None:
    """Why a suggestion must not be said now ("suppressed" or "stale": a statement it
    rests on is no longer current), or None."""
    if suggestion.topic_id is not None and await suppressed_topics(
        graph, [suggestion.topic_id], now
    ):
        return "suppressed"
    found = await graph.get_statements(list(suggestion.statement_ids))
    if len(found) != len(suggestion.statement_ids) or not all(s.is_current(now) for s in found):
        return "stale"
    return None


def vetter(
    graph: GraphStore, store: SuggestionStore, clock: Callable[[], datetime] = utc_now
) -> Vet:
    """The `SuggestionService` vet: checks `still_valid` and marks the suggestion
    suppressed or dropped when it fails."""

    async def vet(suggestion: Suggestion) -> bool:
        reason = await still_valid(graph, suggestion, clock())
        if reason is None:
            return True
        status = SuggestionStatus.SUPPRESSED if reason == "suppressed" else SuggestionStatus.DROPPED
        await store.set_status([suggestion.id], status)
        log.info("suggestion %d not said: %s", suggestion.id, reason)
        return False

    return vet


async def select_candidates(
    graph: GraphStore,
    store: SuggestionStore,
    now: datetime,
    *,
    policy: SuggestionPolicy | None = None,
    zone: tzinfo | None = None,
    feedback: FeedbackPolicy | None = None,
) -> list[Candidate]:
    """The candidates for this run (see the module docstring), best first.
    `feedback` defaults to `FeedbackPolicy` with `policy.cooloff`."""
    policy = policy or SuggestionPolicy()
    feedback = feedback or FeedbackPolicy(cooloff=policy.cooloff)
    pending = await store.list(statuses=[SuggestionStatus.PENDING])
    mine_pending = [s for s in pending if s.kind is SuggestionKind.SUGGESTION]
    room = min(policy.max_candidates, policy.max_pending - len(mine_pending))
    if room <= 0:
        return []
    delivered = await store.list(statuses=[SuggestionStatus.DELIVERED])
    if paused_until(delivered, SuggestionKind.SUGGESTION, now, feedback) is not None:
        return []
    recent = [
        s
        for s in delivered
        if s.delivered_at is not None and now - s.delivered_at <= feedback.cooloff
    ]
    busy_topics = {s.topic_id for s in pending if s.topic_id is not None}
    busy_topics |= cooling_topics(delivered, now, feedback)
    busy_statements = {i for s in (*pending, *recent) for i in s.statement_ids}

    kinds = [
        StatementKind.FOCUS,
        StatementKind.INTEREST,
        StatementKind.GOAL,
        StatementKind.FACT,
        StatementKind.DECISION,
    ]
    mine = [s for s in await graph.current_statements(USER_ENTITY_ID, kinds=kinds) if _safe(s)]
    ranked: list[tuple[tuple[object, ...], Statement, date | None]] = []
    for s in mine:
        on = None
        if s.valid_from is not None and now < s.valid_from <= now + policy.date_horizon:
            on = _local(s.valid_from, zone).date()
            ranked.append(((0, on.toordinal(), s.id), s, on))
        elif s.kind == StatementKind.FOCUS:
            ranked.append(((1, -s.confidence, -s.id), s, None))
        elif s.kind == StatementKind.GOAL:
            ranked.append(((2, -s.last_observed_at.timestamp(), -s.id), s, None))
        elif (
            s.kind == StatementKind.INTEREST and s.last_observed_at >= now - policy.interest_window
        ):
            ranked.append(((3, -s.last_observed_at.timestamp(), -s.id), s, None))
    ranked.sort(key=lambda item: item[0])

    topic_ids = {s.object_id for _, s, _ in ranked if s.object_id not in (None, USER_ENTITY_ID)}
    suppressed = await suppressed_topics(graph, topic_ids, now)  # type: ignore[arg-type]
    topics = {e.id: e for e in await graph.get_entities(topic_ids)}  # type: ignore[arg-type]

    chosen: list[Candidate] = []
    seen: set[int] = set()
    for _, statement, on in ranked:
        topic_id = statement.object_id if statement.object_id != USER_ENTITY_ID else None
        if statement.id in busy_statements:
            continue
        if topic_id is not None and (
            topic_id in busy_topics or topic_id in suppressed or topic_id in seen
        ):
            continue
        topic = topics.get(topic_id) if topic_id is not None else None
        supporting: list[Statement] = []
        if topic is not None:
            seen.add(topic.id)
            for other in await graph.neighbours(topic.id, limit=12):
                if other.id != statement.id and _safe(other) and other.is_current(now):
                    supporting.append(other)
                if len(supporting) >= policy.supporting:
                    break
        trigger = (
            SuggestionTrigger.ON_DATE if on is not None else SuggestionTrigger.CONVERSATION_START
        )
        chosen.append(Candidate(statement, topic, tuple(supporting), trigger, on))
        if len(chosen) >= room:
            break
    return chosen


class _Item(BaseModel):
    number: int
    text: str


class SuggestionAnswer(BaseModel):
    """The model's suggestions for the numbered topics."""

    suggestions: list[_Item]


def check_text(text: str, sources: Sequence[str], policy: SuggestionPolicy) -> str | None:
    """Why `text` must not be stored, or None (see the module docstring)."""
    if not text:
        return "empty"
    if len(text) > policy.max_chars or len(sentences(text)) > policy.max_sentences:
        return "too long"
    invented = unsupported_terms(text, [*sources, OPENERS])
    if invented:
        return "not in its statements: " + ", ".join(invented)
    return None


def _prompt(candidates: Sequence[Candidate], now: datetime, zone: tzinfo | None) -> str:
    local = _local(now, zone)
    parts = [f"Today is {local:%A} {local.day} {local:%B %Y}.", ""]
    for number, c in enumerate(candidates, start=1):
        name = c.topic.name if c.topic is not None else "something the user said"
        parts.append(f"{number}. Topic: {name}")
        parts.extend(f"- {line}" for line in c.lines())
        parts.append("")
    return "\n".join(parts).strip()


def _expiry(
    candidate: Candidate, now: datetime, policy: SuggestionPolicy, zone: tzinfo | None
) -> datetime:
    if candidate.on is not None:
        return _day_start(candidate.on + timedelta(days=2), zone)  # the end of the day after
    return now + policy.expiry


async def write_suggestions(
    gateway: LLMGateway,
    graph: GraphStore,
    store: SuggestionStore,
    *,
    now: datetime,
    role: str = "summary",
    policy: SuggestionPolicy | None = None,
    zone: tzinfo | None = None,
    dry_run: bool = False,
    feedback: FeedbackPolicy | None = None,
) -> SuggestionRun:
    """One run of the suggestion writer (see the module docstring). With `dry_run`
    nothing is stored or marked; the result says what would have been."""
    policy = policy or SuggestionPolicy()
    run = SuggestionRun()
    if not dry_run:
        run.expired = await store.expire(now)
        run.suppressed = len(await apply_suppression(graph, store, now))
    run.candidates = await select_candidates(
        graph, store, now, policy=policy, zone=zone, feedback=feedback
    )
    if not run.candidates:
        return run
    messages = [
        Message(role=Role.SYSTEM, content=load_prompt("suggestions")),
        Message(role=Role.USER, content=_prompt(run.candidates, now, zone)),
    ]
    answer = await gateway.generate(role, messages, SuggestionAnswer, priority=Priority.BACKGROUND)
    run.calls = 1
    local = _local(now, zone)
    today_line = f"Today is {local:%A} {local.day} {local:%B %Y}."
    used: set[int] = set()
    for item in answer.suggestions:
        if not 1 <= item.number <= len(run.candidates) or item.number in used:
            run.rejected.append((None, item.text, "no such topic, or a second one"))
            continue
        used.add(item.number)
        candidate = run.candidates[item.number - 1]
        text = plain_text(item.text)
        names = [candidate.topic.name, *candidate.topic.aliases] if candidate.topic else []
        reason = check_text(text, [*candidate.lines(), *names, today_line], policy)
        if reason is not None:
            run.rejected.append((candidate, text, reason))
            log.info("suggestion rejected (%s): %r", reason, text)
            continue
        run.written.append((candidate, text))
        if not dry_run:
            await store.add(
                NewSuggestion(
                    text=text,
                    topic_id=candidate.topic.id if candidate.topic is not None else None,
                    statement_ids=tuple(s.id for s in candidate.statements),
                    trigger=candidate.trigger,
                    not_before=None
                    if candidate.on is None
                    else max(local.date(), candidate.on - timedelta(days=1)),
                    expires_at=_expiry(candidate, now, policy, zone),
                )
            )
    run.skipped = [c for i, c in enumerate(run.candidates, start=1) if i not in used]
    log.info(
        "suggestions: %d candidate(s), %d written, %d rejected",
        len(run.candidates),
        len(run.written),
        len(run.rejected),
    )
    return run


def suggestions_handler(
    gateway: LLMGateway,
    graph: GraphStore,
    store: SuggestionStore | None,
    *,
    role: str = "summary",
    policy: SuggestionPolicy | None = None,
    clock: Callable[[], datetime] = utc_now,
    zone: tzinfo | None = None,
    feedback: FeedbackPolicy | None = None,
    questions: QuestionPolicy | None = None,
) -> Handler:
    """Handler for `SUGGEST_JOB`: records reactions to delivered items
    (`feedback.record_reactions`), then writes suggestions and questions
    (`asking.write_questions`). With no store (`[suggestions]` off) it does nothing
    and calls no model."""
    from lucy.memory.asking import write_questions
    from lucy.memory.feedback import record_reactions

    async def handle(job: Job) -> None:
        if store is None:
            return
        fb = feedback or FeedbackPolicy(cooloff=(policy or SuggestionPolicy()).cooloff)
        await record_reactions(graph, store, now=clock(), policy=fb)
        await write_suggestions(
            gateway, graph, store, now=clock(), role=role, policy=policy, zone=zone, feedback=fb
        )
        await write_questions(
            gateway, graph, store, now=clock(), role=role, policy=questions, feedback=fb
        )

    return handle
