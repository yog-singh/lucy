"""Writing questions on the local model (ADR 0030 section 7; docs/memory.md
"Questions").

Run by the daily `SUGGEST_JOB` after the suggestions (`write_questions`). What is
asked is chosen in code (`select_questions`); the `summary` model only words it
(`prompts/questions.md`). Two sources:

1. **A gap**: an entity that matters, about which Lucy holds very little. It
   matters when it is a person linked to the user by a current statement, or a
   topic of a current focus or interest. Very little: at most `gap_max_other`
   (1) current statement about it besides its links to the user (facts, focus
   or interest between the two): "Mira is the user's sister" and nothing else.
2. **An uncertain inference**: a current inferred habit or preference of the
   user with confidence under the "uncertain" line (`UNCERTAIN_BELOW`, 0.6), with
   no current stated statement of the same predicate and object (not confirmed or
   contradicted). It is worded as a yes/no check of Lucy's impression.

Every statement shown, and every statement about a gap entity, must be tagged
`Sensitivity.NONE`: a question is said aloud, so an entity with any sensitive or
unclassified statement is never asked about. Excluded: a topic suppressed by a
standing instruction (`suggesting.suppressed_topics`); a topic or statement with
a pending question; a topic within its cool-off (shared with suggestions,
`core.suggestions.cooling_topics`); a topic or statement asked about within
`question_repeat` (30 days), whatever the answer; everything while questions are
paused or `questions_per_week` is 0. At most `max_new` (2) a run, and none while
`max_pending` (2) questions are pending.

Code checks each text as a suggestion's (`suggesting.check_text`: length, two
sentences, names and numbers found in its lines) and also that it ends with a
question mark and holds exactly one.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Final, Literal

from pydantic import BaseModel

from lucy.core.gateway import LLMGateway, Priority
from lucy.core.suggestions import (
    FeedbackPolicy,
    NewSuggestion,
    SuggestionKind,
    SuggestionStatus,
    SuggestionStore,
    cooling_topics,
    paused_until,
)
from lucy.core.types import Message, Role
from lucy.memory.models import USER_ENTITY_ID, Entity, Origin, Sensitivity, Statement, StatementKind
from lucy.memory.ports import GraphStore
from lucy.memory.profile import plain_text
from lucy.memory.retrieval import UNCERTAIN_BELOW
from lucy.memory.suggesting import (
    OPENERS,
    SuggestionPolicy,
    check_text,
    suppressed_topics,
)
from lucy.prompts import load_prompt

log = logging.getLogger(__name__)

#: Words a spoken question may start with that are not names.
QUESTION_OPENERS: Final = (
    "what who where when which how why is are do does did have has was were could "
    "would anything something impression right usually"
)
CHECKED_KINDS: Final = (StatementKind.HABIT, StatementKind.PREFERENCE)


@dataclass(frozen=True)
class QuestionPolicy:
    """Starting values, chosen without data."""

    max_new: int = 2
    max_pending: int = 2
    expiry: timedelta = timedelta(days=3)
    uncertain_below: float = UNCERTAIN_BELOW
    gap_max_other: int = 1
    max_chars: int = 160
    max_sentences: int = 2


@dataclass(frozen=True)
class QuestionCandidate:
    """One thing Lucy could ask, chosen in code."""

    source: Literal["gap", "inference"]
    statements: tuple[Statement, ...]
    topic: Entity | None

    def lines(self) -> list[str]:
        return [" ".join(s.text.split()) for s in self.statements]


@dataclass
class QuestionRun:
    candidates: list[QuestionCandidate] = field(default_factory=list)
    written: list[tuple[QuestionCandidate, str]] = field(default_factory=list)
    rejected: list[tuple[QuestionCandidate | None, str, str]] = field(default_factory=list)
    calls: int = 0
    skipped: str | None = None


def _safe(statement: Statement) -> bool:
    return statement.sensitivity == Sensitivity.NONE


def _other_end(statement: Statement) -> int | None:
    if statement.subject_id == USER_ENTITY_ID:
        return statement.object_id if statement.object_id != USER_ENTITY_ID else None
    if statement.object_id == USER_ENTITY_ID:
        return statement.subject_id
    return None


#: Kinds of a statement between the user and an entity that only say it is linked.
LINK_KINDS: Final = (StatementKind.FACT, StatementKind.FOCUS, StatementKind.INTEREST)


def _link(statement: Statement, entity_id: int) -> bool:
    """Whether `statement` is a link between the user and `entity_id` (a fact, focus or
    interest between the two); a goal, opinion or anything else about it is not."""
    return _other_end(statement) == entity_id and statement.kind in LINK_KINDS


async def select_questions(
    graph: GraphStore,
    store: SuggestionStore,
    now: datetime,
    *,
    policy: QuestionPolicy | None = None,
    feedback: FeedbackPolicy | None = None,
) -> list[QuestionCandidate]:
    """The questions worth asking now, best first (see the module docstring)."""
    policy = policy or QuestionPolicy()
    feedback = feedback or FeedbackPolicy()
    if feedback.questions_per_week < 1:
        return []
    pending = [
        s
        for s in await store.list(statuses=[SuggestionStatus.PENDING])
        if s.kind is SuggestionKind.QUESTION
    ]
    room = min(policy.max_new, policy.max_pending - len(pending))
    if room <= 0:
        return []
    delivered = await store.list(statuses=[SuggestionStatus.DELIVERED])
    if paused_until(delivered, SuggestionKind.QUESTION, now, feedback) is not None:
        return []
    asked = [
        s
        for s in delivered
        if s.kind is SuggestionKind.QUESTION
        and s.delivered_at is not None
        and now - s.delivered_at <= feedback.question_repeat
    ]
    busy_topics = {s.topic_id for s in (*pending, *asked) if s.topic_id is not None}
    busy_topics |= cooling_topics(delivered, now, feedback)
    busy_statements = {i for s in (*pending, *asked) for i in s.statement_ids}

    found: list[QuestionCandidate] = []
    links = await graph.neighbours(USER_ENTITY_ID)
    by_entity: dict[int, list[Statement]] = {}
    for s in links:
        other = _other_end(s)
        if other is not None and s.is_current(now):
            by_entity.setdefault(other, []).append(s)
    entities = {e.id: e for e in await graph.get_entities(by_entity)}
    people: list[QuestionCandidate] = []
    topics: list[QuestionCandidate] = []
    for entity_id, its_links in sorted(by_entity.items()):
        entity = entities.get(entity_id)
        if entity is None:
            continue
        is_person = entity.type.lower() == "person"
        is_topic = any(s.kind in (StatementKind.FOCUS, StatementKind.INTEREST) for s in its_links)
        if not (is_person or is_topic):
            continue
        about = [s for s in await graph.neighbours(entity_id) if s.is_current(now)]
        others = [s for s in about if not _link(s, entity_id)]
        if len(others) > policy.gap_max_other or not about or not all(_safe(s) for s in about):
            continue
        candidate = QuestionCandidate("gap", tuple(about), entity)
        (people if is_person else topics).append(candidate)

    inferences: list[QuestionCandidate] = []
    mine = await graph.current_statements(USER_ENTITY_ID, kinds=list(CHECKED_KINDS))
    stated = {(s.predicate, s.object_id, s.object_value) for s in mine if s.origin is Origin.STATED}
    for s in sorted(mine, key=lambda s: (-s.confidence, s.id)):
        if s.origin is not Origin.INFERRED or s.confidence >= policy.uncertain_below:
            continue
        if not _safe(s) or (s.predicate, s.object_id, s.object_value) in stated:
            continue
        topic_id = s.object_id if s.object_id not in (None, USER_ENTITY_ID) else None
        topic = (await graph.get_entities([topic_id]) or [None])[0] if topic_id else None
        inferences.append(QuestionCandidate("inference", (s,), topic))

    # A person gap, then an inference, then a topic gap, then the rest in that order.
    ordered: list[QuestionCandidate] = []
    for group in (people, inferences, topics):
        if group:
            ordered.append(group.pop(0))
    ordered += people + inferences + topics

    topic_ids = {c.topic.id for c in ordered if c.topic is not None}
    suppressed = await suppressed_topics(graph, topic_ids, now)
    seen: set[int] = set()
    for candidate in ordered:
        topic_id = candidate.topic.id if candidate.topic is not None else None
        if topic_id is not None and (
            topic_id in busy_topics or topic_id in suppressed or topic_id in seen
        ):
            continue
        if any(s.id in busy_statements for s in candidate.statements):
            continue
        if topic_id is not None:
            seen.add(topic_id)
        found.append(candidate)
        if len(found) >= room:
            break
    return found


class _Item(BaseModel):
    number: int
    text: str


class QuestionAnswer(BaseModel):
    """The model's questions for the numbered items."""

    questions: list[_Item]


def check_question(text: str, sources: Sequence[str], policy: QuestionPolicy) -> str | None:
    """Why `text` must not be stored, or None (see the module docstring)."""
    reason = check_text(
        text,
        [*sources, QUESTION_OPENERS],
        SuggestionPolicy(max_chars=policy.max_chars, max_sentences=policy.max_sentences),
    )
    if reason is not None:
        return reason
    if not text.rstrip().endswith("?"):
        return "not a question"
    if text.count("?") != 1:
        return "more than one question"
    return None


def _prompt(candidates: Sequence[QuestionCandidate]) -> str:
    parts: list[str] = []
    for number, c in enumerate(candidates, start=1):
        if c.source == "gap":
            name = c.topic.name if c.topic is not None else "someone"
            parts.append(f"{number}. Learn more about: {name}")
            parts.extend(f"- {line}" for line in c.lines())
        else:
            parts.append(f"{number}. Check an impression (not confirmed):")
            parts.extend(f"- {line}" for line in c.lines())
        parts.append("")
    return "\n".join(parts).strip()


async def write_questions(
    gateway: LLMGateway,
    graph: GraphStore,
    store: SuggestionStore,
    *,
    now: datetime,
    role: str = "summary",
    policy: QuestionPolicy | None = None,
    feedback: FeedbackPolicy | None = None,
    dry_run: bool = False,
) -> QuestionRun:
    """One run of the question writer (see the module docstring). With `dry_run`
    nothing is stored; the result says what would have been."""
    policy = policy or QuestionPolicy()
    run = QuestionRun()
    run.candidates = await select_questions(graph, store, now, policy=policy, feedback=feedback)
    if not run.candidates:
        return run
    messages = [
        Message(role=Role.SYSTEM, content=load_prompt("questions")),
        Message(role=Role.USER, content=_prompt(run.candidates)),
    ]
    answer = await gateway.generate(role, messages, QuestionAnswer, priority=Priority.BACKGROUND)
    run.calls = 1
    used: set[int] = set()
    for item in answer.questions:
        if not 1 <= item.number <= len(run.candidates) or item.number in used:
            run.rejected.append((None, item.text, "no such item, or a second one"))
            continue
        used.add(item.number)
        candidate = run.candidates[item.number - 1]
        text = plain_text(item.text)
        names = [candidate.topic.name, *candidate.topic.aliases] if candidate.topic else []
        reason = check_question(text, [*candidate.lines(), *names, OPENERS], policy)
        if reason is not None:
            run.rejected.append((candidate, text, reason))
            log.info("question rejected (%s): %r", reason, text)
            continue
        run.written.append((candidate, text))
        if not dry_run:
            await store.add(
                NewSuggestion(
                    kind=SuggestionKind.QUESTION,
                    text=text,
                    topic_id=candidate.topic.id if candidate.topic is not None else None,
                    statement_ids=tuple(s.id for s in candidate.statements),
                    expires_at=now + policy.expiry,
                )
            )
    log.info(
        "questions: %d candidate(s), %d written, %d rejected",
        len(run.candidates),
        len(run.written),
        len(run.rejected),
    )
    return run
