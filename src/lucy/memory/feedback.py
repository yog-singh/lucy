"""How the user took a delivered suggestion or question (ADR 0030 section 8), and the
answer to an inference check (section 7), in code with no model call.

`record_reactions` runs after the extraction backlog drains (a conversation has
gone quiet) and at the start of the daily suggestions job, so it works across
restarts. For every DELIVERED row with no reaction yet:

- `interrupted`: the delivery turn has a `PlaybackInterrupted` (or ended
  interrupted);
- otherwise the first user message in the same session after the delivery turn,
  if it came within `FeedbackPolicy.window` (2 minutes) of delivery:
  `declined` when it is a plain refusal from `DECLINES` and nothing else
  ("no thanks", "not now", "stop"; a bare "no" also, but not after a question,
  where "no" answers it), else `answered`;
- `ignored`: no such message, once the window is over. Before then the row is
  left for the next pass.

The reaction is stored on the row (`set_reaction`, only while it has none) and as
a `reaction` observation on the row's topic, attached to the delivery turn and
sourced from its assistant message plus the answer or interruption. Writing it
replaces the delivery turn's observations, so a retried pass does not double it;
the observation model pass never writes to a delivery turn (it has no user
message), and reactions never count towards a focus (`focus.COUNTING_TYPES`).

`settle_inference_checks`: when the answer to a delivered inference check (a
question resting on an inferred statement) is a plain affirmation from
`AFFIRMS` ("yes", "that's right") the inferred statement is superseded by the
same statement as stated, sourced from the answer; a plain denial from `DENIES`
("no", "that's wrong") ends it at the answer's time. Anything else, a refusal
("not now") included, changes nothing: extraction reads the answer as any other
turn, with the question in its context.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Final

from lucy.core.events import AssistantMessage, PlaybackInterrupted, TurnEnded, UserMessage
from lucy.core.jobs import utc_now
from lucy.core.suggestions import (
    FeedbackPolicy,
    Reaction,
    Suggestion,
    SuggestionKind,
    SuggestionStatus,
    SuggestionStore,
)
from lucy.memory.models import (
    EpisodeRecord,
    NewObservation,
    NewStatement,
    ObservationType,
    Origin,
    StatementKind,
)
from lucy.memory.policy import MemoryPolicy
from lucy.memory.ports import GraphStore

log = logging.getLogger(__name__)

#: The inferred kinds a question may check (`lucy.memory.asking`).
CHECKED_KINDS: Final = frozenset({StatementKind.HABIT, StatementKind.PREFERENCE})

#: Plain refusals: the whole message, compared after `plain_words`.
DECLINES: Final = frozenset(
    {
        "no",
        "nope",
        "nah",
        "no thanks",
        "no thank you",
        "nah thanks",
        "nope thanks",
        "not now",
        "not right now",
        "not today",
        "not now thanks",
        "not now thank you",
        "no not now",
        "maybe later",
        "later",
        "stop",
        "please stop",
        "stop it",
        "no need",
        "not interested",
        "skip",
        "skip it",
        "leave it",
    }
)
#: Plain answers to a yes/no question: "no" answers a question, it does not refuse it.
DENIES: Final = frozenset(
    {
        "no",
        "nope",
        "nah",
        "no that's wrong",
        "that's wrong",
        "that's not right",
        "no that's not right",
        "not really",
        "no not really",
        "wrong",
        "incorrect",
        "not true",
        "that's not true",
        "no it's not",
        "no i don't",
        "not anymore",
        "not any more",
        "no not anymore",
        "no not any more",
        "i don't anymore",
        "no i don't anymore",
        "i stopped",
        "no i stopped",
        "i stopped doing that",
        "no i stopped doing that",
        "i don't do that anymore",
        "no i don't do that anymore",
    }
)
AFFIRMS: Final = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "right",
        "correct",
        "exactly",
        "true",
        "that's right",
        "yes that's right",
        "yeah that's right",
        "yes it is",
        "yes i do",
        "that's correct",
        "yes that's correct",
        "yes correct",
        "yes right",
        "yeah right",
        "spot on",
        "absolutely",
        "definitely",
        "sure is",
    }
)
_FILLER: Final = ("lucy", "um", "uh", "oh", "well", "ok", "okay", "hmm")
_NOTES: Final = {
    Reaction.ANSWERED: "Answered",
    Reaction.IGNORED: "Ignored",
    Reaction.DECLINED: "Declined",
    Reaction.INTERRUPTED: "Interrupted",
}


def plain_words(text: str) -> str:
    """`text` lower-cased, without punctuation or leading and trailing filler words
    ("okay", "Lucy", "um"), single-spaced: what the word lists are compared with."""
    words = re.sub(r"[^\w' ]+", " ", text.lower().replace("\u2019", "'")).split()
    while words and words[0] in _FILLER:
        words = words[1:]
    while words and words[-1] in _FILLER:
        words = words[:-1]
    return " ".join(words)


def declined(text: str, kind: SuggestionKind) -> bool:
    """Whether `text` is a plain refusal of an item of `kind` and nothing else."""
    words = plain_words(text)
    if kind is SuggestionKind.QUESTION and words in DENIES:
        return False
    return words in DECLINES


@dataclass
class ReactionRun:
    recorded: list[Suggestion] = field(default_factory=list)
    waiting: int = 0
    """Delivered rows whose window is not over yet."""
    settled: list[tuple[int, str]] = field(default_factory=list)
    """(statement id, "confirmed" or "closed") by `settle_inference_checks`."""


@dataclass(frozen=True)
class _Judged:
    reaction: Reaction
    at: datetime
    sources: tuple[int, ...]
    delivery: EpisodeRecord | None
    answer: EpisodeRecord | None = None


def _interrupted(turn: list[EpisodeRecord]) -> EpisodeRecord | None:
    for record in turn:
        event = record.event
        if isinstance(event, PlaybackInterrupted):
            return record
        if isinstance(event, TurnEnded) and event.reason == "interrupted":
            return record
        if isinstance(event, AssistantMessage) and event.interrupted:
            return record
    return None


async def _judge(
    graph: GraphStore, row: Suggestion, now: datetime, policy: FeedbackPolicy
) -> _Judged | None:
    assert row.delivered_at is not None
    over = now - row.delivered_at > policy.window
    ignored_at = row.delivered_at + policy.window
    turn = await graph.turn_episodes(row.delivered_turn, types=None) if row.delivered_turn else []
    said = [r for r in turn if isinstance(r.event, AssistantMessage) and r.event.text.strip()]
    delivery = said[-1] if said else None
    base = tuple(r.id for r in said)
    cut = _interrupted(turn)
    if cut is not None:
        return _Judged(Reaction.INTERRUPTED, cut.event.ts, (*base, cut.id), delivery)
    if not turn:
        return _Judged(Reaction.IGNORED, ignored_at, (), None) if over else None
    after = await graph.episodes_after(turn[-1].id, 50, types=None)
    answer = next(
        (r for r in after if isinstance(r.event, UserMessage) and r.event.turn_id is not None),
        None,
    )
    if answer is not None and answer.event.ts - row.delivered_at <= policy.window:
        text = answer.event.text  # type: ignore[attr-defined]
        reaction = Reaction.DECLINED if declined(text, row.kind) else Reaction.ANSWERED
        return _Judged(reaction, answer.event.ts, (*base, answer.id), delivery, answer)
    if not over:
        return None
    return _Judged(Reaction.IGNORED, ignored_at, base, delivery)


async def _conversation_start(graph: GraphStore, delivery: EpisodeRecord) -> datetime:
    before = await graph.episodes_before(delivery.id, 1, types=["user_message"])
    return before[-1].event.ts if before else delivery.event.ts


async def record_reactions(
    graph: GraphStore,
    store: SuggestionStore,
    *,
    now: datetime,
    policy: FeedbackPolicy | None = None,
    memory_policy: MemoryPolicy | None = None,
    settle: bool = True,
) -> ReactionRun:
    """Record the reaction of every delivered row that has none yet (see the module
    docstring), then settle answered inference checks. Idempotent."""
    policy = policy or FeedbackPolicy()
    run = ReactionRun()
    open_rows = [
        s for s in await store.list(statuses=[SuggestionStatus.DELIVERED]) if s.reaction is None
    ]
    for row in sorted(open_rows, key=lambda s: s.id):
        judged = await _judge(graph, row, now, policy)
        if judged is None:
            run.waiting += 1
            continue
        if judged.delivery is not None and row.delivered_turn and judged.sources:
            delivered_at = judged.delivery.event.ts
            observation = NewObservation(
                type=ObservationType.REACTION,
                topic_id=row.topic_id,
                note=f"{_NOTES[judged.reaction]} Lucy's {row.kind.value}",
                turn_id=row.delivered_turn,
                observed_at=delivered_at,
                conversation_start=min(
                    await _conversation_start(graph, judged.delivery), delivered_at
                ),
            )
            await graph.replace_observations([row.delivered_turn], [(observation, judged.sources)])
        saved = await store.set_reaction(row.id, judged.reaction, judged.at)
        if saved is not None:
            run.recorded.append(saved)
            log.info("%s %d: %s", row.kind.value, row.id, judged.reaction.value)
        if (
            settle
            and judged.answer is not None
            and judged.reaction is Reaction.ANSWERED
            and row.kind is SuggestionKind.QUESTION
        ):
            settled = await settle_inference_check(
                graph, row, judged.answer, memory_policy or MemoryPolicy()
            )
            if settled is not None:
                run.settled.append(settled)
    return run


async def settle_inference_check(
    graph: GraphStore, question: Suggestion, answer: EpisodeRecord, policy: MemoryPolicy
) -> tuple[int, str] | None:
    """Confirm or close the inferred statement a question checked, when `answer` is a
    plain affirmation or denial (module docstring); None when nothing changed."""
    words = plain_words(answer.event.text)  # type: ignore[attr-defined]
    if words not in AFFIRMS and words not in DENIES:
        return None
    statements = await graph.get_statements(list(question.statement_ids))
    inferred = [s for s in statements if s.origin is Origin.INFERRED and s.kind in CHECKED_KINDS]
    if len(inferred) != 1 or not inferred[0].is_current(answer.event.ts):
        return None
    old = inferred[0]
    if words in DENIES:
        await graph.invalidate(old.id, answer.event.ts)
        return old.id, "closed"
    await graph.supersede(
        old.id,
        NewStatement(
            subject_id=old.subject_id,
            predicate=old.predicate,
            object_id=old.object_id,
            object_value=old.object_value,
            text=old.text,
            kind=old.kind,
            origin=Origin.STATED,
            confidence=policy.initial_confidence(Origin.STATED),
            observed_at=answer.event.ts,
            valid_from=old.valid_from,
            sensitivity=old.sensitivity,
        ),
        [answer.id],
    )
    return old.id, "confirmed"


def reactions_runner(
    graph: GraphStore,
    store: SuggestionStore | None,
    *,
    policy: FeedbackPolicy | None = None,
    clock: Callable[[], datetime] = utc_now,
) -> Callable[[], object]:
    """A no-argument coroutine function running `record_reactions` (nothing without
    a store)."""

    async def run() -> ReactionRun | None:
        if store is None:
            return None
        return await record_reactions(graph, store, now=clock(), policy=policy)

    return run
