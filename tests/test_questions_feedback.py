"""Questions and feedback (ADR 0030 sections 7 and 8): what is asked, chosen in code;
the checks on the model's wording; the weekly limit and the slot; the answer in
extraction's context and the plain yes or no to an inference check; reactions and
what they do to later items. All people, places and statements here are invented."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from lucy.core.events import (
    AssistantMessage,
    PlaybackInterrupted,
    TimerFired,
    TurnEnded,
    UserMessage,
)
from lucy.core.gateway import LLMGateway
from lucy.core.suggestions import (
    FeedbackPolicy,
    NewSuggestion,
    Reaction,
    Suggestion,
    SuggestionKind,
    SuggestionStatus,
    SuggestionTrigger,
    cooling_topics,
    paused_kinds,
    paused_until,
    topic_cooloff,
)
from lucy.memory.asking import QuestionPolicy, check_question, select_questions, write_questions
from lucy.memory.extraction import Extractor
from lucy.memory.feedback import AFFIRMS, DENIES, declined, plain_words, record_reactions
from lucy.memory.focus import counting_by_topic
from lucy.memory.graph_store import SQLiteGraphStore
from lucy.memory.models import (
    USER_ENTITY_ID,
    ObservationType,
    Origin,
    Sensitivity,
    StatementKind,
)
from lucy.memory.sqlite_store import SQLiteMemoryStore
from lucy.memory.sqlite_suggestions import SQLiteSuggestionStore
from tests.fakes import FakeLLM
from tests.graph_support import T0, Clock, HashingEmbedder, log, new
from tests.memory_extraction_support import extraction, reply

N = Sensitivity.NONE
K = StatementKind
DAY = timedelta(days=1)
Q = SuggestionKind.QUESTION
S = SuggestionKind.SUGGESTION


@pytest.fixture
def clock() -> Clock:
    return Clock(T0)


@pytest.fixture
async def graph(tmp_path: Path, clock: Clock) -> AsyncIterator[SQLiteGraphStore]:
    async with SQLiteGraphStore(tmp_path / "lucy.db", HashingEmbedder(), clock=clock) as g:
        yield g


@pytest.fixture
async def store(tmp_path: Path, clock: Clock) -> AsyncIterator[SQLiteSuggestionStore]:
    async with SQLiteSuggestionStore(tmp_path / "lucy.db", clock=clock) as s:
        yield s


@pytest.fixture
async def memory(tmp_path: Path) -> AsyncIterator[SQLiteMemoryStore]:
    async with SQLiteMemoryStore(tmp_path / "lucy.db") as m:
        yield m


async def person(graph: SQLiteGraphStore, name: str) -> int:
    return (await graph.create_entity("person", name)).id


async def say(graph: SQLiteGraphStore, text: str, **kwargs: Any) -> int:
    kwargs.setdefault("sensitivity", N)
    return (await graph.add_statement(new(text, **kwargs))).id


async def sister(graph: SQLiteGraphStore, name: str = "Mira", **kwargs: Any) -> tuple[int, int]:
    pid = await person(graph, name)
    sid = await say(graph, f"{name} is the user's sister.", object_id=pid, **kwargs)
    return pid, sid


async def guess(graph: SQLiteGraphStore, text: str, confidence: float = 0.45, **kwargs) -> int:
    return await say(
        graph, text, kind=K.HABIT, origin=Origin.INFERRED, confidence=confidence, **kwargs
    )


def row(
    id: int,
    kind: SuggestionKind,
    at: datetime,
    reaction: Reaction | None,
    topic: int | None = None,
) -> Suggestion:
    return Suggestion(
        id=id,
        kind=kind,
        text="x",
        topic_id=topic,
        statement_ids=(1,),
        trigger=SuggestionTrigger.CONVERSATION_START,
        not_before=None,
        expires_at=at + DAY,
        status=SuggestionStatus.DELIVERED,
        created_at=at,
        updated_at=at,
        delivered_at=at,
        reaction=reaction,
    )


async def delivered(
    store: SQLiteSuggestionStore,
    clock: Clock,
    statement_id: int,
    *,
    kind: SuggestionKind = Q,
    topic_id: int | None = None,
    at: datetime | None = None,
    reaction: Reaction | None = None,
    turn: str = "t1",
    text: str = "What does Mira do?",
) -> Suggestion:
    """Add, claim and deliver one item at `at` (the clock is set there)."""
    clock.now = at or clock.now
    saved = await store.add(
        NewSuggestion(
            kind=kind,
            text=text,
            topic_id=topic_id,
            statement_ids=(statement_id,),
            expires_at=clock.now + DAY,
        )
    )
    day = clock.now.replace(hour=0, minute=0, second=0, microsecond=0)
    got = await store.claim_next(clock.now, clock.now.date(), day, "o", kinds=[kind])
    assert got is not None and got.id == saved.id
    done = await store.mark_delivered(saved.id, "o", "s", turn)
    assert done is not None
    if reaction is not None:
        done = await store.set_reaction(saved.id, reaction, clock.now)
        assert done is not None
    return done


# --- What is asked ----------------------------------------------------------------


async def test_a_person_known_only_by_a_link_is_a_gap(graph, store) -> None:
    mira, link = await sister(graph)
    (found,) = await select_questions(graph, store, T0)
    assert found.source == "gap" and found.topic is not None and found.topic.id == mira
    assert [s.id for s in found.statements] == [link]
    # One more thing known is still little; two is enough.
    await say(graph, "Mira lives in Pune.", subject_id=mira)
    assert len(await select_questions(graph, store, T0)) == 1
    await say(graph, "Mira is a vet.", subject_id=mira)
    assert await select_questions(graph, store, T0) == []


async def test_sensitive_or_unclassified_entities_are_never_asked_about(graph, store) -> None:
    sam = await person(graph, "Sam")
    rel = Sensitivity.RELATIONSHIPS
    await say(graph, "The user is seeing Sam.", object_id=sam, sensitivity=rel)
    leo = await person(graph, "Leo")
    await say(graph, "Leo is the user's cousin.", object_id=leo, sensitivity=None)
    mira, _ = await sister(graph)
    await say(graph, "Mira has asthma.", subject_id=mira, sensitivity=Sensitivity.HEALTH)
    await guess(graph, "The user skips breakfast when anxious.", sensitivity=Sensitivity.HEALTH)
    assert await select_questions(graph, store, T0) == []


async def test_an_uncertain_inference_is_checked_unless_confirmed(graph, store) -> None:
    low = await guess(graph, "The user usually skips lunch on Fridays.", predicate="skips_lunch")
    await guess(graph, "The user swims on Sundays.", confidence=0.8)
    (found,) = await select_questions(graph, store, T0)
    assert found.source == "inference" and [s.id for s in found.statements] == [low]
    # A stated statement with the same predicate and object confirms or contradicts it.
    await say(
        graph, "The user never skips lunch.", kind=K.HABIT, predicate="skips_lunch", confidence=0.9
    )
    assert await select_questions(graph, store, T0) == []


async def test_a_topic_of_focus_with_nothing_else_is_a_gap(graph, store) -> None:
    kites = (await graph.create_entity("topic", "kite flying")).id
    await say(graph, "The user is focused on kite flying.", kind=K.FOCUS, object_id=kites)
    (found,) = await select_questions(graph, store, T0)
    assert found.source == "gap" and found.topic is not None and found.topic.id == kites


async def test_a_suppressed_topic_is_never_asked_about(graph, store) -> None:
    kites = (await graph.create_entity("topic", "kite flying")).id
    await say(graph, "The user is focused on kite flying.", kind=K.FOCUS, object_id=kites)
    await say(graph, "Stop talking about kite flying.", kind=K.INSTRUCTION)
    assert await select_questions(graph, store, T0) == []


async def test_pending_cool_off_and_asked_within_30_days_exclude(graph, store, clock) -> None:
    mira, link = await sister(graph)
    pending = await store.add(
        NewSuggestion(
            kind=Q,
            text="What does Mira do?",
            topic_id=mira,
            statement_ids=(link,),
            expires_at=T0 + DAY,
        )
    )
    assert await select_questions(graph, store, T0) == []  # one pending question per entity
    await store.set_status([pending.id], SuggestionStatus.DROPPED)
    # A suggestion on the topic within its cool-off.
    await delivered(store, clock, link, kind=S, topic_id=mira, at=T0, reaction=Reaction.ANSWERED)
    assert await select_questions(graph, store, T0 + DAY) == []
    assert len(await select_questions(graph, store, T0 + 8 * DAY)) == 1
    # Asked 20 days ago and answered: not again within 30 days.
    await delivered(
        store, clock, link, topic_id=mira, at=T0 + 9 * DAY, reaction=Reaction.ANSWERED, turn="t2"
    )
    assert await select_questions(graph, store, T0 + 29 * DAY) == []
    assert len(await select_questions(graph, store, T0 + 40 * DAY)) == 1


async def test_at_most_one_question_per_entity_and_none_when_off(graph, store) -> None:
    mira, _ = await sister(graph)
    await say(graph, "The user is focused on Mira.", kind=K.FOCUS, object_id=mira)
    assert len(await select_questions(graph, store, T0)) == 1
    off = FeedbackPolicy(questions_per_week=0)
    assert await select_questions(graph, store, T0, feedback=off) == []


# --- Wording ----------------------------------------------------------------------


def test_check_question_rejects_what_is_not_one_supported_question() -> None:
    lines = ["Mira is the user's sister."]
    policy = QuestionPolicy()
    assert check_question("What does your sister Mira do?", lines, policy) is None
    assert check_question("Mira is your sister.", lines, policy) == "not a question"
    assert check_question("Is Mira older? Where does she live?", lines, policy) == (
        "more than one question"
    )
    assert "Pune" in (check_question("Does Mira still live in Pune?", lines, policy) or "")
    assert check_question("Is Mira 30?", lines, policy) is not None
    assert check_question("What does Mira do? " + "Really " * 40 + "?", lines, policy) is not None
    check = "I have the impression you usually skip lunch on Fridays. Is that right?"
    assert check_question(check, ["The user usually skips lunch on Fridays."], policy) is None


async def test_write_questions_stores_good_ones_and_rejects_the_rest(graph, store) -> None:
    await sister(graph)
    await guess(graph, "The user usually skips lunch on Fridays.")
    llm = FakeLLM(
        [
            reply(
                {
                    "questions": [
                        {"number": 1, "text": "What does your sister Mira do?"},
                        {"number": 2, "text": "Do you skip lunch on Fridays at Acme?"},
                    ]
                }
            )
        ]
    )
    run = await write_questions(LLMGateway({"summary": llm}), graph, store, now=T0)
    assert [t for _, t in run.written] == ["What does your sister Mira do?"]
    assert len(run.rejected) == 1 and "Acme" in run.rejected[0][2]
    (saved,) = await store.list()
    assert saved.kind is Q and saved.status is SuggestionStatus.PENDING
    prompt = llm.calls[0][-1].content
    assert "Learn more about: Mira" in prompt and "Check an impression" in prompt


# --- The weekly limit and the slot ------------------------------------------------


async def test_the_weekly_question_limit_holds_across_two_stores(
    tmp_path, graph, store, clock
) -> None:
    sid = await say(graph, "Mira is the user's sister.")
    async with SQLiteSuggestionStore(tmp_path / "lucy.db", clock=clock) as other:
        for day in (0, 1):
            await delivered(store if day == 0 else other, clock, sid, at=T0 + day * DAY)
        for _ in range(2):
            await store.add(
                NewSuggestion(kind=Q, text="Q?", statement_ids=(sid,), expires_at=T0 + 30 * DAY)
            )
        at = T0 + 2 * DAY
        start = at.replace(hour=0)
        assert await other.claim_next(at, at.date(), start, "b") is None
        assert await store.claim_next(at, at.date(), start, "a") is None
        # A suggestion may still take the day's slot.
        hand = NewSuggestion(text="Want a hand?", statement_ids=(sid,), expires_at=at + DAY)
        await store.add(hand)
        got = await other.claim_next(at, at.date(), start, "b")
        assert got is not None and got.kind is S
        # Seven days after the first question there is room for one again.
        later = T0 + 7 * DAY + timedelta(minutes=1)
        got = await store.claim_next(later, later.date(), later.replace(hour=0), "a")
        assert got is not None and got.kind is Q


async def test_the_slot_alternates_and_a_dated_suggestion_goes_first(graph, store, clock) -> None:
    sid = await say(graph, "Mira is the user's sister.")

    async def add(kind: SuggestionKind, **kw: Any) -> int:
        kw.setdefault("expires_at", T0 + 30 * DAY)
        item = NewSuggestion(kind=kind, text="Hi?", statement_ids=(sid,), **kw)
        return (await store.add(item)).id

    question = await add(Q, expires_at=T0 + 2 * DAY)  # expires first
    suggestion = await add(S)
    start = T0.replace(hour=0)
    first = await store.claim_next(T0, T0.date(), start, "a")
    assert first is not None and first.id == suggestion  # nothing said yet: a suggestion
    await store.mark_delivered(first.id, "a", "s", "t1")
    await add(S)
    at = T0 + DAY
    second = await store.claim_next(at, at.date(), start + DAY, "a")
    assert second is not None and second.id == question  # after a suggestion: a question
    await store.release(second.id, "a")
    dated = await add(S, trigger=SuggestionTrigger.ON_DATE, not_before=at.date())
    third = await store.claim_next(at, at.date(), start + DAY, "a")
    assert third is not None and third.id == dated


# --- The answer -------------------------------------------------------------------


async def log_question(memory, question: str, answer: str | None, *, at=T0, cut: bool = False):
    """A first turn, the proactive turn that asks, and the answer 20 s later."""
    ids = {}
    ids["hi"] = await log(memory, UserMessage(session_id="s", turn_id="t0", ts=at, text="Hello."))
    await log(memory, AssistantMessage(session_id="s", turn_id="t0", ts=at, text="Hi!"))
    await log(memory, TurnEnded(session_id="s", turn_id="t0", ts=at, reason="completed"))
    await log(memory, TimerFired(session_id="s", turn_id="t1", ts=at, name="suggestion"))
    ids["asked"] = await log(
        memory, AssistantMessage(session_id="s", turn_id="t1", ts=at, text=question)
    )
    if cut:
        ids["cut"] = await log(
            memory, PlaybackInterrupted(session_id="s", turn_id="t1", ts=at, spoken_text="I")
        )
    reason = "interrupted" if cut else "completed"
    await log(memory, TurnEnded(session_id="s", turn_id="t1", ts=at, reason=reason))
    if answer is not None:
        a = at + timedelta(seconds=20)
        ids["answer"] = await log(
            memory, UserMessage(session_id="s", turn_id="t2", ts=a, text=answer)
        )
        await log(memory, AssistantMessage(session_id="s", turn_id="t2", ts=a, text="Noted."))
        await log(memory, TurnEnded(session_id="s", turn_id="t2", ts=a, reason="completed"))
    return ids


async def test_the_question_is_in_the_extraction_context_of_the_answer(
    graph, memory, clock
) -> None:
    await log_question(memory, "What does your sister Mira do?", "She's a vet.")
    llm = FakeLLM([extraction(), extraction()])
    clock.now = T0 + timedelta(minutes=10)
    await Extractor(graph, LLMGateway({"extraction": llm}), clock=clock).run(10)
    answering = next(c for c in llm.calls if "She's a vet." in c[-1].content)
    context = answering[-1].content.split("This turn:")[0]
    assert "Lucy: What does your sister Mira do?" in context


async def test_a_plain_yes_confirms_and_a_plain_no_closes_the_inference(tmp_path, clock) -> None:
    for answer, settled in (("Yes, that's right.", "confirmed"), ("No.", "closed")):
        db = tmp_path / f"{settled}.db"
        clock.now = T0
        async with (
            SQLiteGraphStore(db, HashingEmbedder(), clock=clock) as graph,
            SQLiteMemoryStore(db) as memory,
            SQLiteSuggestionStore(db, clock=clock) as store,
        ):
            sid = await guess(graph, "The user usually skips lunch on Fridays.")
            ids = await log_question(memory, "I have the impression... Is that right?", answer)
            await delivered(store, clock, sid, at=T0)
            run = await record_reactions(graph, store, now=T0 + timedelta(minutes=5))
            assert run.settled == [(sid, settled)]
            assert run.recorded[0].reaction is Reaction.ANSWERED
            old = await graph.get_statement(sid)
            assert old is not None and not old.is_current(T0 + DAY)
            clock.now = T0 + DAY
            if settled == "confirmed":
                (now,) = await graph.current_statements(USER_ENTITY_ID)
                assert now.origin is Origin.STATED and now.text == old.text
                assert now.sources == [ids["answer"]]
            else:
                assert await graph.current_statements(USER_ENTITY_ID) == []


async def test_not_now_to_an_inference_check_changes_nothing(graph, memory, store, clock) -> None:
    sid = await guess(graph, "The user usually skips lunch on Fridays.")
    await log_question(memory, "I have the impression... Is that right?", "not now")
    await delivered(store, clock, sid, at=T0)
    run = await record_reactions(graph, store, now=T0 + timedelta(minutes=5))
    assert run.recorded[0].reaction is Reaction.DECLINED and run.settled == []
    got = await graph.get_statement(sid)
    assert got is not None and got.is_current(T0 + DAY) and got.origin is Origin.INFERRED


def test_the_word_lists() -> None:
    assert plain_words("Okay, no thanks, Lucy!") == "no thanks"
    assert declined("No thanks.", S) and declined("not now", Q) and declined("Stop.", Q)
    assert declined("no", S) and not declined("no", Q)  # "no" answers a question
    assert not declined("No, but tell me about Mira.", S)
    assert plain_words("No, I stopped doing that.") in DENIES
    assert plain_words("Yes, that's right.") in AFFIRMS
    assert plain_words("Yes, but only in winter.") not in AFFIRMS


# --- Reactions ----------------------------------------------------------------------


async def react(graph, memory, store, clock, answer, *, cut=False, after=timedelta(minutes=5)):
    mira, link = await sister(graph)
    await log_question(memory, "Want me to look up train times?", answer, cut=cut)
    saved = await delivered(store, clock, link, kind=S, topic_id=mira, at=T0)
    run = await record_reactions(graph, store, now=T0 + after)
    return saved, run, mira


@pytest.mark.parametrize(
    ("answer", "cut", "expected"),
    [
        ("Yes please, for Friday.", False, Reaction.ANSWERED),
        ("No thanks.", False, Reaction.DECLINED),
        (None, False, Reaction.IGNORED),
        ("Yes please.", True, Reaction.INTERRUPTED),
    ],
)
async def test_each_reaction_is_recorded_once(
    graph, memory, store, clock, answer, cut, expected
) -> None:
    saved, run, mira = await react(graph, memory, store, clock, answer, cut=cut)
    assert [r.reaction for r in run.recorded] == [expected]
    observations = await graph.list_observations(types=[ObservationType.REACTION])
    assert len(observations) == 1
    assert observations[0].topic_id == mira and observations[0].turn_id == "t1"
    again = await record_reactions(graph, store, now=T0 + DAY)
    assert again.recorded == [] and again.waiting == 0
    assert len(await graph.list_observations(types=[ObservationType.REACTION])) == 1
    # Reactions never count towards a focus.
    assert counting_by_topic(observations, {}, T0 + DAY) == {}


async def test_an_answer_after_the_window_is_ignored_and_before_it_waits(
    graph, memory, store, clock
) -> None:
    _, run, _ = await react(graph, memory, store, clock, None, after=timedelta(minutes=1))
    assert run.recorded == [] and run.waiting == 1
    late = await log(
        memory,
        UserMessage(session_id="s", turn_id="t3", ts=T0 + timedelta(minutes=3), text="Sure."),
    )
    assert late
    run = await record_reactions(graph, store, now=T0 + timedelta(minutes=5))
    assert [r.reaction for r in run.recorded] == [Reaction.IGNORED]


# --- What reactions do ------------------------------------------------------------


def test_the_cool_off_doubles_after_misses_and_resets_after_an_answer() -> None:
    policy = FeedbackPolicy()
    rows = [row(1, S, T0, Reaction.IGNORED, topic=7)]
    assert topic_cooloff(rows, 7, policy) == timedelta(days=14)
    rows.append(row(2, Q, T0 + 20 * DAY, Reaction.DECLINED, topic=7))
    assert topic_cooloff(rows, 7, policy) == timedelta(days=28)
    rows += [row(3, S, T0 + 60 * DAY, Reaction.INTERRUPTED, topic=7)]
    rows += [row(4, S, T0 + 130 * DAY, Reaction.IGNORED, topic=7)]
    assert topic_cooloff(rows, 7, policy) == timedelta(days=56)  # the cap
    assert 7 in cooling_topics(rows, T0 + 185 * DAY, policy)
    assert 7 not in cooling_topics(rows, T0 + 187 * DAY, policy)
    rows.append(row(5, S, T0 + 200 * DAY, Reaction.ANSWERED, topic=7))
    assert topic_cooloff(rows, 7, policy) == timedelta(days=7)
    assert topic_cooloff(rows, 8, policy) == timedelta(days=7)  # another topic


async def test_a_doubled_cool_off_keeps_a_topic_out_of_the_candidates(graph, store, clock) -> None:
    from lucy.memory.suggesting import select_candidates

    kites = (await graph.create_entity("topic", "kite flying")).id
    sid = await say(graph, "The user is focused on kite flying.", kind=K.FOCUS, object_id=kites)
    await delivered(store, clock, sid, kind=S, topic_id=kites, at=T0, reaction=Reaction.IGNORED)
    assert await select_candidates(graph, store, T0 + 10 * DAY) == []
    assert len(await select_candidates(graph, store, T0 + 15 * DAY)) == 1


def test_three_misses_in_a_row_pause_a_kind_for_14_days() -> None:
    policy = FeedbackPolicy()
    rows = [
        row(1, S, T0, Reaction.IGNORED),
        row(2, Q, T0 + DAY, Reaction.ANSWERED),
        row(3, S, T0 + 2 * DAY, Reaction.DECLINED),
    ]
    assert paused_until(rows, S, T0 + 3 * DAY, policy) is None
    rows.append(row(4, S, T0 + 3 * DAY, Reaction.INTERRUPTED))
    assert paused_until(rows, S, T0 + 4 * DAY, policy) == T0 + 17 * DAY
    assert paused_until(rows, Q, T0 + 4 * DAY, policy) is None
    assert paused_until(rows, S, T0 + 17 * DAY, policy) is None  # over
    assert paused_until(rows, S, T0 + 4 * DAY, FeedbackPolicy(pause_after=0)) is None
    rows.append(row(5, S, T0 + 18 * DAY, Reaction.ANSWERED))
    assert paused_until(rows, S, T0 + 19 * DAY, policy) is None


async def test_a_paused_kind_is_not_claimed_and_a_rebuild_keeps_the_pause(
    graph, memory, store, clock
) -> None:
    from lucy.core.suggestions import SuggestionService

    sid = await say(graph, "The user is focused on pottery.", kind=K.FOCUS)
    for day in range(3):
        await delivered(
            store, clock, sid, kind=S, at=T0 + day * DAY, reaction=Reaction.IGNORED, turn=f"t{day}"
        )
    at = T0 + 3 * DAY
    rows = await store.list(statuses=[SuggestionStatus.DELIVERED])
    before = paused_kinds(rows, at, FeedbackPolicy())
    assert before == {S: T0 + 16 * DAY}
    await store.add(NewSuggestion(text="Want a class?", statement_ids=(sid,), expires_at=at + DAY))
    service = SuggestionService(store, memory, conversation_gap=timedelta(minutes=5), clock=clock)
    clock.now = at
    assert await store.claim_next(at, at.date(), at.replace(hour=0), "x", kinds=[Q]) is None
    await graph.reset_graph()
    rows = await store.list(statuses=[SuggestionStatus.DELIVERED])
    assert len(rows) == 3 and all(r.statement_ids == () and r.topic_id is None for r in rows)
    assert paused_kinds(rows, at, FeedbackPolicy()) == before
    assert await store.list(statuses=[SuggestionStatus.PENDING]) == []
    assert service.feedback.pause_after == 3
