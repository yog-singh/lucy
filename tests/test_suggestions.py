"""Suggestions (ADR 0030 section 6): the queue, choosing candidates in code, the
checks on the model's text, suppression, forgetting, the daily budget and delivery
as a proactive turn. All people, places and statements here are invented."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pytest

from lucy.core.events import (
    AssistantMessage,
    NotLearned,
    TextDelta,
    TimerFired,
    TurnEnded,
    TurnWith,
    UserMessage,
)
from lucy.core.gateway import LLMGateway
from lucy.core.reminders import REMINDER_TIMER, ReminderKind, ReminderService
from lucy.core.suggestions import (
    SUGGESTION_TIMER,
    NewSuggestion,
    ProactiveService,
    QuietHours,
    SuggestionService,
    SuggestionStatus,
    SuggestionTrigger,
    blocked_by_turn,
    conversation_start,
)
from lucy.memory.graph_store import SQLiteGraphStore
from lucy.memory.models import USER_ENTITY_ID, Sensitivity, StatementKind
from lucy.memory.sqlite_reminders import SQLiteReminderStore
from lucy.memory.sqlite_suggestions import SQLiteSuggestionStore
from lucy.memory.suggesting import (
    SuggestionPolicy,
    check_text,
    select_candidates,
    still_valid,
    stop_instructions,
    suppressed_topics,
    write_suggestions,
)
from tests.fakes import FakeLLM, InMemoryMemoryStore
from tests.graph_support import T0, Clock, HashingEmbedder, new
from tests.memory_extraction_support import reply
from tests.test_orchestrator import Harness
from tests.test_proactive import utc_announcement

N = Sensitivity.NONE
NO_QUIET = QuietHours(time(0), time(0))
GAP = timedelta(minutes=5)


@pytest.fixture
def clock() -> Clock:
    return Clock(T0)  # 2026-11-12 09:00 UTC, a Thursday


@pytest.fixture
async def graph(tmp_path: Path, clock: Clock) -> AsyncIterator[SQLiteGraphStore]:
    async with SQLiteGraphStore(tmp_path / "lucy.db", HashingEmbedder(), clock=clock) as g:
        yield g


@pytest.fixture
async def store(tmp_path: Path, clock: Clock) -> AsyncIterator[SQLiteSuggestionStore]:
    async with SQLiteSuggestionStore(tmp_path / "lucy.db", clock=clock) as s:
        yield s


async def topic(graph: SQLiteGraphStore, name: str, *aliases: str) -> int:
    entity = await graph.create_entity("topic", name, aliases=list(aliases))
    return entity.id


async def about(
    graph: SQLiteGraphStore,
    text: str,
    topic_id: int | None = None,
    *,
    kind: StatementKind = StatementKind.FOCUS,
    sensitivity: Sensitivity | None = N,
    **kwargs: Any,
) -> int:
    statement = await graph.add_statement(
        new(text, kind=kind, object_id=topic_id, sensitivity=sensitivity, **kwargs)
    )
    return statement.id


def suggestion(statement_id: int, topic_id: int | None = None, **kwargs: Any) -> NewSuggestion:
    kwargs.setdefault("text", "Want me to look into it?")
    kwargs.setdefault("expires_at", T0 + timedelta(days=3))
    return NewSuggestion(topic_id=topic_id, statement_ids=(statement_id,), **kwargs)


# --- The store ----------------------------------------------------------------------


async def test_the_store_keeps_a_suggestion_with_its_statements(graph, store) -> None:
    kite = await topic(graph, "kite festival")
    sid = await about(graph, "The user is focused on the kite festival.", kite)
    saved = await store.add(suggestion(sid, kite))
    assert saved.status is SuggestionStatus.PENDING and saved.statement_ids == (sid,)
    assert saved.trigger is SuggestionTrigger.CONVERSATION_START and saved.kind == "suggestion"
    assert (await store.counts())[SuggestionStatus.PENDING] == 1
    assert [s.id for s in await store.list(statuses=[SuggestionStatus.PENDING])] == [saved.id]


async def test_expired_suggestions_are_marked(graph, store, clock) -> None:
    sid = await about(graph, "The user is focused on pottery.")
    saved = await store.add(suggestion(sid, expires_at=T0 + timedelta(hours=1)))
    assert await store.expire(T0) == 0
    assert await store.has_ready(T0, T0.date())
    assert not await store.has_ready(T0 + timedelta(hours=1), T0.date())
    assert await store.expire(T0 + timedelta(hours=1)) == 1
    got = await store.get(saved.id)
    assert got is not None and got.status is SuggestionStatus.EXPIRED


async def test_a_dated_suggestion_waits_for_its_date(graph, store) -> None:
    sid = await about(graph, "The user has a piano exam.")
    await store.add(
        suggestion(sid, trigger=SuggestionTrigger.ON_DATE, not_before=date(2026, 11, 14))
    )
    assert not await store.has_ready(T0, date(2026, 11, 13))
    assert await store.has_ready(T0, date(2026, 11, 14))
    start = datetime(2026, 11, 12, tzinfo=UTC)
    assert await store.claim_next(T0, date(2026, 11, 13), start, "a") is None


async def test_forgetting_a_statement_deletes_its_suggestions(graph, store) -> None:
    kite = await topic(graph, "kite festival")
    sid = await about(graph, "The user is focused on the kite festival.", kite)
    other = await about(graph, "The user is focused on pottery.")
    gone = await store.add(suggestion(sid, kite))
    kept = await store.add(suggestion(other))
    await graph.forget_statements([sid])
    assert await store.get(gone.id) is None
    assert await store.get(kept.id) is not None
    await graph.reset_graph()
    assert await store.list() == []


# --- The daily budget ----------------------------------------------------------------


async def test_the_budget_holds_across_two_services_on_one_database(
    tmp_path, graph, store, clock
) -> None:
    a = await about(graph, "The user is focused on pottery.")
    b = await about(graph, "The user is focused on chess.")
    await store.add(suggestion(a))
    await store.add(suggestion(b))
    async with SQLiteSuggestionStore(tmp_path / "lucy.db", clock=clock) as other:
        start = datetime(2026, 11, 12, tzinfo=UTC)
        first = await store.claim_next(T0, T0.date(), start, "one")
        assert first is not None
        # A live claim counts: the other process gets nothing.
        assert await other.claim_next(T0, T0.date(), start, "two") is None
        await store.mark_delivered(first.id, "one", "s", "t1")
        assert await other.claim_next(T0 + timedelta(hours=1), T0.date(), start, "two") is None
        # The next local day there is room again.
        tomorrow = start + timedelta(days=1)
        later = T0 + timedelta(days=1)
        second = await other.claim_next(later, later.date(), tomorrow, "two")
        assert second is not None and second.id != first.id
        assert await store.delivered_since(start) == 1


async def test_a_lapsed_claim_no_longer_holds_the_slot(graph, store) -> None:
    a = await about(graph, "The user is focused on pottery.")
    await store.add(suggestion(a))
    start = datetime(2026, 11, 12, tzinfo=UTC)
    assert await store.claim_next(T0, T0.date(), start, "one") is not None
    later = T0 + timedelta(minutes=2)
    again = await store.claim_next(later, T0.date(), start, "two")
    assert again is not None and again.claimed_by == "two"


# --- When it may be said ---------------------------------------------------------------


def turn(text: str, at: datetime, turn_id: str, *, records: tuple[Any, ...] = ()) -> list[Any]:
    message = UserMessage(session_id="s", text=text, turn_id=turn_id, ts=at)
    extra = [r.model_copy(update={"message_id": message.id}) for r in records]
    return [
        *extra,
        message,
        AssistantMessage(session_id="s", text="Done.", turn_id=turn_id, ts=at),
        TurnEnded(
            session_id="s", turn_id=turn_id, reason="completed", ts=at + timedelta(seconds=2)
        ),
    ]


def test_conversation_start_is_right_after_the_first_turn_after_a_gap() -> None:
    first = turn("what's the time", T0, "t1")
    assert conversation_start(first, T0 + timedelta(seconds=5), GAP)
    assert not conversation_start(first, T0 + timedelta(minutes=5), GAP)  # too late
    assert not conversation_start([], T0, GAP)  # nothing said yet
    close = first + turn("and the weather", T0 + timedelta(minutes=1), "t2")
    assert not conversation_start(close, T0 + timedelta(minutes=1, seconds=5), GAP)
    apart = first + turn("hello again", T0 + timedelta(hours=1), "t3")
    assert conversation_start(apart, T0 + timedelta(hours=1, seconds=5), GAP)
    proactive = [*apart, TimerFired(session_id="s", name="reminder", turn_id="t4")]
    assert not conversation_start(proactive, T0 + timedelta(hours=1, seconds=5), GAP)


def test_a_guest_or_no_learn_turn_blocks() -> None:
    owner = TurnWith(session_id="s", turn_id="t1", role="owner", basis="typed", message_id="x")
    guest = owner.model_copy(update={"role": "guest", "basis": "voice", "turn_id": "t2"})
    no = NotLearned(session_id="s", turn_id="t3", message_id="x")
    assert blocked_by_turn(turn("hi", T0, "t1", records=(owner,))) is None
    assert blocked_by_turn(turn("hi", T0, "t2", records=(guest,))) == "guest"
    assert blocked_by_turn(turn("hi", T0, "t3", records=(no,))) == "no-learn"


def test_quiet_hours_wrap_midnight() -> None:
    quiet = QuietHours()
    assert time(23, 0) in quiet and time(7, 59) in quiet
    assert time(8, 0) not in quiet and time(21, 59) not in quiet
    assert time(3, 0) not in NO_QUIET


async def test_fire_respects_quiet_hours_and_the_conversation_start(graph, store, clock) -> None:
    sid = await about(graph, "The user is focused on pottery.")
    await store.add(suggestion(sid))
    memory = InMemoryMemoryStore()
    memory.episodes = turn("what's the time", T0 - timedelta(seconds=10), "t1")
    service = SuggestionService(
        store, memory, conversation_gap=GAP, clock=clock, zone=UTC, poll=0.01
    )
    clock.now = datetime(2026, 11, 12, 23, 0, tzinfo=UTC)
    memory.episodes = turn("what's the time", clock.now - timedelta(seconds=10), "t1")
    assert not await service.ready()
    assert await service.fire("s") is None  # quiet hours
    clock.now = T0
    memory.episodes = turn("what's the time", T0 - timedelta(minutes=10), "t1")
    assert await service.fire("s") is None  # not the start of a conversation any more
    memory.episodes = turn("what's the time", T0 - timedelta(seconds=10), "t1")
    assert await service.ready()
    event = await service.fire("s")
    assert event is not None and event.name == SUGGESTION_TIMER


async def test_fire_is_blocked_for_a_guest(graph, store, clock) -> None:
    sid = await about(graph, "The user is focused on pottery.")
    await store.add(suggestion(sid))
    memory = InMemoryMemoryStore()
    guest = TurnWith(session_id="s", turn_id="t1", role="guest", basis="voice", message_id="x")
    memory.episodes = turn("hi", T0 - timedelta(seconds=10), "t1", records=(guest,))
    service = SuggestionService(store, memory, conversation_gap=GAP, clock=clock, zone=UTC)
    assert await service.fire("s") is None
    assert (await store.list())[0].claimed_by is None


# --- Delivery as a proactive turn ------------------------------------------------------


def real_now() -> datetime:
    return datetime.now(UTC)


async def test_the_proactive_turn_says_it_and_marks_it_delivered(graph, store) -> None:
    sid = await about(graph, "The user is focused on pottery.")
    saved = await store.add(
        suggestion(
            sid,
            text="You've been into pottery lately. Want me to find a class?",
            expires_at=real_now() + timedelta(days=1),
        )
    )
    memory = InMemoryMemoryStore()
    service = SuggestionService(
        store, memory, conversation_gap=GAP, clock=real_now, quiet=NO_QUIET, poll=0.01
    )
    h = Harness([[]], memory=memory, timer_handlers={SUGGESTION_TIMER: service.handle})
    async with h:
        memory.episodes = turn("hi", real_now() - timedelta(seconds=3), "t0")
        event = await service.fire("s")
        assert event is not None
        await h.bus.publish(event)
        events = await h.until_turns_end()
    assert h.llm.calls == []
    words = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert words == "You've been into pottery lately. Want me to find a class?"
    fired = next(e for e in memory.episodes if isinstance(e, TimerFired))
    done = await store.get(saved.id)
    assert done is not None and done.status is SuggestionStatus.DELIVERED
    assert done.delivered_turn == fired.turn_id and done.delivered_session == "s"
    # It is an ordinary assistant message in the log.
    assert any(isinstance(e, AssistantMessage) and "pottery" in e.text for e in memory.episodes)


async def test_a_due_reminder_goes_first_and_alone(tmp_path, graph, store) -> None:
    sid = await about(graph, "The user is focused on pottery.")
    await store.add(suggestion(sid, expires_at=real_now() + timedelta(days=1)))
    memory = InMemoryMemoryStore()
    memory.episodes = turn("hi", real_now() - timedelta(seconds=3), "t0")
    async with SQLiteReminderStore(tmp_path / "lucy.db") as reminders_store:
        await reminders_store.add(ReminderKind.REMINDER, "water the plants", real_now())
        reminders = ReminderService(reminders_store, memory, utc_announcement, poll=0.01)
        suggestions = SuggestionService(
            store, memory, conversation_gap=GAP, clock=real_now, quiet=NO_QUIET, poll=0.01
        )
        both = ProactiveService(reminders, suggestions)
        await both.wait_due()
        first = await both.fire("s")
        assert first is not None and first.name == REMINDER_TIMER
        # The reminder's turn is in the conversation now: no suggestion after it.
        memory.episodes.append(first.model_copy(update={"turn_id": "t1"}))
        assert await both.fire("s") is None
    assert (await store.list())[0].status is SuggestionStatus.PENDING


async def test_a_stale_or_suppressed_suggestion_is_not_said(graph, store, clock) -> None:
    sid = await about(graph, "The user is focused on pottery.")
    saved = await store.add(suggestion(sid))
    assert await still_valid(graph, saved, T0) is None
    await graph.invalidate(sid, T0)
    assert await still_valid(graph, saved, T0 + timedelta(seconds=1)) == "stale"


# --- Choosing candidates -----------------------------------------------------------------


async def test_candidates_leave_out_sensitive_and_unclassified_statements(graph, store) -> None:
    a = await topic(graph, "pottery")
    b = await topic(graph, "therapy")
    c = await topic(graph, "chess")
    await about(graph, "The user is focused on pottery.", a)
    await about(graph, "The user is focused on therapy.", b, sensitivity=Sensitivity.HEALTH)
    await about(graph, "The user is focused on chess.", c, sensitivity=None)
    chosen = await select_candidates(graph, store, T0, zone=UTC)
    assert [x.topic.name for x in chosen if x.topic] == ["pottery"]


async def test_candidates_are_capped_one_per_topic_and_cool_off(graph, store, clock) -> None:
    ids = [await topic(graph, f"topic {n}") for n in "abcdef"]
    for tid in ids:
        await about(graph, f"The user is focused on topic {tid}.", tid)
    await about(graph, "The user wants to win at topic a.", ids[0], kind=StatementKind.GOAL)
    chosen = await select_candidates(graph, store, T0, zone=UTC)
    assert len(chosen) == 3  # max_pending (3) with nothing pending
    assert len({x.topic.id for x in chosen if x.topic}) == 3
    policy = SuggestionPolicy(max_candidates=10, max_pending=10)
    every = await select_candidates(graph, store, T0, policy=policy, zone=UTC)
    assert len(every) == 6  # the goal on topic a is not a second candidate for it
    # A topic delivered within the cool-off, or pending, is left out.
    first = every[0]
    saved = await store.add(suggestion(first.statement.id, first.topic.id if first.topic else None))
    start = datetime(2026, 11, 12, tzinfo=UTC)
    await store.claim_next(T0, T0.date(), start, "o")
    await store.mark_delivered(saved.id, "o", "s", "t")
    clock.now = T0 + timedelta(days=6)
    left = await select_candidates(graph, store, clock.now, policy=policy, zone=UTC)
    assert first.topic is not None and first.topic.id not in {x.topic.id for x in left if x.topic}
    clock.now = T0 + timedelta(days=8)
    later = await select_candidates(graph, store, clock.now, policy=policy, zone=UTC)
    assert first.topic.id in {x.topic.id for x in later if x.topic}


async def test_no_candidates_while_enough_are_pending(graph, store) -> None:
    for n in range(3):
        sid = await about(graph, f"The user is focused on thing {n}.")
        await store.add(suggestion(sid))
    await about(graph, "The user is focused on chess.")
    assert await select_candidates(graph, store, T0, zone=UTC) == []


async def test_a_dated_fact_coming_up_is_an_on_date_candidate(graph, store) -> None:
    exam = await topic(graph, "piano exam")
    await about(
        graph,
        "The user has a piano exam.",
        exam,
        kind=StatementKind.FACT,
        valid_from=T0 + timedelta(days=2),
    )
    await about(graph, "The user has a cat.", kind=StatementKind.FACT)
    (chosen,) = await select_candidates(graph, store, T0, zone=UTC)
    assert chosen.trigger is SuggestionTrigger.ON_DATE and chosen.on == date(2026, 11, 14)


# --- Suppression -------------------------------------------------------------------------


async def test_a_stop_instruction_suppresses_a_topic_and_its_part_of_children(graph, store) -> None:
    football = await topic(graph, "football")
    league = await topic(graph, "the Riverside league")
    chess = await topic(graph, "chess")
    await graph.add_statement(
        new(
            "part of",
            subject_id=league,
            object_id=football,
            predicate="part_of",
            kind=StatementKind.FACT,
        )
    )
    for tid, name in ((football, "football"), (league, "the Riverside league"), (chess, "chess")):
        await about(graph, f"The user is focused on {name}.", tid)
    pending = await store.add(
        suggestion((await graph.current_statements(USER_ENTITY_ID))[1].id, league)
    )
    await about(graph, "Stop talking about football with the user.", kind=StatementKind.INSTRUCTION)
    assert await suppressed_topics(graph, [football, league, chess], T0) == {football, league}
    run = await write_suggestions(
        LLMGateway({"summary": FakeLLM([reply({"suggestions": []})])}),
        graph,
        store,
        now=T0,
        zone=UTC,
    )
    assert run.suppressed == 1
    assert (await store.get(pending.id)).status is SuggestionStatus.SUPPRESSED  # type: ignore[union-attr]
    assert [c.topic.name for c in run.candidates if c.topic] == ["chess"]


def test_only_stop_wording_makes_a_stop_instruction() -> None:
    from lucy.memory.models import Origin, Statement

    def instruction(text: str) -> Statement:
        return Statement(
            id=1,
            subject_id=1,
            predicate="p",
            text=text,
            kind=StatementKind.INSTRUCTION,
            origin=Origin.STATED,
            confidence=1.0,
            evidence_count=1,
            recorded_at=T0,
            last_observed_at=T0,
        )

    assert stop_instructions([instruction("Don’t mention the election.")])
    assert stop_instructions([instruction("Never bring up work on weekends.")])
    assert not stop_instructions([instruction("Talk about football in English.")])


# --- The model's text ----------------------------------------------------------------------


def test_check_text_rejects_empty_long_and_invented() -> None:
    policy = SuggestionPolicy()
    sources = ["The user is focused on the Leeds marathon."]
    assert check_text("", sources, policy) == "empty"
    assert check_text("Go. " * 3, sources, policy) == "too long"
    assert check_text("x" * 201, sources, policy) == "too long"
    assert "York" in (check_text("Want to run the York marathon too?", sources, policy) or "")
    assert "12" in (check_text("Registration closes on the 12th.", sources, policy) or "")
    ok = "You've been following the Leeds marathon. Want me to check when registration closes?"
    assert check_text(ok, sources, policy) is None


async def test_write_suggestions_stores_good_ones_and_rejects_invented(graph, store) -> None:
    leeds = await topic(graph, "Leeds marathon")
    pots = await topic(graph, "pottery")
    await about(graph, "The user is focused on the Leeds marathon.", leeds, confidence=0.95)
    await about(graph, "The user is focused on pottery.", pots)
    llm = FakeLLM(
        [
            reply(
                {
                    "suggestions": [
                        {
                            "number": 1,
                            "text": "Want me to check when the Leeds marathon registration closes?",
                        },
                        {
                            "number": 2,
                            "text": "The Camden pottery fair opens on 3 May. Shall I book?",
                        },
                    ]
                }
            )
        ]
    )
    run = await write_suggestions(LLMGateway({"summary": llm}), graph, store, now=T0, zone=UTC)
    assert [t for _, t in run.written] == [
        "Want me to check when the Leeds marathon registration closes?"
    ]
    assert len(run.rejected) == 1 and "Camden" in run.rejected[0][2]
    (saved,) = await store.list()
    assert saved.topic_id in (leeds, pots) and saved.expires_at == T0 + timedelta(days=3)
    assert "Leeds marathon" in llm.calls[0][-1].content


async def test_dry_run_stores_nothing(graph, store) -> None:
    await about(graph, "The user is focused on pottery.", await topic(graph, "pottery"))
    llm = FakeLLM([reply({"suggestions": [{"number": 1, "text": "Want a pottery class?"}]})])
    run = await write_suggestions(
        LLMGateway({"summary": llm}), graph, store, now=T0, zone=UTC, dry_run=True
    )
    assert len(run.written) == 1 and await store.list() == []


async def test_no_candidates_means_no_model_call(graph, store) -> None:
    llm = FakeLLM([])
    run = await write_suggestions(LLMGateway({"summary": llm}), graph, store, now=T0, zone=UTC)
    assert run.calls == 0 and llm.calls == []
