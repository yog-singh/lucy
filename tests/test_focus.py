"""Focus and interest (ADR 0030 section 4): the pure rule, and keeping the graph in step."""

from __future__ import annotations

import math
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from lucy.core.events import UserMessage
from lucy.memory.decay import decay_inferred
from lucy.memory.focus import (
    FOCUS_PREDICATE,
    INTEREST_PREDICATE,
    broader_topics,
    focus_confidence,
    infer,
    sync_focus,
)
from lucy.memory.graph_store import SQLiteGraphStore
from lucy.memory.models import (
    USER_ENTITY_ID,
    NewObservation,
    NewStatement,
    Observation,
    ObservationType,
    Origin,
    Statement,
    StatementKind,
)
from lucy.memory.policy import FocusPolicy
from lucy.memory.sqlite_store import SQLiteMemoryStore
from tests.graph_support import T0, Clock, HashingEmbedder, log

DAY = timedelta(days=1)
TOPIC = 10


def ob(
    i: int,
    day: float,
    *,
    conv: float | None = None,
    turn: str | None = None,
    type: ObservationType = ObservationType.ASKED_ABOUT,
    topic: int = TOPIC,
) -> Observation:
    """Observation `i` at `day` days after T0; its own turn, and its own
    conversation unless `conv` (the conversation's start day) is given."""
    at = T0 + timedelta(days=day)
    start = at if conv is None else T0 + timedelta(days=conv)
    return Observation(
        id=i,
        type=type,
        topic_id=topic,
        note="Asked about kites",
        turn_id=turn or f"t{i}",
        observed_at=at,
        conversation_start=start,
        recorded_at=at,
        sources=[i],
    )


def burst(first: int, day: float) -> list[Observation]:
    """Three turns in two conversations within a day, starting at `day`."""
    return [ob(first, day, conv=day), ob(first + 1, day + 0.01, conv=day), ob(first + 2, day + 1)]


def at(day: float) -> datetime:
    return T0 + timedelta(days=day)


# --- The rule ----------------------------------------------------------------------


def test_three_turns_in_one_conversation_is_not_a_focus():
    log_ = [ob(1, 0, conv=0), ob(2, 0.01, conv=0), ob(3, 0.02, conv=0)]
    assert infer(log_, {}, at(1))[TOPIC].periods == ()


def test_two_turns_in_two_conversations_is_not_a_focus():
    assert infer([ob(1, 0), ob(2, 1)], {}, at(2))[TOPIC].periods == ()


def test_three_turns_spread_over_three_weeks_is_not_a_focus():
    assert infer([ob(1, 0), ob(2, 8), ob(3, 16)], {}, at(17))[TOPIC].periods == ()


def test_becomes_a_focus_when_the_burst_completes():
    [period] = infer(burst(1, 0), {}, at(1.5))[TOPIC].periods
    assert period.start == at(1) and period.end is None
    assert period.last_observed == at(1)
    assert (len(period.observations), period.turns, period.conversations) == (3, 3, 2)


def test_continues_while_observations_keep_coming():
    log_ = [*burst(1, 0), ob(4, 10), ob(5, 20)]
    [period] = infer(log_, {}, at(25))[TOPIC].periods
    assert period.start == at(1) and period.end is None and period.last_observed == at(20)
    assert len(period.observations) == 5


def test_lapses_fourteen_days_after_the_last_observation():
    log_ = burst(1, 0)
    assert infer(log_, {}, at(14.9))[TOPIC].periods[0].end is None
    [period] = infer(log_, {}, at(15))[TOPIC].periods
    assert period.end == at(15)


def test_comes_back_as_a_new_period():
    log_ = [*burst(1, 0), ob(4, 5), *burst(10, 40)]
    first, second = infer(log_, {}, at(42))[TOPIC].periods
    assert (first.start, first.end) == (at(1), at(19))
    assert (second.start, second.end) == (at(41), None)
    assert [o.id for o in second.observations] == [10, 11, 12]


def test_confidence_halves_every_seven_days_from_the_last_observation():
    policy = FocusPolicy()
    assert focus_confidence(at(1), at(1), policy) == pytest.approx(0.9)
    assert focus_confidence(at(1), at(8), policy) == pytest.approx(0.45)
    [period] = infer(burst(1, 0), {}, at(4.5))[TOPIC].periods
    assert period.confidence(at(4.5), policy) == pytest.approx(0.9 * math.pow(0.5, 0.5))
    # A lapsed period keeps the value it had when it lapsed.
    [lapsed] = infer(burst(1, 0), {}, at(60))[TOPIC].periods
    assert lapsed.confidence(at(60), policy) == pytest.approx(0.225)


def test_requests_and_reactions_do_not_count():
    log_ = [
        ob(1, 0, conv=0, type=ObservationType.REQUEST),
        ob(2, 0.01, conv=0, type=ObservationType.REACTION),
        ob(3, 1, type=ObservationType.REQUEST),
    ]
    assert TOPIC not in infer(log_, {}, at(2))
    mixed = [ob(1, 0, conv=0), ob(2, 0.01, conv=0, type=ObservationType.MENTIONED), log_[2]]
    assert infer(mixed, {}, at(2))[TOPIC].periods == ()


def test_a_narrower_topic_counts_for_the_broader_one():
    log_ = [ob(1, 0, conv=0, topic=11), ob(2, 0.01, conv=0, topic=12), ob(3, 1, topic=11)]
    states = infer(log_, {11: {TOPIC}, 12: {TOPIC}}, at(2))
    assert len(states[TOPIC].periods) == 1
    assert states[11].periods == () and states[12].periods == ()


def test_links_with_a_cycle_are_followed_once():
    links = {11: {TOPIC}, TOPIC: {12}, 12: {11}}
    assert broader_topics(11, links) == [11, TOPIC, 12]
    states = infer(burst(1, 0), links, at(2))
    assert len(states[TOPIC].periods) == 1
    assert len(states[TOPIC].periods[0].observations) == 3  # each observation once
    assert len(states[11].periods) == 1 and len(states[12].periods) == 1


def test_becomes_an_interest_with_observations_in_three_calendar_weeks():
    # T0 is a Thursday: days 0-1, 7 and 14 fall in three ISO weeks.
    log_ = [*burst(1, 0), ob(4, 7)]
    assert infer(log_, {}, at(8))[TOPIC].interest is None
    log_.append(ob(5, 14))
    state = infer(log_, {}, at(15))[TOPIC]
    assert state.interest is not None
    assert (state.interest.start, state.interest.reason) == (at(14), "weeks")
    assert state.interest.weeks == 3 and state.interest.last_observed == at(14)
    # It outlasts the focus.
    later = infer(log_, {}, at(90))[TOPIC]
    assert later.current_focus is None and later.interest is not None


def test_becomes_an_interest_when_the_third_period_starts():
    policy = FocusPolicy(interest_weeks=10)
    log_ = [*burst(1, 0), *burst(10, 30)]
    assert infer(log_, {}, at(32), policy)[TOPIC].interest is None
    log_ += burst(20, 60)
    interest = infer(log_, {}, at(62), policy)[TOPIC].interest
    assert interest is not None and interest.reason == "periods"
    assert interest.start == at(61) and interest.periods == 3


def test_the_result_depends_only_on_the_log():
    log_ = [*burst(1, 0), ob(4, 7), ob(5, 14), *burst(10, 40)]
    assert infer(log_, {}, at(50)) == infer(list(reversed(log_)), {}, at(50))
    # Observations after `now` are not seen yet.
    assert infer(log_, {}, at(1.5)) == infer(burst(1, 0), {}, at(1.5))


# --- Keeping the graph in step ------------------------------------------------------


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
async def stores(
    tmp_path: Path, clock: Clock
) -> AsyncIterator[tuple[SQLiteGraphStore, SQLiteMemoryStore]]:
    path = tmp_path / "lucy.db"
    async with (
        SQLiteGraphStore(path, HashingEmbedder(), clock=clock) as graph,
        SQLiteMemoryStore(path) as memory,
    ):
        yield graph, memory


class Log:
    """Writes turns with one observation each into a real graph."""

    def __init__(self, graph: SQLiteGraphStore, memory: SQLiteMemoryStore) -> None:
        self.graph, self.memory = graph, memory
        self.turns = 0
        self.episodes: dict[str, int] = {}

    async def turn(
        self,
        day: float,
        topic: int,
        *,
        conv: float | None = None,
        type: ObservationType = ObservationType.ASKED_ABOUT,
    ) -> str:
        self.turns += 1
        turn = f"turn{self.turns}"
        when = at(day)
        event = UserMessage(session_id="s", turn_id=turn, text=f"question {self.turns}", ts=when)
        episode = await log(self.memory, event)
        self.episodes[turn] = episode
        start = when if conv is None else at(conv)
        await self.graph.add_observations(
            [
                (
                    NewObservation(
                        type=type,
                        topic_id=topic,
                        note="Asked about kites",
                        turn_id=turn,
                        observed_at=when,
                        conversation_start=start,
                    ),
                    [episode],
                )
            ]
        )
        return turn

    async def burst(self, day: float, topic: int) -> list[str]:
        return [
            await self.turn(day, topic, conv=day),
            await self.turn(day + 0.01, topic, conv=day),
            await self.turn(day + 1, topic),
        ]


async def derived(graph: SQLiteGraphStore, kind: StatementKind) -> list[Statement]:
    return [
        s
        for s in await graph.list_statements(
            subject_id=USER_ENTITY_ID, kinds=[kind], current_only=False
        )
        if s.origin is Origin.INFERRED
    ]


async def test_sync_creates_updates_closes_and_repeats_as_a_no_op(stores, clock: Clock):
    graph, memory = stores
    topic = (await graph.create_entity("topic", "Kite flying")).id
    book = Log(graph, memory)
    turns = await book.burst(0, topic)
    await graph.rename_entity(USER_ENTITY_ID, "Dana")

    result = await sync_focus(graph, now=at(2))
    [focus] = await derived(graph, StatementKind.FOCUS)
    assert result.created == [focus.id]
    assert focus.predicate == FOCUS_PREDICATE and focus.object_id == topic
    assert focus.text == "Dana has been asking about Kite flying lately"
    assert (focus.valid_from, focus.invalid_at, focus.last_observed_at) == (at(1), None, at(1))
    assert focus.confidence == pytest.approx(0.9 * math.pow(0.5, 1 / 7))
    assert focus.evidence_count == 3
    assert focus.sources == sorted(book.episodes[t] for t in turns)
    assert await derived(graph, StatementKind.INTEREST) == []

    # Repeating at the same time changes nothing.
    again = await sync_focus(graph, now=at(2))
    assert (again.created, again.updated, again.deleted) == ([], [], [])

    # A later observation updates the same statement.
    await book.turn(5, topic)
    result = await sync_focus(graph, now=at(5))
    [same] = await derived(graph, StatementKind.FOCUS)
    assert result.updated == [focus.id] and same.id == focus.id
    assert same.last_observed_at == at(5) and same.evidence_count == 4
    assert same.confidence == pytest.approx(0.9)

    # Fourteen days after the last observation it is closed, not deleted.
    result = await sync_focus(graph, now=at(30))
    [closed] = await derived(graph, StatementKind.FOCUS)
    assert closed.id == focus.id and closed.invalid_at == at(19)
    assert closed.confidence == pytest.approx(0.225)
    clock.now = at(30)
    assert await graph.list_statements(kinds=[StatementKind.FOCUS]) == []  # not current
    again = await sync_focus(graph, now=at(31))
    assert (again.created, again.updated, again.deleted) == ([], [], [])


async def test_sync_creates_an_interest_that_decays_like_other_inferences(stores):
    graph, memory = stores
    topic = (await graph.create_entity("topic", "Kite flying")).id
    book = Log(graph, memory)
    await book.burst(0, topic)
    await book.turn(7, topic)
    await book.turn(14, topic)

    await sync_focus(graph, now=at(15))
    [interest] = await derived(graph, StatementKind.INTEREST)
    assert interest.predicate == INTEREST_PREDICATE and interest.object_id == topic
    assert interest.text == "The user is interested in Kite flying"
    assert (interest.valid_from, interest.invalid_at) == (at(14), None)
    assert interest.confidence == pytest.approx(0.7) and interest.evidence_count == 5

    # Decay lowers it after 30 days' grace; the sync leaves the decayed value.
    await decay_inferred(graph, now=at(74))
    decayed = await graph.get_statement(interest.id)
    assert decayed is not None and decayed.confidence == pytest.approx(0.35)
    result = await sync_focus(graph, now=at(74))
    assert interest.id not in result.updated
    # A new observation moves it forward and resets its confidence.
    await book.turn(80, topic)
    await sync_focus(graph, now=at(80))
    moved = await graph.get_statement(interest.id)
    assert moved is not None and moved.last_observed_at == at(80)
    assert moved.confidence == pytest.approx(0.7) and moved.invalid_at is None


async def test_a_stated_interest_blocks_the_inferred_one(stores):
    graph, memory = stores
    topic = (await graph.create_entity("topic", "Kite flying")).id
    stated = await graph.add_statement(
        NewStatement(
            subject_id=USER_ENTITY_ID,
            predicate="interested_in",
            object_id=topic,
            text="The user follows kite flying",
            kind=StatementKind.INTEREST,
            origin=Origin.STATED,
            confidence=0.9,
            observed_at=at(0),
        )
    )
    book = Log(graph, memory)
    await book.burst(0, topic)
    await book.turn(7, topic)
    await book.turn(14, topic)

    await sync_focus(graph, now=at(15))
    assert await derived(graph, StatementKind.INTEREST) == []
    assert len(await derived(graph, StatementKind.FOCUS)) == 1  # a focus is still noted
    assert await graph.get_statement(stated.id) == stated


async def test_forgetting_the_turns_removes_the_focus(stores):
    graph, memory = stores
    topic = (await graph.create_entity("topic", "Kite flying")).id
    book = Log(graph, memory)
    turns = await book.burst(0, topic)
    await sync_focus(graph, now=at(2))
    [focus] = await derived(graph, StatementKind.FOCUS)
    # A fact learned in the first turn is forgotten, and with it that turn.
    fact = await graph.add_statement(
        NewStatement(
            subject_id=USER_ENTITY_ID,
            predicate="owns",
            text="The user owns a red kite",
            kind=StatementKind.FACT,
            origin=Origin.STATED,
            confidence=0.9,
        ),
        [book.episodes[turns[0]]],
    )
    await graph.forget_statements([fact.id])
    assert await graph.get_statement(focus.id) is not None  # other sources remain

    result = await sync_focus(graph, now=at(2))
    assert result.deleted == [focus.id]
    assert await derived(graph, StatementKind.FOCUS) == []


async def test_a_focus_on_a_topic_with_no_support_is_deleted_after_a_rebuild(stores):
    graph, memory = stores
    topic = (await graph.create_entity("topic", "Kite flying")).id
    book = Log(graph, memory)
    await book.burst(0, topic)
    await sync_focus(graph, now=at(2))
    # The same statements whatever the order: a narrower topic's link makes the
    # broader one a focus too, and removing the link takes it away again.
    broader = (await graph.create_entity("topic", "Outdoor hobbies")).id
    link = await graph.add_statement(
        NewStatement(
            subject_id=topic,
            predicate="part_of",
            object_id=broader,
            text="Kite flying is part of Outdoor hobbies",
            kind=StatementKind.FACT,
            origin=Origin.INFERRED,
            confidence=0.4,
            observed_at=at(0),
        )
    )
    await sync_focus(graph, now=at(2))
    assert {s.object_id for s in await derived(graph, StatementKind.FOCUS)} == {topic, broader}
    await graph.invalidate(link.id, at(1.5))
    result = await sync_focus(graph, now=at(2))
    assert len(result.deleted) == 1
    assert {s.object_id for s in await derived(graph, StatementKind.FOCUS)} == {topic}


async def test_decay_leaves_focus_and_part_of_links_alone(stores):
    graph, memory = stores
    topic = (await graph.create_entity("topic", "Kite flying")).id
    broader = (await graph.create_entity("topic", "Outdoor hobbies")).id
    link = await graph.add_statement(
        NewStatement(
            subject_id=topic,
            predicate="part_of",
            object_id=broader,
            text="Kite flying is part of Outdoor hobbies",
            kind=StatementKind.FACT,
            origin=Origin.INFERRED,
            confidence=0.4,
            observed_at=at(0),
        )
    )
    other = await graph.add_statement(
        NewStatement(
            subject_id=USER_ENTITY_ID,
            predicate="likes",
            text="The user likes windy days",
            kind=StatementKind.PREFERENCE,
            origin=Origin.INFERRED,
            confidence=0.4,
            observed_at=at(0),
        )
    )
    book = Log(graph, memory)
    await book.burst(0, topic)
    await sync_focus(graph, now=at(2))
    [focus] = [s for s in await derived(graph, StatementKind.FOCUS) if s.object_id == topic]

    result = await decay_inferred(graph, now=at(10))  # the focus is still current
    assert focus.id not in result.lowered_ids
    result = await decay_inferred(graph, now=at(120))
    assert result.lowered_ids == [other.id]
    kept = await graph.get_statement(link.id)
    assert kept is not None and kept.confidence == pytest.approx(0.4)


async def test_the_profile_takes_interests_but_never_a_focus(stores):
    from lucy.memory.profile import select_profile_input

    graph, memory = stores
    topic = (await graph.create_entity("topic", "Kite flying")).id
    book = Log(graph, memory)
    await book.burst(0, topic)
    await book.turn(7, topic)
    await book.turn(14, topic)
    await sync_focus(graph, now=at(15))
    chosen = await select_profile_input(graph, now=at(15))
    kinds = {s.kind for s in chosen.statements}
    assert StatementKind.INTEREST in kinds and StatementKind.FOCUS not in kinds
    assert "Interests and opinions" in chosen.text
