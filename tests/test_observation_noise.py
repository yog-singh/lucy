"""Observation noise (ADR 0030 section 4, as built): everyday look-ups, the user
and Lucy are never topics; a null-like type is a "topic"; and a topic entity a
sync leaves unreferenced is deleted."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from lucy.core.events import UserMessage
from lucy.core.gateway import LLMGateway
from lucy.core.types import LLMChunk
from lucy.memory.extraction import Extractor
from lucy.memory.focus import sync_focus
from lucy.memory.graph_store import SQLiteGraphStore
from lucy.memory.models import USER_ENTITY_ID, NewObservation, ObservationType
from lucy.memory.observing import EVERYDAY_TOPICS, Observer, self_reference, topic_key
from lucy.memory.policy import MemoryPolicy
from lucy.memory.sqlite_store import SQLiteMemoryStore
from tests.fakes import FakeLLM
from tests.graph_support import Clock, HashingEmbedder, log
from tests.memory_extraction_support import TEST_POLICY_VALUES, extraction, reply, turn

T = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)


def at(minutes: float) -> datetime:
    return T + timedelta(minutes=minutes)


@pytest.fixture
def clock() -> Clock:
    return Clock(at(0))


@pytest.fixture
async def graph(tmp_path: Path, clock: Clock) -> AsyncIterator[SQLiteGraphStore]:
    async with SQLiteGraphStore(tmp_path / "lucy.db", HashingEmbedder(), clock=clock) as g:
        yield g


@pytest.fixture
async def memory(tmp_path: Path) -> AsyncIterator[SQLiteMemoryStore]:
    async with SQLiteMemoryStore(tmp_path / "lucy.db") as m:
        yield m


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM([])


def make_extractor(graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock, **kw: Any) -> Extractor:
    policy = MemoryPolicy(**(TEST_POLICY_VALUES | {"statement_similarity_floor": 0.9}))
    gateway = LLMGateway({"extraction": llm})
    observer = Observer(graph, gateway, policy=policy, clock=clock, **kw)
    return Extractor(
        graph,
        gateway,
        policy=policy,
        clock=clock,
        conversation_gap=timedelta(minutes=5),
        observer=observer,
    )


def script(llm: FakeLLM, *responses: list[LLMChunk]) -> None:
    llm._responses.extend(list(r) for r in responses)


def noticed(turn: int, note: str, topic: tuple[str, str] | None = None) -> dict[str, Any]:
    return {
        "turn": turn,
        "type": "asked_about",
        "topic": None if topic is None else {"name": topic[0], "type": topic[1]},
        "broader_topic": None,
        "note": note,
    }


def observations(*items: dict[str, Any]) -> list[LLMChunk]:
    turns: dict[int, list[dict[str, Any]]] = {}
    for item in items:
        turns.setdefault(item["turn"], []).append({k: v for k, v in item.items() if k != "turn"})
    return reply({"turns": [{"turn": t, "observations": o} for t, o in sorted(turns.items())]})


# --- The rules ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "time",
        "The time",
        "Today's date",
        "weather",
        "Weather forecast",
        "Calendar",
        "My email",
        "emails",
        "Reminders",
        "timer",
        "Alarm",
        "calendar events",
        "current time",
    ],
)
def test_everyday_look_ups_are_on_the_stop_list(name: str) -> None:
    keys = {topic_key(t) for t in EVERYDAY_TOPICS}
    assert topic_key(name) in keys or self_reference(name)


@pytest.mark.parametrize(
    "name", ["Nvidia", "Stripe IPO", "tennis", "Time Out magazine", "Weathering"]
)
def test_subjects_are_not_on_the_stop_list(name: str) -> None:
    assert topic_key(name) not in {topic_key(t) for t in EVERYDAY_TOPICS}
    assert not self_reference(name, ["Dana"])


@pytest.mark.parametrize(
    "name",
    [
        "user",
        "user location",
        "the user's name",
        "The User's hometown",
        "my schedule",
        "Dana",
        "dana",
        "Lucy",
        "Lucy's features",
        "myself",
    ],
)
def test_the_user_and_lucy_are_not_topics(name: str) -> None:
    assert self_reference(name, ["Dana"])


def test_the_users_name_alone_only(graph: SQLiteGraphStore) -> None:
    assert not self_reference("Dana Scully", ["Dana"])
    assert not self_reference("Dana's sister", ["Dana"])


# --- Through the observation pass -------------------------------------------------


async def test_noise_is_kept_as_observations_without_a_topic(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    await graph.rename_entity(USER_ENTITY_ID, "Dana")
    for i, text in enumerate(
        [
            "What time is it?",
            "What's on my calendar?",
            "Who am I?",
            "Where am I from?",
            "What can you do?",
            "How is the kite festival going?",
        ]
    ):
        await turn(memory, f"t{i}", text, ts=at(i))
    clock.now = at(30)
    extractor = make_extractor(graph, llm, clock)
    script(
        llm,
        observations(
            noticed(1, "Asked the time", topic=("time", "null")),
            noticed(2, "Asked what is on the calendar", topic=("Calendar", "None")),
            noticed(3, "Asked who they are", topic=("user identity", "topic")),
            noticed(4, "Asked where they are from", topic=("Dana", "person")),
            noticed(5, "Asked what Lucy can do", topic=("Lucy's capabilities", "topic")),
            noticed(6, "Asked about the kite festival", topic=("kite festival", "null")),
        ),
        *[extraction() for _ in range(6)],
    )
    report = await extractor.run(6)

    stored = await graph.list_observations()
    assert len(stored) == 6  # every observation is kept
    assert [o.topic_id is None for o in stored] == [True] * 5 + [False]
    festival = await graph.get_entity(stored[5].topic_id)  # type: ignore[arg-type]
    assert festival is not None and (festival.name, festival.type) == ("kite festival", "topic")
    assert [name for name, _ in report.observations[0].untopiced] == [
        "time",
        "Calendar",
        "user identity",
        "Dana",
        "Lucy's capabilities",
    ]
    names = {e.name for e in await graph.list_entities()}
    assert not names & {"time", "Calendar", "user identity", "Lucy's capabilities"}


async def test_the_stop_list_can_be_replaced(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    await turn(memory, "a", "What's the weather? Any news on kites?", ts=at(0))
    clock.now = at(30)
    extractor = make_extractor(graph, llm, clock, stop_topics=["kites"])
    script(
        llm,
        observations(
            noticed(1, "Asked about the weather", topic=("weather", "topic")),
            noticed(1, "Asked for kite news", topic=("kites", "topic")),
        ),
        extraction(),
    )
    await extractor.run(1)
    stored = await graph.list_observations()
    assert [o.topic_id is None for o in stored] == [False, True]


# --- A topic left behind ----------------------------------------------------------


async def test_a_topic_left_with_nothing_is_deleted_by_the_sync(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore
) -> None:
    topic = (await graph.create_entity("topic", "Kite flying")).id
    kept = (await graph.create_entity("topic", "Gliding")).id
    turns = []
    for i, minutes in enumerate([0, 1, 60 * 24]):
        when = at(minutes)
        turn_id = f"t{i}"
        episode = await log(memory, UserMessage(session_id="s", turn_id=turn_id, text="?", ts=when))
        turns.append(turn_id)
        await graph.add_observations(
            [
                (
                    NewObservation(
                        type=ObservationType.ASKED_ABOUT,
                        topic_id=topic,
                        note="Asked about kite flying",
                        turn_id=turn_id,
                        observed_at=when,
                        conversation_start=at(0) if minutes < 60 else when,
                    ),
                    [episode],
                )
            ]
        )
    now = at(60 * 24 + 5)
    created = await sync_focus(graph, now=now)
    assert len(created.created) == 1

    # The turns are observed again and no longer name the topic.
    await graph.replace_observations(turns, [])
    result = await sync_focus(graph, now=now)
    assert result.deleted == created.created
    assert await graph.get_entity(topic) is None
    assert await graph.get_entity(kept) is not None  # never referenced by a deleted statement
    assert (await graph.user_entity()).id == USER_ENTITY_ID
