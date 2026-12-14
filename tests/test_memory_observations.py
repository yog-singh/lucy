"""Observations (ADR 0030): storage, topic entities, merge, forget, reset, and that
they never reach a chat prompt."""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from lucy.core.events import AssistantMessage, TurnEnded, UserMessage
from lucy.core.gateway import LLMGateway
from lucy.memory.graph_store import GraphNotFoundError, GraphStoreError, SQLiteGraphStore
from lucy.memory.models import NewObservation, ObservationCount, ObservationType
from lucy.memory.policy import MemoryPolicy
from lucy.memory.resolution import EntityResolver, MatchMethod
from lucy.memory.retrieval import Retriever
from lucy.memory.sqlite_store import SQLiteMemoryStore
from tests.fakes import FakeLLM
from tests.graph_support import HASHING_RETRIEVAL, T0, Clock, HashingEmbedder, log, new, query
from tests.memory_extraction_support import TEST_POLICY_VALUES

ASKED = ObservationType.ASKED_ABOUT


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "lucy.db"


@pytest.fixture
async def graph(
    path: Path, embedder: HashingEmbedder, clock: Clock, make_graph_store
) -> AsyncIterator[SQLiteGraphStore]:
    async with make_graph_store(path, embedder, clock=clock) as g:
        yield g


@pytest.fixture
async def memory(path: Path) -> AsyncIterator[SQLiteMemoryStore]:
    async with SQLiteMemoryStore(path) as m:
        yield m


async def turn(memory: SQLiteMemoryStore, turn_id: str, user: str, reply: str = "ok") -> list[int]:
    """Log one turn; returns the episode ids [user, assistant, turn_ended]."""
    return [
        await log(memory, UserMessage(session_id="s", turn_id=turn_id, text=user)),
        await log(memory, AssistantMessage(session_id="s", turn_id=turn_id, text=reply)),
        await log(memory, TurnEnded(session_id="s", turn_id=turn_id, reason="completed")),
    ]


def obs(
    note: str,
    turn_id: str,
    *,
    type: ObservationType = ASKED,
    topic_id: int | None = None,
    at: datetime = T0,
    start: datetime | None = None,
) -> NewObservation:
    return NewObservation(
        type=type,
        topic_id=topic_id,
        note=note,
        turn_id=turn_id,
        observed_at=at,
        conversation_start=start or at,
    )


# --- Schema and model ---------------------------------------------------------


def test_new_observation_validates() -> None:
    with pytest.raises(ValidationError):
        obs("  ", "t1")
    with pytest.raises(ValidationError):
        obs("Asked", "t1", at=T0, start=T0 + timedelta(minutes=1))
    with pytest.raises(ValidationError):
        NewObservation(type="belief", note="x", turn_id="t", observed_at=T0, conversation_start=T0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        obs("Asked", "t1", at=datetime(2026, 1, 1))  # naive
    assert obs(" Asked about tea ", "t1").note == "Asked about tea"


async def test_schema_constraints(graph: SQLiteGraphStore, path: Path) -> None:
    await graph.stats()  # migrated
    conn = sqlite3.connect(path)
    try:
        insert = (
            "INSERT INTO observations (type, topic_id, note, turn_id, observed_at,"
            " conversation_start, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?)"
        )
        t = T0.isoformat()
        for bad in [
            ("belief", None, "x", "t", t, t, t),
            ("request", None, "", "t", t, t, t),
            ("request", None, "x", "", t, t, t),
            ("request", None, "x", "t", t, (T0 + timedelta(1)).isoformat(), t),
        ]:
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(insert, bad)
    finally:
        conn.close()


# --- Add, list and count ------------------------------------------------------


async def test_add_list_and_count(graph: SQLiteGraphStore, memory: SQLiteMemoryStore) -> None:
    t1 = await turn(memory, "t1", "What's Nvidia's share price?")
    t2 = await turn(memory, "t2", "And Nvidia's market cap?")
    t3 = await turn(memory, "t3", "Shorter please")
    t4 = await turn(memory, "t4", "Nvidia earnings next week?")
    nvidia = await graph.create_entity("topic", "Nvidia")
    day2 = T0 + timedelta(days=1)
    added = await graph.add_observations(
        [
            (obs("Asked for Nvidia's share price", "t1", topic_id=nvidia.id), [t1[0], t1[0]]),
            (
                obs(
                    "Asked for Nvidia's market cap",
                    "t2",
                    topic_id=nvidia.id,
                    at=T0 + timedelta(minutes=2),
                    start=T0,
                ),
                [t2[0]],
            ),
            (
                obs(
                    "Asked for a shorter answer",
                    "t3",
                    type=ObservationType.REACTION,
                    at=T0 + timedelta(minutes=3),
                    start=T0,
                ),
                [t3[0], t3[1]],
            ),
            (obs("Asked about Nvidia's earnings", "t4", topic_id=nvidia.id, at=day2), [t4[0]]),
        ]
    )
    assert [o.turn_id for o in added] == ["t1", "t2", "t3", "t4"]
    assert added[0].sources == [t1[0]] and added[2].sources == [t3[0], t3[1]]
    assert added[0].recorded_at == T0 and added[2].topic_id is None
    assert added[1].conversation_start == T0

    assert await graph.list_observations() == added
    on_topic = await graph.list_observations(topic_id=nvidia.id)
    assert [o.id for o in on_topic] == [added[0].id, added[1].id, added[3].id]
    first_day = await graph.list_observations(start=T0, end=day2)
    assert [o.id for o in first_day] == [o.id for o in added[:3]]
    assert await graph.list_observations(types=[ObservationType.REACTION]) == [added[2]]
    assert await graph.list_observations(types=["asked_about"], limit=1) == [added[0]]
    assert await graph.list_observations(types=[]) == []

    assert await graph.count_observations(topic_id=nvidia.id) == ObservationCount(
        observations=3, turns=3, conversations=2
    )
    assert await graph.count_observations(types=["mentioned"]) == ObservationCount()
    assert (await graph.stats()).observations == 4
    with pytest.raises(GraphNotFoundError):
        await graph.list_observations(topic_id=4242)


async def test_add_is_all_or_nothing(graph: SQLiteGraphStore, memory: SQLiteMemoryStore) -> None:
    e = await turn(memory, "t1", "set a timer")
    good = (obs("Asked for a timer", "t1", type=ObservationType.REQUEST), [e[0]])
    with pytest.raises(ValueError, match="source"):
        await graph.add_observations([good, (obs("No source", "t1"), [])])
    with pytest.raises(GraphStoreError):
        await graph.add_observations([good, (obs("Bad episode", "t1"), [9999])])
    with pytest.raises(GraphNotFoundError):
        await graph.add_observations([good, (obs("Bad topic", "t1", topic_id=9999), [e[0]])])
    assert await graph.list_observations() == []
    assert await graph.add_observations([]) == []


# --- Topic entities -----------------------------------------------------------


async def test_topic_entities_are_stored_and_resolved(graph: SQLiteGraphStore) -> None:
    topic = await graph.create_entity("topic", "Stripe IPO", aliases=["the IPO"])
    assert [e.id for e in await graph.find_entities("the ipo")] == [topic.id]
    assert [e.id for e in await graph.list_entities(type="topic")] == [topic.id]
    resolver = EntityResolver(
        graph, LLMGateway({"extraction": FakeLLM([])}), policy=MemoryPolicy(**TEST_POLICY_VALUES)
    )
    found = await resolver.resolve("Stripe IPO", "topic")
    assert found.entity.id == topic.id and found.method is MatchMethod.EXACT
    created = await resolver.resolve("Rust lifetimes", "topic")
    assert created.method is MatchMethod.CREATED and created.entity.type == "topic"


async def test_merge_carries_observations_to_the_survivor(
    graph: SQLiteGraphStore, memory: SQLiteMemoryStore
) -> None:
    e = await turn(memory, "t1", "nvda price?")
    nvda = await graph.create_entity("topic", "NVDA")
    nvidia = await graph.create_entity("organisation", "Nvidia")
    [o] = await graph.add_observations(
        [(obs("Asked for NVDA's price", "t1", topic_id=nvda.id), [e[0]])]
    )
    await graph.merge_entities(nvda.id, nvidia.id)
    [moved] = await graph.list_observations(topic_id=nvidia.id)
    assert moved.id == o.id and moved.topic_id == nvidia.id
    assert await graph.list_observations(topic_id=nvda.id) == [moved]  # the loser resolves
    assert (await graph.count_observations(topic_id=nvda.id)).observations == 1
    # A new observation naming the merged id is stored under the survivor.
    [later] = await graph.add_observations([(obs("Again", "t1", topic_id=nvda.id), [e[0]])])
    assert later.topic_id == nvidia.id


# --- Forget and reset ---------------------------------------------------------


async def test_forget_deletes_observations_of_deleted_episodes(
    graph: SQLiteGraphStore, memory: SQLiteMemoryStore
) -> None:
    t1 = await turn(memory, "t1", "I own Nvidia shares; what's the price?")
    t2 = await turn(memory, "t2", "Tell me about Nvidia's earnings")
    t3 = await turn(memory, "t3", "What is Kubernetes?")
    nvidia = await graph.create_entity("organisation", "Nvidia", summary="a chip maker")
    k8s = await graph.create_entity("topic", "Kubernetes")
    owns = await graph.add_statement(new("User owns Nvidia shares", object_id=nvidia.id), [t1[0]])
    price, earnings, kube, reply = await graph.add_observations(
        [
            (obs("Asked for Nvidia's price", "t1", topic_id=nvidia.id), [t1[0]]),
            (obs("Asked about Nvidia's earnings", "t2", topic_id=nvidia.id), [t2[0]]),
            # Sourced in the forgotten turn by the assistant's reply only: still goes.
            (obs("Asked about Kubernetes", "t1", topic_id=k8s.id), [t1[1], t3[0]]),
            (obs("Interrupted", "t1", type=ObservationType.REACTION), [t1[1]]),
        ]
    )

    preview = await graph.forget_statements([owns.id], dry_run=True)
    assert preview.observation_ids == sorted([price.id, kube.id, reply.id])
    assert len(await graph.list_observations()) == 4

    result = await graph.forget_statements([owns.id])
    assert result == preview
    assert await graph.list_observations() == [earnings]
    # Nvidia lost its only statement but is still observed: kept, summary cleared.
    # Kubernetes lost its only observation and had no statement: deleted.
    assert result.entity_ids == [k8s.id]
    assert result.cleared_summary_entity_ids == [nvidia.id]
    kept = await graph.get_entity(nvidia.id)
    assert kept is not None and kept.summary is None
    assert await graph.get_entity(k8s.id) is None


async def test_forget_keeps_topic_still_observed_elsewhere(
    graph: SQLiteGraphStore, memory: SQLiteMemoryStore, path: Path
) -> None:
    t1 = await turn(memory, "t1", "I like Rust")
    t2 = await turn(memory, "t2", "Rust lifetimes question")
    rust = await graph.create_entity("topic", "Rust", summary="a language")
    likes = await graph.add_statement(new("User likes Rust", object_id=rust.id), [t1[0]])
    await graph.add_observations(
        [
            (
                obs("Mentioned Rust", "t1", type=ObservationType.MENTIONED, topic_id=rust.id),
                [t1[0]],
            ),
            (obs("Asked about Rust lifetimes", "t2", topic_id=rust.id), [t2[0]]),
        ]
    )
    result = await graph.forget_statements([likes.id])
    assert result.entity_ids == [] and len(result.observation_ids) == 1
    assert await graph.get_entity(rust.id) is not None
    assert query(path, "SELECT count(*) FROM observation_sources") == [(1,)]


async def test_reset_clears_observations(
    graph: SQLiteGraphStore, memory: SQLiteMemoryStore, path: Path
) -> None:
    e = await turn(memory, "t1", "nvidia price")
    topic = await graph.create_entity("topic", "Nvidia")
    await graph.add_observations(
        [
            (obs("Asked for Nvidia's price", "t1", topic_id=topic.id), [e[0]]),
            (obs("Interrupted", "t1", type=ObservationType.REACTION), [e[0]]),
        ]
    )
    result = await graph.reset_graph()
    assert result.observations_deleted == 2 and result.entities_deleted == 1
    assert await graph.list_observations() == []
    assert query(path, "SELECT count(*) FROM observation_sources") == [(0,)]
    assert (await graph.stats()).observations == 0


# --- Never in a chat prompt ---------------------------------------------------


async def test_observations_never_reach_retrieval(
    graph: SQLiteGraphStore, memory: SQLiteMemoryStore, embedder: HashingEmbedder, clock: Clock
) -> None:
    e = await turn(memory, "t1", "What's Nvidia's share price?")
    nvidia = await graph.create_entity("topic", "Nvidia")  # no statements
    notes = ["Asked for Nvidia's share price", "Asked about Nvidia's quarterly earnings"]
    await graph.add_observations([(obs(n, "t1", topic_id=nvidia.id), [e[0]]) for n in notes])
    await graph.add_statement(new("User drinks green tea"), [e[0]])
    retriever = Retriever(graph, embedder, clock=clock, **HASHING_RETRIEVAL)

    # The topic is found by name, but has nothing to expand to.
    assert [x.id for x in await graph.entities_mentioned_in("Nvidia share price")] == [nvidia.id]
    context = await retriever.retrieve("What is Nvidia's share price and earnings?", 10_000)
    rendered = "\n".join([context.profile, *context.instructions, *context.statements])
    assert context.statements == []
    for note in notes:
        assert note not in rendered
    assert "Nvidia" not in rendered
