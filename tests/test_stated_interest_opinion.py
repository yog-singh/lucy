"""Stated interests and opinions (ADR 0030 section 4): extraction writes them, a
later opinion replaces an earlier one by a code rule, and a stated interest
keeps the inferred one away."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from lucy.core.events import UserMessage
from lucy.core.gateway import LLMGateway
from lucy.core.types import LLMChunk
from lucy.memory.extraction import ExtractedStatement, Extractor, check_candidate
from lucy.memory.focus import sync_focus
from lucy.memory.graph_store import SQLiteGraphStore
from lucy.memory.models import (
    USER_ENTITY_ID,
    NewObservation,
    ObservationType,
    Origin,
    StatementKind,
)
from lucy.memory.policy import MemoryPolicy
from lucy.memory.reconcile import Outcome
from lucy.memory.sqlite_store import SQLiteMemoryStore
from tests.fakes import FakeLLM
from tests.graph_support import Clock, HashingEmbedder, log
from tests.memory_extraction_support import (
    TEST_POLICY_VALUES,
    cand,
    decision,
    extraction,
    turn,
)

POLICY = MemoryPolicy(**TEST_POLICY_VALUES)
DAY1 = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)
TODAY = date(2026, 11, 12)


@pytest.fixture
def clock() -> Clock:
    return Clock()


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


@pytest.fixture
def extractor(graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock) -> Extractor:
    return Extractor(graph, LLMGateway({"extraction": llm}), policy=POLICY, clock=clock)


def script(llm: FakeLLM, *responses: list[LLMChunk]) -> None:
    llm._responses.extend(list(r) for r in responses)


def interest(text: str, topic: str, **kw: object) -> dict[str, object]:
    return cand(text, predicate="is interested in", entity=(topic, "topic"), kind="interest", **kw)


def opinion(text: str, topic: str, **kw: object) -> dict[str, object]:
    return cand(text, predicate="thinks", entity=(topic, "topic"), kind="opinion", **kw)


# --- Candidates ------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["interest", "opinion"])
def test_the_new_kinds_are_accepted_with_an_object_entity(kind: str) -> None:
    ok = ExtractedStatement.model_validate(
        cand("The user likes kites", entity=("kites", "topic"), kind=kind)
    )
    assert check_candidate(ok, today=TODAY) is None
    bare = ExtractedStatement.model_validate(cand("The user likes kites", value="kites", kind=kind))
    assert check_candidate(bare, today=TODAY) == f"an {kind} needs its subject as an object entity"


async def test_a_stated_interest_and_opinion_are_stored_and_link_their_subjects(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, extractor: Extractor, llm: FakeLLM
) -> None:
    await turn(
        memory,
        "t1",
        "I've been into kite flying for years. I think the new pier is ugly.",
        ts=DAY1,
    )
    script(
        llm,
        extraction(
            interest("The user is interested in kite flying", "kite flying"),
            opinion("The user thinks the new pier is ugly", "new pier"),
        ),
    )
    report = await extractor.run(1)
    [tr] = report.turns
    assert [r.outcome for r in tr.results] == [Outcome.ADD, Outcome.ADD]
    # The interest or opinion is the new entity's link to the user.
    assert tr.unlinked == []
    stored = await graph.list_statements(kinds=[StatementKind.INTEREST, StatementKind.OPINION])
    assert {(s.kind, s.origin, s.subject_id) for s in stored} == {
        (StatementKind.INTEREST, Origin.STATED, USER_ENTITY_ID),
        (StatementKind.OPINION, Origin.STATED, USER_ENTITY_ID),
    }
    names = {e.id: e.name for e in await graph.get_entities([s.object_id for s in stored])}  # type: ignore[misc]
    assert sorted(names.values()) == ["kite flying", "new pier"]


async def test_an_interest_or_opinion_of_someone_else_is_dropped(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, extractor: Extractor, llm: FakeLLM
) -> None:
    await turn(memory, "t1", "My brother Tom thinks the new pier is ugly.", ts=DAY1)
    script(
        llm,
        extraction(
            opinion("Tom thinks the new pier is ugly", "new pier", subject=("Tom", "person")),
        ),
    )
    report = await extractor.run(1)
    [dropped] = report.turns[0].dropped
    assert dropped.reason == "an opinion is the user's own"
    assert await graph.list_statements() == []


async def test_a_question_is_not_stored_as_an_opinion(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, extractor: Extractor, llm: FakeLLM
) -> None:
    await turn(memory, "t1", "What do you think of the new pier?", ts=DAY1)
    script(llm, extraction(opinion("What does the user think of the new pier?", "new pier")))
    report = await extractor.run(1)
    assert report.turns[0].guarded == 1
    assert await graph.list_statements() == []


# --- A later opinion replaces the earlier one ------------------------------------


async def test_a_later_opinion_on_the_same_subject_supersedes_without_asking(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, extractor: Extractor, llm: FakeLLM
) -> None:
    await turn(memory, "t1", "I think the new pier is ugly.", ts=DAY1)
    await turn(
        memory,
        "t2",
        "I've come round on the new pier, it's growing on me.",
        ts=DAY1 + timedelta(days=3),
    )
    script(
        llm,
        extraction(opinion("The user thinks the new pier is ugly", "new pier")),
        # No reconcile decision is scripted: the code rule decides.
        extraction(opinion("The user has come to like the new pier", "new pier")),
    )
    report = await extractor.run(2)
    second = report.turns[1].results[0]
    assert second.outcome is Outcome.SUPERSEDE and not second.asked_model
    assert len(llm.calls) == 2
    first = await graph.get_statement(report.turns[0].results[0].statement.id)  # type: ignore[union-attr]
    assert first is not None and first.superseded_by == second.statement.id  # type: ignore[union-attr]
    assert first.invalid_at == DAY1 + timedelta(days=3)
    current = await graph.list_statements(kinds=[StatementKind.OPINION])
    assert [s.text for s in current] == ["The user has come to like the new pier"]


async def test_restating_the_same_opinion_reinforces_it(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, extractor: Extractor, llm: FakeLLM
) -> None:
    await turn(memory, "t1", "I think the new pier is ugly.", ts=DAY1)
    await turn(memory, "t2", "Like I said, the new pier is ugly.", ts=DAY1 + timedelta(days=1))
    script(
        llm,
        extraction(opinion("The user thinks the new pier is ugly", "new pier")),
        extraction(opinion("The user thinks the new pier is ugly", "new pier")),
    )
    report = await extractor.run(2)
    assert report.turns[1].results[0].outcome is Outcome.REINFORCE
    [only] = await graph.list_statements(kinds=[StatementKind.OPINION])
    assert only.evidence_count == 2


async def test_opinions_on_different_subjects_both_stay(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, extractor: Extractor, llm: FakeLLM
) -> None:
    await turn(memory, "t1", "I think the new pier is ugly.", ts=DAY1)
    await turn(memory, "t2", "Opera is overrated, if you ask me.", ts=DAY1 + timedelta(days=1))
    script(
        llm,
        extraction(opinion("The user thinks the new pier is ugly", "new pier")),
        extraction(opinion("The user thinks opera is overrated", "opera")),
        decision("add"),  # in case the similarity floor sends it to the model
    )
    await extractor.run(2)
    current = await graph.list_statements(kinds=[StatementKind.OPINION])
    assert len(current) == 2


# --- A stated interest keeps the inferred one away -------------------------------


async def test_a_stated_interest_from_extraction_blocks_the_inferred_interest(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, extractor: Extractor, llm: FakeLLM
) -> None:
    await turn(memory, "t0", "I follow kite flying closely.", ts=DAY1)
    script(llm, extraction(interest("The user follows kite flying", "kite flying")))
    report = await extractor.run(1)
    stated = report.turns[0].results[0].statement
    assert stated is not None and stated.object_id is not None
    topic = stated.object_id

    # Asked about it in three calendar weeks: enough for an inferred interest.
    days = [0, 0.01, 1, 7, 14]
    for i, day in enumerate(days):
        when = DAY1 + timedelta(days=day)
        episode = await log(memory, UserMessage(session_id="s", turn_id=f"q{i}", text="?", ts=when))
        start = DAY1 if day < 1 else when
        await graph.add_observations(
            [
                (
                    NewObservation(
                        type=ObservationType.ASKED_ABOUT,
                        topic_id=topic,
                        note="Asked about kite flying",
                        turn_id=f"q{i}",
                        observed_at=when,
                        conversation_start=start,
                    ),
                    [episode],
                )
            ]
        )
    result = await sync_focus(graph, now=DAY1 + timedelta(days=15))
    assert result.states[topic].interest is not None  # the rule would make one
    interests = await graph.list_statements(
        subject_id=USER_ENTITY_ID, kinds=[StatementKind.INTEREST], current_only=False
    )
    assert [(s.id, s.origin) for s in interests] == [(stated.id, Origin.STATED)]
