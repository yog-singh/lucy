"""Conversations and the observation pass (ADR 0030 sections 2-3): readiness after the
gap, the delayed job request, observations written before statement extraction."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from lucy.core.config import LearningSettings
from lucy.core.events import NotLearned, PlaybackInterrupted
from lucy.core.gateway import LLMGateway
from lucy.core.jobs import Job, JobStatus
from lucy.core.types import LLMChunk
from lucy.memory.conversations import conversation_of
from lucy.memory.extraction import (
    EXTRACT_JOB_KIND,
    Extractor,
    extraction_handler,
    request_extraction,
)
from lucy.memory.graph_store import SQLiteGraphStore
from lucy.memory.models import ObservationType
from lucy.memory.observing import INTERRUPTED_NOTE, PART_OF, Observer
from lucy.memory.policy import MemoryPolicy
from lucy.memory.sqlite_jobs import SQLiteJobStore
from lucy.memory.sqlite_store import SQLiteMemoryStore
from tests.fakes import FakeLLM
from tests.graph_support import Clock, HashingEmbedder, log
from tests.learning_support import Models, eventually, make_app, run_turn
from tests.learning_support import reply as reply_text
from tests.memory_extraction_support import (
    TEST_POLICY_VALUES,
    cand,
    extraction,
    reply,
    same,
    turn,
)

T = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)
GAP = timedelta(minutes=5)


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
async def jobs(tmp_path: Path, clock: Clock) -> AsyncIterator[SQLiteJobStore]:
    async with SQLiteJobStore(tmp_path / "lucy.db", clock=clock) as store:
        yield store


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM([])


def make_extractor(
    graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock, gap: timedelta = GAP, chunk: int = 10
) -> Extractor:
    policy = MemoryPolicy(**(TEST_POLICY_VALUES | {"statement_similarity_floor": 0.9}))
    gateway = LLMGateway({"extraction": llm})
    observer = Observer(graph, gateway, policy=policy, clock=clock, chunk_turns=chunk)
    return Extractor(
        graph, gateway, policy=policy, clock=clock, conversation_gap=gap, observer=observer
    )


def script(llm: FakeLLM, *responses: list[LLMChunk]) -> None:
    llm._responses.extend(list(r) for r in responses)


def noticed(
    turn: int,
    note: str,
    type: str = "asked_about",
    topic: tuple[str, str] | None = None,
    broader: tuple[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "turn": turn,
        "type": type,
        "topic": None if topic is None else {"name": topic[0], "type": topic[1]},
        "broader_topic": None if broader is None else {"name": broader[0], "type": broader[1]},
        "note": note,
    }


def observations(*items: dict[str, Any]) -> list[LLMChunk]:
    """A scripted pass answer: the items grouped per turn, as the model writes them."""
    turns: dict[int, list[dict[str, Any]]] = {}
    for item in items:
        turns.setdefault(item["turn"], []).append({k: v for k, v in item.items() if k != "turn"})
    return reply({"turns": [{"turn": t, "observations": o} for t, o in sorted(turns.items())]})


def turn_ids(turns: list[list[Any]]) -> list[str]:
    return [t[0].event.turn_id for t in turns]


# --- Conversations and readiness -----------------------------------------------------


async def test_turns_wait_until_their_conversation_has_gone_quiet(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    await turn(memory, "a", "hi", ts=at(0))
    await turn(memory, "b", "and then", ts=at(2))
    extractor = make_extractor(graph, llm, clock)

    clock.now = at(3)
    assert await extractor.ready_turns(5) == []
    assert await extractor.waiting_until() == at(7)
    await turn(memory, "c", "later", ts=at(10))  # 8 minutes after b ended: a new conversation
    clock.now = at(12)
    assert turn_ids(await extractor.ready_turns(5)) == ["a", "b"]
    assert await extractor.waiting_until() == at(15)  # c's conversation is open
    clock.now = at(15)
    assert turn_ids(await extractor.ready_turns(5)) == ["a", "b", "c"]

    first = await graph.turn_episodes("a", types=None)
    conversation = await conversation_of(graph, first[0], GAP, clock())
    assert [t.turn_id for t in conversation.turns] == ["a", "b"]
    assert conversation.start == at(0) and conversation.end == at(2) and conversation.closed


async def test_other_sessions_do_not_join_a_conversation(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    await turn(memory, "a", "hi", ts=at(0), session="s1")
    await turn(memory, "x", "elsewhere", ts=at(1), session="s2")
    clock.now = at(5.5)
    extractor = make_extractor(graph, llm, clock)
    assert turn_ids(await extractor.ready_turns(5)) == ["a"]  # s2's turn ended at 1


async def test_gap_zero_is_one_turn_at_a_time(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    await turn(memory, "a", "hi", ts=at(0))
    await turn(memory, "b", "and then", ts=at(1))
    await turn(memory, "c", "running", ts=at(1.5), ended=False)
    extractor = make_extractor(graph, llm, clock, gap=timedelta(0))
    assert extractor.observer is None
    assert turn_ids(await extractor.ready_turns(5)) == ["a", "b"]  # the newest still runs
    script(llm, extraction(), extraction())
    report = await extractor.run(2)
    assert [t.key for t in report.turns] == ["turn:a", "turn:b"]
    assert report.observations == [] and len(llm.calls) == 2


# --- The job request -------------------------------------------------------------------


async def test_delayed_request_is_pushed_back_and_brought_forward(
    jobs: SQLiteJobStore,
) -> None:
    first = await request_extraction(jobs, delay=300)
    due = (await jobs.get(first.id)).run_after  # type: ignore[union-attr]
    second = await request_extraction(jobs, delay=600)
    assert second.id == first.id
    later = (await jobs.get(first.id)).run_after  # type: ignore[union-attr]
    assert later - due >= timedelta(seconds=290)
    await request_extraction(jobs, delay=300)  # never brought forward by a delay
    assert (await jobs.get(first.id)).run_after == later  # type: ignore[union-attr]
    now = await request_extraction(jobs)  # at once (startup)
    assert now.id == first.id
    assert (await jobs.get(first.id)).run_after < due  # type: ignore[union-attr]


async def test_job_on_an_open_conversation_comes_back_when_it_closes(
    memory: SQLiteMemoryStore,
    graph: SQLiteGraphStore,
    llm: FakeLLM,
    clock: Clock,
    jobs: SQLiteJobStore,
) -> None:
    await turn(memory, "a", "hi", ts=at(0))
    clock.now = at(1)
    extractor = make_extractor(graph, llm, clock)
    handler = extraction_handler(extractor, jobs)
    job = await request_extraction(jobs)
    claimed = await jobs.claim(clock())
    assert claimed is not None and claimed.id == job.id
    await handler(claimed)
    await jobs.complete(claimed.id)
    waiting = await jobs.list_jobs(statuses=[JobStatus.PENDING])
    assert [j.kind for j in waiting] == [EXTRACT_JOB_KIND]
    assert waiting[0].run_after >= at(5)
    assert llm.calls == []


# --- The observation pass --------------------------------------------------------------


async def test_pass_writes_observations_then_statements_are_extracted(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    a = await turn(memory, "a", "Good morning", ts=at(0))
    b = await turn(memory, "b", "How is Nvidia doing? I live in Pune.", ts=at(1))
    clock.now = at(30)
    extractor = make_extractor(graph, llm, clock)
    script(
        llm,
        observations(
            noticed(2, "Asked how Nvidia is doing", topic=("Nvidia", "organisation")),
            noticed(2, "Asked Lucy to check email", type="request"),
        ),
        extraction(),
        extraction(cand("The user lives in Pune", entity=("Pune", "place"), predicate="lives in")),
    )
    report = await extractor.run(5)

    assert len(report.observations) == 1 and report.observations[0].turns == 2
    prompt = llm.calls[0][1].content
    assert "Turn 1:\nUser: Good morning" in prompt and "Turn 2:\nUser: How is Nvidia" in prompt
    stored = await graph.list_observations()
    assert [(o.type, o.note) for o in stored] == [
        (ObservationType.ASKED_ABOUT, "Asked how Nvidia is doing"),
        (ObservationType.REQUEST, "Asked Lucy to check email"),
    ]
    for o in stored:
        assert o.turn_id == "b" and o.sources == [b[0]]
        assert o.observed_at == at(1) and o.conversation_start == at(0)
    nvidia = await graph.get_entity(stored[0].topic_id)  # type: ignore[arg-type]
    assert nvidia is not None and (nvidia.name, nvidia.type) == ("Nvidia", "organisation")
    assert stored[1].topic_id is None
    # Statement extraction ran afterwards, one call per turn, as before.
    assert [t.key for t in report.turns] == ["turn:a", "turn:b"]
    assert [s.text for s in await graph.list_statements()] == ["The user lives in Pune"]
    assert len(llm.calls) == 3
    assert a[0] not in {e for o in stored for e in o.sources}


async def test_long_conversation_is_observed_in_chunks(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    ids = [await turn(memory, f"t{i}", f"question {i}", ts=at(i)) for i in range(3)]
    clock.now = at(30)
    extractor = make_extractor(graph, llm, clock, chunk=2)
    script(
        llm,
        observations(noticed(2, "Asked question one")),
        observations(noticed(1, "Asked question two"), noticed(2, "No such turn")),
        extraction(),
        extraction(),
        extraction(),
    )
    report = await extractor.run(3)
    stored = await graph.list_observations()
    assert [(o.turn_id, o.sources) for o in stored] == [("t1", [ids[1][0]]), ("t2", [ids[2][0]])]
    assert {o.conversation_start for o in stored} == {at(0)}
    assert report.observations[0].calls == 2
    assert [reason for _, reason in report.observations[0].dropped] == ["no turn 2 in this chunk"]
    second = llm.calls[1][1].content
    assert "Turn 1:\nUser: question 2" in second
    assert "Earlier in this conversation (context only):" in second


async def test_interruption_and_excluded_turns(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    a = await turn(memory, "a", "Tell me a long story", ts=at(0))
    cut = await log(
        memory, PlaybackInterrupted(session_id="s1", turn_id="a", ts=at(0), spoken_text="Once")
    )
    await log(memory, NotLearned(session_id="s1", turn_id="b", ts=at(1), message_id="m"))
    await turn(memory, "b", "A test, ignore this", ts=at(1))
    await turn(memory, "c", None, "Your timer is done.", ts=at(2))  # no user message
    clock.now = at(30)
    extractor = make_extractor(graph, llm, clock)
    script(llm, observations(), extraction())
    report = await extractor.run(5)

    assert report.observations[0].turns == 1
    prompt = llm.calls[0][1].content
    assert "A test, ignore this" not in prompt and "Turn 2:" not in prompt
    stored = await graph.list_observations()
    assert [(o.type, o.note, o.turn_id) for o in stored] == [
        (ObservationType.REACTION, INTERRUPTED_NOTE, "a")
    ]
    assert stored[0].sources == [a[0], cut]
    assert len(llm.calls) == 2  # one pass, one extraction (b and c are skipped)


async def test_topic_lands_on_an_existing_organisation_and_links_once(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    nvidia = await graph.create_entity("organisation", "Nvidia")
    await turn(memory, "a", "How is Nvidia doing?", ts=at(0))
    await turn(memory, "b", "Any news on the Stripe IPO?", ts=at(1))
    await turn(memory, "c", "And the Stripe IPO date?", ts=at(2))
    clock.now = at(30)
    extractor = make_extractor(graph, llm, clock)
    ipo = ("Stripe IPO", "topic")
    stripe = ("Stripe", "organisation")
    script(
        llm,
        observations(
            noticed(1, "Asked about Nvidia", topic=("Nvidia", "topic")),
            noticed(2, "Asked for IPO news", topic=ipo, broader=stripe),
            noticed(3, "Asked for the IPO date", topic=ipo, broader=stripe),
        ),
        same(False),  # is "Stripe" the new "Stripe IPO"? (similar names)
        extraction(),
        extraction(),
        extraction(),
    )
    report = await extractor.run(5)

    stored = await graph.list_observations()
    assert stored[0].topic_id == nvidia.id
    assert [e.name for e in await graph.find_entities("Nvidia")] == ["Nvidia"]
    assert stored[1].topic_id == stored[2].topic_id
    links = [s for s in await graph.list_statements() if s.predicate == PART_OF]
    assert [s.text for s in links] == ["Stripe IPO is part of Stripe"]
    assert links[0].origin.value == "inferred" and links[0].kind.value == "fact"
    assert report.observations[0].links == 1


async def test_statement_entities_still_respect_types(
    graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    nvidia = await graph.create_entity("organisation", "Nvidia")
    extractor = make_extractor(graph, llm, clock)
    script(llm, same(False))  # the type penalty makes it only ambiguous
    resolved = await extractor.resolver.resolve("Nvidia", "person")
    assert resolved.entity.id != nvidia.id
    topic = await extractor.resolver.resolve("Nvidia", "topic", any_type=True)
    assert topic.entity.id == nvidia.id


async def test_retried_pass_replaces_instead_of_doubling(
    memory: SQLiteMemoryStore, graph: SQLiteGraphStore, llm: FakeLLM, clock: Clock
) -> None:
    await turn(memory, "a", "first question", ts=at(0))
    await turn(memory, "b", "second question", ts=at(1))
    clock.now = at(30)
    extractor = make_extractor(graph, llm, clock, chunk=1)
    script(llm, observations(noticed(1, "Asked the first question")), [LLMChunk(text="nope")])
    with pytest.raises(Exception):  # noqa: B017 - the second chunk's answer is not valid
        await extractor.run(1)
    assert len(await graph.list_observations()) == 1
    script(
        llm,
        observations(noticed(1, "Asked the first question")),
        observations(noticed(1, "Asked the second question")),
        extraction(),
    )
    await extractor.run(1)
    stored = await graph.list_observations()
    assert [o.note for o in stored] == ["Asked the first question", "Asked the second question"]


async def test_failing_pass_is_skipped_and_statements_still_extracted(
    memory: SQLiteMemoryStore,
    graph: SQLiteGraphStore,
    llm: FakeLLM,
    clock: Clock,
    jobs: SQLiteJobStore,
) -> None:
    await turn(memory, "a", "I live in Pune", ts=at(0))
    clock.now = at(30)
    extractor = make_extractor(graph, llm, clock)
    handler = extraction_handler(extractor, jobs, max_turn_failures=1)
    script(
        llm,
        [LLMChunk(text="not json")],
        [LLMChunk(text="not json")],  # the gateway retries once
        extraction(cand("The user lives in Pune", entity=("Pune", "place"), predicate="lives in")),
    )
    await request_extraction(jobs)
    job = await jobs.claim(clock())
    assert job is not None
    await handler(job)
    assert await graph.list_observations() == []
    assert [s.text for s in await graph.list_statements()] == ["The user lives in Pune"]
    assert await extractor.observe(await graph.turn_episodes("a")) is None  # marked done


# --- The app ---------------------------------------------------------------------------


async def test_app_requests_extraction_after_the_gap(tmp_path: Path) -> None:
    models = Models(chat=[reply_text("Hello."), reply_text("Hi again.")])
    learning = LearningSettings(conversation_gap_minutes=5)
    async with make_app(tmp_path / "lucy.db", models, learning=learning) as app:
        assert app.jobs is not None
        started = datetime.now(UTC)
        await run_turn(app, "hi")

        async def pending() -> list[Job]:
            assert app.jobs is not None
            found = await app.jobs.list_jobs(statuses=[JobStatus.PENDING])
            return [j for j in found if j.kind == EXTRACT_JOB_KIND]

        async def delayed() -> bool:
            return any(j.run_after >= started + timedelta(seconds=299) for j in await pending())

        await eventually(delayed)
        first = (await pending())[0].run_after
        await run_turn(app, "hello again")
        await eventually(lambda: _later(pending, first))
        assert len(await pending()) == 1
        assert models.extraction_llm.calls == []  # nothing learned before the gap


async def _later(pending: Any, than: datetime) -> bool:
    jobs = await pending()
    return len(jobs) == 1 and jobs[0].run_after > than
