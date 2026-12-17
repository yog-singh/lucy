"""The sensitivity tag and the gate of the `relevant` mode (ADR 0030, section 5).

All statements here are invented.
"""

from __future__ import annotations

import io
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from lucy.core.context import SectionReport
from lucy.core.events import AssistantMessage, TurnWith, UserMessage
from lucy.core.gateway import LLMGateway
from lucy.core.orchestrator import earlier_user_text
from lucy.core.trace import SentMemory, sent_memory
from lucy.core.types import MemoryContext
from lucy.memory.extraction import Extractor
from lucy.memory.graph_store import SQLiteGraphStore
from lucy.memory.maintenance import sensitivity_handler
from lucy.memory.models import Sensitivity, Statement, stricter
from lucy.memory.policy import MemoryPolicy
from lucy.memory.retrieval import RELEVANT_DEFAULTS, Retriever, retrieval_options
from lucy.memory.sensitivity import (
    SENSITIVITY_JOB,
    Floor,
    classify_unclassified,
    floor,
    word_lists,
)
from lucy.memory.sqlite_jobs import SQLiteJobStore
from lucy.memory.sqlite_store import SQLiteMemoryStore
from tests.fakes import FakeLLM
from tests.graph_support import HASHING_RETRIEVAL, Clock, HashingEmbedder, new
from tests.memory_extraction_support import (
    TEST_POLICY_VALUES,
    cand,
    extraction,
    reply,
    turn,
)

H, M, R, N = Sensitivity.HEALTH, Sensitivity.MONEY, Sensitivity.RELATIONSHIPS, Sensitivity.NONE


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
async def graph(tmp_path: Path, embedder: HashingEmbedder) -> AsyncIterator[SQLiteGraphStore]:
    async with SQLiteGraphStore(tmp_path / "lucy.db", embedder, clock=Clock()) as g:
        yield g


# --- The tag, the floor and merging -----------------------------------------------------


def test_floor_raises_and_never_lowers() -> None:
    assert floor("Mira changed her medication in May", N) is H
    assert floor("Mira changed her medications", None) is H  # plural, unclassified
    assert floor("Asha is paying off a loan", N) is M
    assert floor("Asha's boyfriend lives in Goa", N) is R
    assert floor("Asha's brother lives in Goa", N) is N
    assert floor("Asha's brother lives in Goa", None) is None  # nothing to raise
    # A category the model gave is never lowered or moved.
    assert floor("Asha likes long walks", M) is M
    assert floor("Asha's salary went up", H) is H
    # Whole words only.
    assert floor("Asha bought a debtor's guide", N) is N


def test_word_lists_can_be_overridden_per_category() -> None:
    words = Floor(word_lists({"health": ["physio"], "money": []}))
    assert floor("Asha sees a physio", N, words) is H
    assert floor("Asha sees a therapist", N, words) is N  # the default list was replaced
    assert floor("Asha took a loan", N, words) is N  # turned off
    assert floor("Asha's girlfriend cooks", N, words) is R  # untouched
    with pytest.raises(ValueError):
        word_lists({"none": ["x"]})


def test_stricter_prefers_a_category_then_unclassified() -> None:
    assert stricter(N, H) is H and stricter(H, N) is H
    assert stricter(N, None) is None and stricter(None, N) is None
    assert stricter(None, M) is M
    assert stricter(H, M) is H  # both categories: the first
    assert stricter(N, N) is N


async def test_reinforcement_and_supersession_keep_the_stricter_tag(
    graph: SQLiteGraphStore,
) -> None:
    s = await graph.add_statement(new("Asha has a cousin in Pune", sensitivity=N))
    assert s.sensitivity is N
    s = await graph.reinforce(s.id, sensitivity=R)
    assert s.sensitivity is R
    s = await graph.reinforce(s.id, sensitivity=N)
    assert s.sensitivity is R  # never lowered
    s = await graph.reinforce(s.id)
    assert s.sensitivity is R
    old = await graph.add_statement(new("Asha owes Ravi money", sensitivity=M))
    newer = await graph.supersede(old.id, new("Asha has paid Ravi back", sensitivity=N))
    assert newer.sensitivity is M
    plain = await graph.add_statement(new("Asha lives in Pune", sensitivity=N))
    moved = await graph.supersede(plain.id, new("Asha lives in Goa"))
    assert moved.sensitivity is None  # unclassified is stricter than none


async def test_extraction_stores_the_models_tag_raised_by_the_floor(
    tmp_path: Path, graph: SQLiteGraphStore
) -> None:
    llm = FakeLLM([])
    extractor = Extractor(
        graph, LLMGateway({"extraction": llm}), policy=MemoryPolicy(**TEST_POLICY_VALUES)
    )
    async with SQLiteMemoryStore(tmp_path / "lucy.db") as memory:
        when = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)
        await turn(memory, "t1", "Some news about me.", ts=when)
    llm._responses.append(
        list(
            extraction(
                cand("The user sees a cardiologist", sensitivity="health"),
                cand("The user has a new salary", sensitivity="none"),
                cand("The user has a cat", sensitivity="none"),
                cand("The user plays chess", sensitivity=None),
            )
        )
    )
    await extractor.run(1)
    tags = {s.text: s.sensitivity for s in await graph.list_statements()}
    assert tags == {
        "The user sees a cardiologist": H,
        "The user has a new salary": M,  # the floor
        "The user has a cat": N,
        "The user plays chess": None,  # no tag: the backfill classifies it
    }


# --- The backfill -------------------------------------------------------------------------


def tags(*pairs: tuple[int, str]) -> list[Any]:
    return reply({"tags": [{"number": n, "sensitivity": t} for n, t in pairs]})


async def test_backfill_classifies_in_batches_resumes_and_is_idle_when_done(
    graph: SQLiteGraphStore,
) -> None:
    texts = ["Asha sees a physio", "Asha has a dog", "Asha's debt is growing", "Asha likes tea"]
    for text in texts:
        await graph.add_statement(new(text))
    tagged = await graph.add_statement(new("Asha owns a kite", sensitivity=N))
    assert await graph.count_unclassified() == 4
    llm = FakeLLM([tags((1, "health"), (2, "none")), tags((1, "none"), (2, "none"))])
    gateway = LLMGateway({"extraction": llm})

    first = await classify_unclassified(gateway, graph, batch_size=2, batches=1)
    assert (first.calls, first.classified, first.remaining) == (1, 2, 2)
    second = await classify_unclassified(gateway, graph, batch_size=2, batches=5)
    assert (second.calls, second.classified, second.remaining) == (1, 2, 0)
    by_text = {s.text: s.sensitivity for s in await graph.list_statements()}
    assert by_text == {
        "Asha sees a physio": H,
        "Asha has a dog": N,
        "Asha's debt is growing": M,  # the model said none; the floor raised it
        "Asha likes tea": N,
        "Asha owns a kite": N,
    }
    assert "Asha owns a kite" not in llm.calls[0][-1].content  # already tagged
    idle = await classify_unclassified(gateway, graph)
    assert (idle.calls, idle.classified) == (0, 0) and len(llm.calls) == 2
    stats = await graph.stats()
    assert stats.current_by_sensitivity == {H: 1, M: 1} and stats.current_unclassified == 0
    assert tagged.id


async def test_backfill_stops_when_the_model_tags_nothing(graph: SQLiteGraphStore) -> None:
    await graph.add_statement(new("Asha has a dog"))
    llm = FakeLLM([tags((7, "none"))])  # a number that is not in the batch
    result = await classify_unclassified(LLMGateway({"extraction": llm}), graph, batches=5)
    assert (result.calls, result.classified, result.remaining) == (1, 0, 1)


async def test_set_sensitivities_never_overwrites_a_tag(graph: SQLiteGraphStore) -> None:
    s = await graph.add_statement(new("Asha has a dog", sensitivity=H))
    assert await graph.set_sensitivities({s.id: N}) == 0
    assert (await graph.get_statement(s.id)).sensitivity is H  # type: ignore[union-attr]


async def test_sensitivity_job_continues_while_work_remains(
    tmp_path: Path, graph: SQLiteGraphStore
) -> None:
    for i in range(3):
        await graph.add_statement(new(f"Asha owns plant {i}"))
    llm = FakeLLM([tags((1, "none")), tags((1, "none")), tags((1, "none"))])
    async with SQLiteJobStore(tmp_path / "lucy.db") as jobs:
        handle = sensitivity_handler(
            LLMGateway({"extraction": llm}), graph, jobs, batch_size=1, batches=1
        )
        job = await jobs.enqueue(SENSITIVITY_JOB, {}, dedupe_key=SENSITIVITY_JOB)
        await handle(job)
        pending = [j for j in await jobs.list_jobs() if j.id != job.id]
        assert [j.kind for j in pending] == [SENSITIVITY_JOB]
        assert await graph.count_unclassified() == 2


# --- The gate --------------------------------------------------------------------------------


def relevant(graph: SQLiteGraphStore, embedder: HashingEmbedder, **options: Any) -> Retriever:
    opts = retrieval_options("relevant", HASHING_RETRIEVAL, {})
    # The hashing embedder's scores: keep the stricter bar's lift and small-talk rules off
    # where they would hide what is tested.
    opts |= {"min_lift": None, "vector_margin": None, "keyword_min_similarity": None}
    return Retriever(graph, embedder, clock=Clock(), **{**opts, **options})


async def mira(graph: SQLiteGraphStore) -> dict[str, Statement]:
    person = await graph.create_entity("person", "Mira")
    rows = {
        "heart": new("Mira sees a cardiologist every month", subject_id=person.id, sensitivity=H),
        "city": new("Mira lives in Leeds near the canal", subject_id=person.id, sensitivity=N),
        "new": new("Mira started a pottery course", subject_id=person.id),
    }
    return {k: await graph.add_statement(v) for k, v in rows.items()}


async def test_a_direct_vector_hit_passes_the_gate(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    s = await mira(graph)
    memory = await relevant(graph, embedder).retrieve(
        "does Mira see a cardiologist every month", 500
    )
    assert s["heart"].id in memory.statement_ids
    assert memory.statement_sensitivities[memory.statement_ids.index(s["heart"].id)] == "health"


async def test_expansion_only_and_unclassified_are_withheld_none_is_not(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    s = await mira(graph)
    memory = await relevant(graph, embedder).retrieve("how is Mira doing these days lately", 500)
    assert memory.statement_ids == [s["city"].id]  # came through the name; tagged none
    assert sorted(memory.withheld_ids) == sorted([s["heart"].id, s["new"].id])
    assert all("cardiologist" not in line for line in memory.statements)


async def test_keyword_only_is_withheld(graph: SQLiteGraphStore, embedder: HashingEmbedder) -> None:
    heart = await graph.add_statement(new("Asha sees a cardiologist every month", sensitivity=H))
    query = "cardiologist appointment tomorrow weather forecast rain"
    ranked = await relevant(graph, embedder).rank(query)
    assert [(r.statement.id, r.direct) for r in ranked] == [(heart.id, False)]
    memory = await relevant(graph, embedder).retrieve(query, 500)
    assert memory.statements == [] and memory.withheld_ids == [heart.id]


async def test_full_mode_does_not_gate(graph: SQLiteGraphStore, embedder: HashingEmbedder) -> None:
    s = await mira(graph)
    full = Retriever(
        graph, embedder, clock=Clock(), **retrieval_options("full", HASHING_RETRIEVAL, {})
    )
    assert full.gate_sensitive is False and RELEVANT_DEFAULTS["gate_sensitive"] is True
    memory = await full.retrieve("how is Mira doing these days lately", 500)
    assert set(memory.statement_ids) == {x.id for x in s.values()}
    assert memory.withheld_ids == [] and memory.follow_up is False


async def test_the_gate_can_be_turned_off_in_the_relevant_mode(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    s = await mira(graph)
    open_ = relevant(graph, embedder, gate_sensitive=False)
    memory = await open_.retrieve("how is Mira doing these days lately", 500)
    assert s["heart"].id in memory.statement_ids and memory.withheld_ids == []


# --- Follow-up questions --------------------------------------------------------------------


async def test_a_follow_up_retries_with_the_earlier_message(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    bday = await graph.add_statement(new("Asha's sister Nila has her birthday on 3 May"))
    r = relevant(graph, embedder, gate_sensitive=False)
    alone = await r.retrieve("and when does it happen", 500)
    assert alone.statements == []
    memory = await r.retrieve(
        "and when does it happen", 500, earlier="tell me about my sister Nila"
    )
    assert memory.statement_ids == [bday.id] and memory.follow_up is True
    # Not for small talk, and not when the message alone finds something.
    chat = await r.retrieve("thanks!", 500, earlier="tell me about my sister Nila")
    assert chat.statements == [] and chat.follow_up is False
    direct = await r.retrieve("Nila birthday", 500, earlier="something about Leeds")
    assert direct.statement_ids == [bday.id] and direct.follow_up is False
    # Not in the full mode.
    full = Retriever(
        graph, embedder, clock=Clock(), **retrieval_options("full", HASHING_RETRIEVAL, {})
    )
    assert (
        await full.retrieve("and when does it happen", 500, earlier="my sister Nila")
    ).statements == []


T = datetime(2026, 12, 1, 18, 0, tzinfo=UTC)
GAP = timedelta(minutes=5)


def say(text: str, turn: str, minutes: float) -> UserMessage:
    return UserMessage(session_id="s", turn_id=turn, text=text, ts=T + timedelta(minutes=minutes))


def test_earlier_user_text_is_the_users_previous_message_only() -> None:
    first = say("tell me about my sister", "t1", 0)
    lucy = AssistantMessage(
        session_id="s", turn_id="t1", text="Your sister Nila lives in Leeds.", ts=T
    )
    now = say("and when is her birthday?", "t2", 2)
    assert earlier_user_text([first, lucy, now], now, GAP) == "tell me about my sister"
    # Lucy's reply is never used, even when it is the latest thing before.
    assert earlier_user_text([lucy, now], now, GAP) is None
    # Too old: another conversation.
    late = say("and when is her birthday?", "t2", 6)
    assert earlier_user_text([first, lucy, late], late, GAP) is None
    # A guest's turn is never used.
    guest = TurnWith(
        session_id="s", turn_id="t1", role="guest", name="Ravi", basis="voice", message_id=first.id
    )
    assert earlier_user_text([guest, first, lucy, now], now, GAP) is None
    owner = TurnWith(
        session_id="s", turn_id="t1", role="owner", name="Asha", basis="voice", message_id=first.id
    )
    assert earlier_user_text([owner, first, lucy, now], now, GAP) == "tell me about my sister"
    # The current message alone: nothing earlier.
    assert earlier_user_text([now], now, GAP) is None


# --- The trace ---------------------------------------------------------------------------------


def test_the_trace_records_tags_withheld_ids_and_follow_up() -> None:
    memory = MemoryContext(
        statements=["Mira lives in Leeds", "Asha sees a physio"],
        statement_ids=[4, 9],
        statement_sensitivities=["none", "health"],
        withheld_ids=[12, 15],
        follow_up=True,
        mode="relevant",
    )
    report = [SectionReport(name="memories", tokens=10, included=2, dropped=0)]
    sent = sent_memory(memory, report)
    assert [(s.id, s.sensitivity) for s in sent.statements] == [(4, "none"), (9, "health")]
    assert sent.withheld == [12, 15] and sent.follow_up is True
    # A trace stored before the tag still loads.
    old = SentMemory.model_validate_json('{"mode": "full", "statements": [{"id": 1, "text": "x"}]}')
    assert old.statements[0].sensitivity is None and old.withheld == []


# --- The CLI ----------------------------------------------------------------------------------


def test_statement_line_shows_a_category_only() -> None:
    from lucy.clients.memory_cli import statement_line

    def line(tag: Sensitivity | None) -> str:
        return statement_line(
            Statement(
                id=3,
                subject_id=1,
                predicate="sees",
                text="Asha sees a physio",
                kind="fact",
                origin="stated",
                confidence=0.9,
                evidence_count=1,
                recorded_at=T,
                last_observed_at=T,
                sensitivity=tag,
            ),
            now=T,
        )

    assert line(H) == "#3 [fact, stated, 0.90, health] Asha sees a physio"
    assert line(N) == "#3 [fact, stated, 0.90] Asha sees a physio"
    assert line(None) == "#3 [fact, stated, 0.90] Asha sees a physio"
    assert io.StringIO  # the status and why lines are covered in test_memory_cli


async def test_no_entity_summary_or_profile_reaches_a_relevant_context(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    """In the `relevant` mode retrieval puts only the core, the instructions and the
    gated statement lines in the context: an entity's summary (which may be written
    from sensitive statements) and the profile never are."""
    person = await graph.create_entity("person", "Mira", summary="Mira sees a cardiologist.")
    await graph.add_statement(new("Mira lives in Leeds", subject_id=person.id, sensitivity=N))
    await graph.save_profile("Asha's friend Mira sees a cardiologist.")
    memory = await relevant(graph, embedder).retrieve("how is Mira", 500)
    everything = " ".join([memory.profile, *memory.instructions, *memory.statements])
    assert "cardiologist" not in everything
    assert memory.statements == ["Mira lives in Leeds"]


async def test_a_vector_hit_on_a_name_alone_is_withheld(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    person = await graph.create_entity("person", "Mira", aliases=["Mimi"])
    med = await graph.add_statement(
        new("Mira takes medication", subject_id=person.id, sensitivity=H)
    )
    r = relevant(graph, embedder)
    on_name = await r.rank("Mira update")
    assert [(x.statement.id, x.direct) for x in on_name] == [(med.id, False)]
    assert (await r.retrieve("Mimi's update", 500)).withheld_ids == [med.id]
    asked = await r.retrieve("Mira medication", 500)
    assert asked.statement_ids == [med.id]
    # Not gated: a name is enough.
    open_ = relevant(graph, embedder, gate_sensitive=False)
    assert [x.direct for x in await open_.rank("Mira update")] == [True]
