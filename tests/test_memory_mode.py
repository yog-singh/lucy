"""What memory a chat prompt carries: the `full` and `relevant` modes (ADR 0030, section 5)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from lucy.core.config import (
    AdapterConfig,
    ContextSettings,
    LLMSettings,
    RetrievalSettings,
    Settings,
    hosted_reason,
)
from lucy.core.context import ContextBuilder, SectionReport
from lucy.core.trace import sent_memory
from lucy.core.types import MemoryContext, Message, Role
from lucy.memory.graph_store import SQLiteGraphStore
from lucy.memory.models import USER_ENTITY_ID, StatementKind
from lucy.memory.retrieval import (
    LIFT_MIN_HITS,
    RELEVANT_DEFAULTS,
    Retriever,
    core_text,
    retrieval_options,
)
from tests.graph_support import HASHING_RETRIEVAL, Clock, HashingEmbedder, new

PROFILE = "Asha is a data analyst in Pune who runs on Tuesdays and keeps a balcony garden."


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
async def graph(tmp_path: Path, embedder: HashingEmbedder) -> AsyncIterator[SQLiteGraphStore]:
    async with SQLiteGraphStore(tmp_path / "lucy.db", embedder, clock=Clock()) as g:
        yield g


def retriever(graph: SQLiteGraphStore, embedder: HashingEmbedder, **options: Any) -> Retriever:
    return Retriever(graph, embedder, clock=Clock(), **{**HASHING_RETRIEVAL, **options})


# --- Which mode -------------------------------------------------------------------


def settings(chat: AdapterConfig, memory: str | None = None) -> Settings:
    return Settings(
        llm=LLMSettings(roles={"chat": chat}),
        context=ContextSettings(memory=memory),  # type: ignore[arg-type]
    )


LOCAL = AdapterConfig(adapter="ollama", options={"model": "m"})
HOSTED = AdapterConfig(adapter="anthropic", options={"model": "m"})


def test_hosted_reason_tells_local_from_hosted_adapters() -> None:
    assert hosted_reason(LOCAL) is None
    for url in ("http://localhost:11434", "http://127.0.0.1:8080/v1", "http://[::1]:11434"):
        assert (
            hosted_reason(AdapterConfig(adapter="openai_compat", options={"base_url": url})) is None
        )
    assert hosted_reason(HOSTED) == "adapter 'anthropic'"
    remote = AdapterConfig(adapter="ollama", options={"base_url": "http://gpu.example.net"})
    assert hosted_reason(remote) == "ollama at http://gpu.example.net"


def test_memory_mode_defaults_by_where_chat_runs_and_can_be_set() -> None:
    assert settings(LOCAL).memory_mode == "full"
    assert settings(HOSTED).memory_mode == "relevant"
    assert settings(HOSTED, "full").memory_mode == "full"
    assert settings(LOCAL, "relevant").memory_mode == "relevant"


def test_retrieval_options_layer_the_relevant_defaults() -> None:
    full = {"vector_min_similarity": 0.7, "max_statements": 8}
    assert retrieval_options("full", full, {"max_statements": 2}) == {**full, "mode": "full"}
    relevant = retrieval_options("relevant", full, {"min_lift": 0.1})
    assert relevant["vector_min_similarity"] == 0.7  # a floor the relevant mode does not set
    assert relevant["max_statements"] == RELEVANT_DEFAULTS["max_statements"]
    assert relevant["min_lift"] == 0.1 and relevant["mode"] == "relevant"
    defaults = RetrievalSettings()
    assert defaults.model_dump(exclude_none=True, exclude={"relevant"}) == {}


# --- The core ----------------------------------------------------------------------


async def test_core_text_is_the_name_and_aliases_only(graph: SQLiteGraphStore) -> None:
    assert core_text(await graph.user_entity()) == ""  # the name is not known yet
    await graph.rename_entity(USER_ENTITY_ID, "Asha", keep_old_as_alias=False)
    assert core_text(await graph.user_entity()) == "The user's name is Asha."
    await graph.add_alias(USER_ENTITY_ID, "Ash")
    assert core_text(await graph.user_entity()) == "The user's name is Asha (also called Ash)."


async def prepare(graph: SQLiteGraphStore) -> None:
    await graph.rename_entity(USER_ENTITY_ID, "Asha", keep_old_as_alias=False)
    await graph.save_profile(PROFILE)
    await graph.add_statement(new("Reply in Marathi", kind=StatementKind.INSTRUCTION))
    await graph.add_statement(new("Asha runs on Tuesdays"))


def build(memory: MemoryContext) -> list[Message]:
    builder = ContextBuilder("You are Lucy.", layout="stable_prefix")
    history = [Message(role=Role.USER, content="when do I run?")]
    return builder.build(memory=memory, history=history, context_window=8000).messages


async def test_relevant_prompt_has_the_core_and_instructions_but_no_profile(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    await prepare(graph)
    memory = await retriever(graph, embedder, mode="relevant").retrieve("when do I run?", 500)
    assert memory.mode == "relevant"
    stable = build(memory)[0].content
    assert "The user's name is Asha." in stable
    assert "Reply in Marathi" in stable
    assert PROFILE not in "\n".join(m.content for m in build(memory))
    assert (await graph.current_profile()).content == PROFILE  # still stored  # type: ignore[union-attr]


async def test_full_prompt_is_byte_for_byte_as_before(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    await prepare(graph)
    memory = await retriever(graph, embedder).retrieve("when do I run?", 500)
    assert memory.mode == "full" and memory.profile == PROFILE
    # What the context held before the memory modes, built into a prompt.
    before = MemoryContext(
        profile=memory.profile, instructions=memory.instructions, statements=memory.statements
    )
    assert before.statements == ["Asha runs on Tuesdays"]
    assert build(memory) == build(before)


# --- The stricter bar ----------------------------------------------------------------


async def test_small_talk_retrieves_nothing_when_skipped(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    await graph.add_statement(new("Asha says good morning to the neighbours"))
    for query in ("Good morning!", "hi Lucy, thanks", "okay"):
        assert await retriever(graph, embedder, skip_small_talk=True).rank(query) == []
    assert await retriever(graph, embedder).rank("Good morning!") != []
    assert await retriever(graph, embedder, skip_small_talk=True).rank("neighbours?") != []


async def test_a_flat_best_match_retrieves_nothing_unless_an_entity_is_named(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    mira = await graph.create_entity("person", "Mira", summary="sister")
    await graph.add_statement(new("Mira works night shifts", subject_id=mira.id))
    for i in range(LIFT_MIN_HITS):
        await graph.add_statement(new(f"Asha owns plant number {i}"))
    strict = retriever(graph, embedder, min_lift=0.99)  # no best match stands out that far
    assert await strict.rank("plant") == []
    assert await retriever(graph, embedder).rank("plant") != []
    named = [r.statement.text for r in await strict.rank("how is Mira?")]
    assert "Mira works night shifts" in named
    assert await retriever(graph, embedder, min_lift=0).rank("plant") != []  # 0 is off


async def test_the_lift_is_not_checked_on_a_small_graph(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    for i in range(LIFT_MIN_HITS - 1):
        await graph.add_statement(new(f"Asha owns plant number {i}"))
    assert await retriever(graph, embedder, min_lift=0.99).rank("plant") != []


async def test_similar_entities_off_expands_only_named_ones(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    mira = await graph.create_entity("person", "Mira", summary="nurse")
    await graph.add_statement(new("Mira works night shifts", subject_id=mira.id))

    async def texts(**options: Any) -> list[str]:
        return [r.statement.text for r in await retriever(graph, embedder, **options).rank("nurse")]

    assert "Mira works night shifts" in await texts()
    assert await texts(similar_entities=False) == []


async def test_full_mode_retrieval_is_unchanged(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    """The `full` mode's options leave every new mechanism off, so ranking is as
    before the modes (a Retriever built without them)."""
    await prepare(graph)
    await graph.add_statement(new("Asha says good morning to the neighbours"))
    full = Retriever(
        graph, embedder, clock=Clock(), **retrieval_options("full", HASHING_RETRIEVAL, {})
    )
    assert (full.mode, full.skip_small_talk, full.min_lift, full.similar_entities) == (
        "full",
        False,
        None,
        True,
    )
    plain = retriever(graph, embedder)
    for query in ("good morning", "when do I run?", "neighbours"):
        assert await full.rank(query) == await plain.rank(query)
        assert await full.retrieve(query, 500) == await plain.retrieve(query, 500)


# --- What the trace records -----------------------------------------------------------


async def test_sent_memory_records_the_statements_that_fitted(
    graph: SQLiteGraphStore, embedder: HashingEmbedder
) -> None:
    await prepare(graph)
    run = await graph.add_statement(new("Asha runs 5 km"))
    memory = await retriever(graph, embedder, mode="relevant").retrieve("runs", 500)
    assert run.id in memory.statement_ids
    report = [SectionReport(name="memories", tokens=10, included=1, dropped=1)]
    sent = sent_memory(memory, report)
    assert sent.mode == "relevant"
    assert [(s.id, s.text) for s in sent.statements] == [
        (memory.statement_ids[0], memory.statements[0])
    ]
    assert sent_memory(MemoryContext(statements=["a"]), report).statements[0].id is None
