"""Answers to Lucy's questions (ADR 0030 section 7) through extraction on the real
local model.

For each case a temporary database about an invented user (every statement here is
made up) holds what the question rests on; the log holds a first turn, the
proactive turn that asked the question, and the user's answer. Extraction runs on
the `extraction` role (`gemma4:12b-mlx` on Ollama, thinking off), then the
reaction pass (`feedback.record_reactions`, which also settles a plain yes or no
to an inference check). The statements are printed after each step. The embedder
is the one in `lucy.example.toml`. It never reads `lucy.toml` or `data/lucy.db`,
and calls no hosted model.

    uv run python checks/suggestions_live/answers_live.py [--model gemma4:12b-mlx]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lucy.app import BUILTIN_ADAPTER_MODULES  # noqa: E402
from lucy.core import registry  # noqa: E402
from lucy.core.config import LLMSettings, load_settings  # noqa: E402
from lucy.core.events import AssistantMessage, TimerFired, TurnEnded, UserMessage  # noqa: E402
from lucy.core.gateway import LLMGateway  # noqa: E402
from lucy.core.suggestions import NewSuggestion, SuggestionKind  # noqa: E402
from lucy.memory.extraction import Extractor  # noqa: E402
from lucy.memory.feedback import record_reactions  # noqa: E402
from lucy.memory.graph_store import SQLiteGraphStore  # noqa: E402
from lucy.memory.models import NewStatement, Origin, Sensitivity, StatementKind  # noqa: E402
from lucy.memory.sqlite_store import SQLiteMemoryStore  # noqa: E402
from lucy.memory.sqlite_suggestions import SQLiteSuggestionStore  # noqa: E402

NOW = datetime(2027, 3, 3, 9, 0, tzinfo=UTC)

CASES = (
    ("gap", "What does your sister Priya do?", "She's a vet in Pune."),
    (
        "check, yes",
        "I have the impression you usually skip lunch on Fridays. Is that right?",
        "yes, that's right",
    ),
    (
        "check, no",
        "I have the impression you usually skip lunch on Fridays. Is that right?",
        "no, I stopped doing that",
    ),
)


async def seed(graph: SQLiteGraphStore, case: str) -> int:
    await graph.rename_entity(1, "Maya")
    if case == "gap":
        priya = (await graph.create_entity("person", "Priya")).id
        new = NewStatement(
            subject_id=1,
            predicate="has_sister",
            object_id=priya,
            text="Priya is Maya's sister.",
            kind=StatementKind.FACT,
            origin=Origin.STATED,
            confidence=0.9,
            observed_at=NOW - timedelta(days=20),
            sensitivity=Sensitivity.NONE,
        )
    else:
        new = NewStatement(
            subject_id=1,
            predicate="skips_lunch_on",
            object_value="Fridays",
            text="Maya usually skips lunch on Fridays.",
            kind=StatementKind.HABIT,
            origin=Origin.INFERRED,
            confidence=0.45,
            observed_at=NOW - timedelta(days=20),
            sensitivity=Sensitivity.NONE,
        )
    return (await graph.add_statement(new)).id


async def show(graph: SQLiteGraphStore, title: str) -> None:
    print(f"  {title}:")
    for s in await graph.list_statements():
        state = "current" if s.is_current(NOW + timedelta(hours=1)) else "closed"
        print(
            f"    #{s.id} [{s.kind.value}, {s.origin.value}, {s.confidence:.2f}, {state}] {s.text}"
        )


async def run_case(gateway, embedder, case: str, question: str, answer: str) -> None:
    print(f"\n== {case}: Lucy: {question!r}  User: {answer!r}")
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "live.db"
        clock = lambda: NOW + timedelta(minutes=30)  # noqa: E731
        async with (
            SQLiteMemoryStore(db) as memory,
            SQLiteGraphStore(db, embedder, clock=clock) as graph,
            SQLiteSuggestionStore(db, clock=lambda: NOW) as store,
        ):
            sid = await seed(graph, case)
            row = await store.add(
                NewSuggestion(
                    kind=SuggestionKind.QUESTION,
                    text=question,
                    topic_id=None,
                    statement_ids=(sid,),
                    expires_at=NOW + timedelta(days=3),
                )
            )
            s = "live"
            t = NOW
            for event in (
                UserMessage(session_id=s, turn_id="t0", ts=t, text="Good morning, Lucy."),
                AssistantMessage(session_id=s, turn_id="t0", ts=t, text="Good morning!"),
                TurnEnded(session_id=s, turn_id="t0", ts=t, reason="completed"),
                TimerFired(session_id=s, turn_id="t1", ts=t, name="suggestion"),
                AssistantMessage(session_id=s, turn_id="t1", ts=t, text=question),
                TurnEnded(session_id=s, turn_id="t1", ts=t, reason="completed"),
            ):
                await memory.append_episode(event)
            claimed = await store.claim_next(t, t.date(), t - timedelta(hours=9), "live")
            assert claimed is not None and claimed.id == row.id
            await store.mark_delivered(row.id, "live", s, "t1")
            a = t + timedelta(seconds=20)
            for event in (
                UserMessage(session_id=s, turn_id="t2", ts=a, text=answer),
                AssistantMessage(session_id=s, turn_id="t2", ts=a, text="Thanks, noted."),
                TurnEnded(session_id=s, turn_id="t2", ts=a, reason="completed"),
            ):
                await memory.append_episode(event)
            extractor = Extractor(graph, gateway, clock=clock)
            report = await extractor.run(10)
            for turn in report.turns:
                if turn.extraction is not None:
                    said = [(c.kind, c.text) for c in turn.extraction.statements]
                    print(f"  model, turn {turn.key}: {said}")
            await show(graph, "after extraction")
            run = await record_reactions(graph, store, now=NOW + timedelta(minutes=30))
            print(f"  reaction: {[r.reaction.value for r in run.recorded if r.reaction]}")
            print(f"  settled by code: {run.settled}")
            await show(graph, "after the reaction pass")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="gemma4:12b-mlx")
    args = parser.parse_args()
    registry.load_adapters(BUILTIN_ADAPTER_MODULES)
    local = {
        "adapter": "ollama",
        "model": args.model,
        "context_window": 32768,
        "extra": {"reasoning_effort": "none", "max_tokens": 2048},
    }
    settings = LLMSettings.model_validate({"roles": {"chat": local, "extraction": local}})
    gateway = LLMGateway.from_settings(settings)
    example = load_settings(ROOT / "lucy.example.toml")
    assert example.embedder is not None
    embedder = registry.create("embedder", example.embedder.adapter, **example.embedder.options)
    for case in CASES:
        await run_case(gateway, embedder, *case)


if __name__ == "__main__":
    asyncio.run(main())
