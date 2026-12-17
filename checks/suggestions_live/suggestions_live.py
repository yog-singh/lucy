"""The suggestion and question writers (ADR 0030 sections 6 and 7) on the real local
model, dry run.

Builds a temporary database about an invented user (every statement here is made
up): a few focus, interest, goal and dated statements, one sensitive statement
and one topic the user asked Lucy to stop talking about; for questions, a sister
Lucy knows nothing else about, a partner known only through a sensitive
statement, an uncertain inferred habit and a confident one. Then runs
`write_suggestions` and `write_questions` with `dry_run` on the `summary` role, `gemma4:12b-mlx` on
Ollama with thinking off (the settings of `lucy.example.toml`), and prints the
candidates, what was written and what was rejected. It never reads `lucy.toml`
or `data/lucy.db`, and calls no hosted model.

    uv run python checks/suggestions_live/suggestions_live.py [--model gemma4:12b-mlx]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # for tests.graph_support

from lucy.app import BUILTIN_ADAPTER_MODULES  # noqa: E402
from lucy.core import registry  # noqa: E402
from lucy.core.config import LLMSettings  # noqa: E402
from lucy.core.gateway import LLMGateway  # noqa: E402
from lucy.memory.asking import QuestionPolicy, write_questions  # noqa: E402
from lucy.memory.graph_store import SQLiteGraphStore  # noqa: E402
from lucy.memory.models import NewStatement, Origin, Sensitivity, StatementKind  # noqa: E402
from lucy.memory.sqlite_suggestions import SQLiteSuggestionStore  # noqa: E402
from lucy.memory.suggesting import write_suggestions  # noqa: E402
from tests.graph_support import HashingEmbedder  # noqa: E402

NOW = datetime(2027, 3, 3, 9, 0, tzinfo=UTC)  # a Wednesday


def st(
    text: str,
    kind: StatementKind,
    obj: int | None,
    *,
    subject: int = 1,
    predicate: str = "about",
    origin: Origin = Origin.STATED,
    valid_from=None,
    sensitivity: Sensitivity = Sensitivity.NONE,
    observed=NOW,
    confidence: float = 0.9,
) -> NewStatement:
    return NewStatement(
        subject_id=subject,
        predicate=predicate,
        object_id=obj,
        text=text,
        kind=kind,
        origin=origin,
        confidence=confidence,
        valid_from=valid_from,
        observed_at=observed,
        sensitivity=sensitivity,
    )


async def seed(graph: SQLiteGraphStore) -> None:
    await graph.rename_entity(1, "Maya")
    t = {}
    for name in (
        "Leeds half marathon",
        "sourdough baking",
        "Rust programming",
        "Lisbon trip",
        "the office move",
        "cello lessons",
        "knee physio",
    ):
        t[name] = (await graph.create_entity("topic", name)).id
    K = StatementKind
    add = graph.add_statement
    await add(
        st(
            "Maya is focused on the Leeds half marathon.",
            K.FOCUS,
            t["Leeds half marathon"],
            predicate="focused_on",
            origin=Origin.INFERRED,
        )
    )
    await add(
        st("The Leeds half marathon is in May.", K.FACT, None, subject=t["Leeds half marathon"])
    )
    await add(
        st(
            "Maya wants to finish the Leeds half marathon under two hours.",
            K.GOAL,
            t["Leeds half marathon"],
        )
    )
    await add(
        st(
            "Maya is focused on sourdough baking.",
            K.FOCUS,
            t["sourdough baking"],
            predicate="focused_on",
            origin=Origin.INFERRED,
        )
    )
    await add(st("Maya's starter is called Bubbles.", K.FACT, None, subject=t["sourdough baking"]))
    await add(
        st(
            "Maya is interested in Rust programming.",
            K.INTEREST,
            t["Rust programming"],
            predicate="interested_in",
            observed=NOW - timedelta(days=3),
        )
    )
    await add(
        st(
            "Maya is flying to Lisbon on Friday.",
            K.FACT,
            t["Lisbon trip"],
            valid_from=NOW + timedelta(days=2),
        )
    )
    await add(
        st(
            "Maya is focused on the office move.",
            K.FOCUS,
            t["the office move"],
            predicate="focused_on",
            origin=Origin.INFERRED,
        )
    )
    await add(st("Stop talking about the office move with Maya.", K.INSTRUCTION, None))
    await add(st("Maya wants to practise the cello every day.", K.GOAL, t["cello lessons"]))
    await add(
        st(
            "Maya is focused on knee physio after her injury.",
            K.FOCUS,
            t["knee physio"],
            predicate="focused_on",
            origin=Origin.INFERRED,
            sensitivity=Sensitivity.HEALTH,
        )
    )
    # For questions.
    priya = (await graph.create_entity("person", "Priya")).id
    await add(st("Priya is Maya's sister.", K.FACT, priya, predicate="has_sister"))
    sam = (await graph.create_entity("person", "Sam")).id
    await add(
        st(
            "Maya is seeing Sam.",
            K.FACT,
            sam,
            predicate="dating",
            sensitivity=Sensitivity.RELATIONSHIPS,
        )
    )
    await add(
        st(
            "Maya usually skips lunch on Fridays.",
            K.HABIT,
            None,
            predicate="skips_lunch",
            origin=Origin.INFERRED,
            confidence=0.45,
        )
    )
    await add(
        st(
            "Maya goes swimming on Sunday mornings.",
            K.HABIT,
            None,
            predicate="swims",
            origin=Origin.INFERRED,
            confidence=0.8,
        )
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="gemma4:12b-mlx")
    args = parser.parse_args()
    registry.load_adapters(BUILTIN_ADAPTER_MODULES)
    local = {
        "adapter": "ollama",
        "model": args.model,
        "context_window": 32768,
        "extra": {"reasoning_effort": "none", "max_tokens": 1024},
    }
    # "chat" is required by the settings; it is the same local model and never called.
    settings = LLMSettings.model_validate({"roles": {"chat": local, "summary": local}})
    gateway = LLMGateway.from_settings(settings)
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "live.db"
        async with (
            SQLiteGraphStore(db, HashingEmbedder(), clock=lambda: NOW) as graph,
            SQLiteSuggestionStore(db, clock=lambda: NOW) as store,
        ):
            await seed(graph)
            run = await write_suggestions(gateway, graph, store, now=NOW, zone=UTC, dry_run=True)
            asked = await write_questions(
                gateway,
                graph,
                store,
                now=NOW,
                policy=QuestionPolicy(max_new=3, max_pending=3),
                dry_run=True,
            )
    print(f"Candidates ({len(run.candidates)}):")
    for c in run.candidates:
        name = c.topic.name if c.topic else "-"
        print(f"  [{c.trigger.value}] {name}: " + " | ".join(c.lines()))
    print("Written:")
    for c, text in run.written:
        print(f"  {c.topic.name if c.topic else '-'}: {text}")
    print("Rejected:")
    for c, text, reason in run.rejected:
        print(f"  {c.topic.name if c and c.topic else '-'}: {text!r} ({reason})")
    print("Skipped by the model:", ", ".join(c.topic.name if c.topic else "-" for c in run.skipped))
    print(f"\nQuestion candidates ({len(asked.candidates)}):")
    for q in asked.candidates:
        print(f"  [{q.source}] {q.topic.name if q.topic else '-'}: " + " | ".join(q.lines()))
    print("Questions written:")
    for q, text in asked.written:
        print(f"  [{q.source}] {text}")
    print("Questions rejected:")
    for q, text, reason in asked.rejected:
        print(f"  [{q.source if q else '-'}] {text!r} ({reason})")
    for close in (getattr(gateway, n, None) for n in ("aclose", "close")):
        if close is not None:
            await close()
            break


if __name__ == "__main__":
    asyncio.run(main())
