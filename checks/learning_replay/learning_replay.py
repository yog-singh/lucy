"""Replay the real episode log through the learning pipeline and score it against a gold set.

usage (from the repo root):
    uv run python checks/learning_replay/learning_replay.py sample [--count 50] [--force]
    uv run python checks/learning_replay/learning_replay.py replay [--config lucy.toml]
        [--label NAME] [--limit N] [--gold PATH] [--maintenance] [--turn-clock]
    uv run python checks/learning_replay/learning_replay.py compare A.json B.json

`sample` reads `data/lucy.db` (read-only) and writes a labelling file,
`data/checks/learning_replay/gold.toml`. `replay` copies the database to
`data/checks/learning_replay/LABEL/`, clears the derived graph on the copy as
`lucy memory rebuild` does, removes the turns labelled `test`, re-extracts every
turn with the project's `Extractor` (the same wiring as the app's extraction job,
including the conversation gap of the config and so the observation pass of ADR
0030) and writes `LABEL/report.json`, with the observations counted by type,
the topics with the most observations, and the focus periods (current and
lapsed) and interests the rule finds as of today. The real database is never written.
See checks/README.md, section `learning_replay`, and ADR 0030 section 9.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sqlite3
import statistics
import sys
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, isolated_settings, out_dir  # noqa: E402
from replay_gold import Candidate, load_gold, render_gold, score, spread_sample  # noqa: E402

NAME = "learning_replay"
REAL_DB = REPO / "data" / "lucy.db"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}
TURN_TIMEOUT = 900.0


# --- Reading the log (read-only) ---------------------------------------------------------


def connect_ro(path: Path) -> sqlite3.Connection:
    """A read-only connection: SQLite refuses every write through it."""
    if not path.exists():
        raise SystemExit(f"no database at {path}")
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(value)


def owner_turns(conn: sqlite3.Connection) -> list[Candidate]:
    """Every turn the owner spoke in, oldest first, with Lucy's reply and the message before.

    Skipped: turns whose `turn_with` record says "guest", and empty messages.
    """
    guests = {
        row[0]
        for row in conn.execute(
            "SELECT turn_id FROM episodes WHERE type = 'turn_with'"
            " AND json_extract(payload, '$.role') = 'guest'"
        )
    }
    replies: dict[str, list[str]] = {}
    for turn_id, text in conn.execute(
        "SELECT turn_id, json_extract(payload, '$.text') FROM episodes"
        " WHERE type = 'assistant_message' AND turn_id IS NOT NULL ORDER BY id"
    ):
        if text and text.strip():
            replies.setdefault(turn_id, []).append(text)
    out: list[Candidate] = []
    previous, previous_ts = "", None
    for turn_id, ts, text in conn.execute(
        "SELECT turn_id, ts, json_extract(payload, '$.text') FROM episodes"
        " WHERE type = 'user_message' ORDER BY id"
    ):
        text = text or ""
        when = _ts(ts)
        if turn_id and turn_id not in guests and text.strip():
            out.append(
                Candidate(
                    turn_id=turn_id,
                    ts=when,
                    text=text,
                    reply=" ".join(replies.get(turn_id, [])),
                    previous=previous,
                    previous_ts=previous_ts,
                )
            )
        if text.strip():
            previous, previous_ts = text, when
    return out


def cmd_sample(args: argparse.Namespace) -> int:
    gold = Path(args.gold) if args.gold else out_dir(NAME, args.out) / "gold.toml"
    if gold.exists() and not args.force:
        print(f"{gold} exists; pass --force to overwrite it (your labels would be lost)")
        return 1
    db = Path(args.db)
    conn = connect_ro(db)
    try:
        turns = owner_turns(conn)
    finally:
        conn.close()
    chosen = spread_sample(turns, args.count)
    gold.parent.mkdir(parents=True, exist_ok=True)
    gold.write_text(render_gold(chosen, source=db.name, total=len(turns)), encoding="utf-8")
    first, last = chosen[0].ts.date(), chosen[-1].ts.date()
    print(f"wrote {len(chosen)} of {len(turns)} owner turns ({first} to {last}) to {gold}")
    return 0


# --- Replay -------------------------------------------------------------------------------


def _hosted(config) -> str | None:  # config: lucy.core.config.AdapterConfig
    """Why an LLM role's adapter is not local, or None when it runs on this machine."""
    base_url = config.options.get("base_url")
    if config.adapter == "ollama" and base_url is None:
        return None
    if config.adapter in ("ollama", "openai_compat") and base_url:
        if urlparse(base_url).hostname in LOCAL_HOSTS:
            return None
        return f"{config.adapter} at {base_url}"
    return f"adapter {config.adapter!r}"


def local_roles(settings, roles: list[str], allow_hosted: bool):
    """`settings.llm` cut down to `roles`, refusing roles served by a hosted model."""
    from lucy.core.config import LLMSettings

    kept = {}
    for role in roles:
        config = settings.llm.roles.get(role)
        if config is None:
            raise SystemExit(f"the config has no {role!r} LLM role")
        reason = _hosted(config)
        if reason and not allow_hosted:
            raise SystemExit(
                f"the {role!r} role uses {reason}, which would send personal text off this"
                " machine; use a config with a local model (or pass --allow-hosted)"
            )
        # fallback and after_tool only route foreground streams; learning never uses them.
        kept[role] = config.model_copy(update={"fallback": None, "after_tool": None})
    # The settings require a chat role; learning never uses it, so it is the
    # extraction model (the same config, so the gateway shares one adapter).
    kept.setdefault("chat", kept[roles[0]])
    return LLMSettings(roles=kept)


def copy_database(source: Path, dest_dir: Path) -> Path:
    """A consistent copy of `source` (read through a read-only connection) in `dest_dir`."""
    import shutil

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True)
    dest = dest_dir / "lucy.db"
    src = connect_ro(source)
    try:
        out = sqlite3.connect(dest)
        with out:
            src.backup(out)
        out.close()
    finally:
        src.close()
    return dest


def remove_turns(db: Path, turn_ids: set[str]) -> int:
    """Delete every episode of `turn_ids` from the copy `db`; returns how many."""
    if not turn_ids:
        return 0
    conn = sqlite3.connect(db)
    try:
        with conn:
            marks = ",".join("?" * len(turn_ids))
            ids = list(turn_ids)
            conn.execute(
                "DELETE FROM statement_sources WHERE episode_id IN"
                f" (SELECT id FROM episodes WHERE turn_id IN ({marks}))",
                ids,
            )
            removed = conn.execute(f"DELETE FROM episodes WHERE turn_id IN ({marks})", ids)
            return removed.rowcount
    finally:
        conn.close()


def turn_episode_ids(db: Path) -> dict[int, str]:
    conn = sqlite3.connect(db)
    try:
        return {
            eid: tid
            for eid, tid in conn.execute(
                "SELECT id, turn_id FROM episodes WHERE turn_id IS NOT NULL"
            )
        }
    finally:
        conn.close()


class Clock:
    """Wall-clock time, or a fixed time while a turn is replayed (`--turn-clock`)."""

    def __init__(self) -> None:
        self.at: datetime | None = None

    def __call__(self) -> datetime:
        return self.at or datetime.now(UTC)


def _cut(text: str, limit: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


async def extract_all(extractor, limit: int | None, clock: Clock, turn_clock: bool) -> dict:
    """Extract ready turns oldest first, like the extraction job, timing each one."""
    from lucy.app import TRANSIENT_JOB_ERRORS
    from lucy.core.events import UserMessage

    seconds: list[float] = []
    rows: list[dict] = []
    skipped: Counter[str] = Counter()
    failures = 0
    passes = dict(conversations=0, calls=0, seconds=0.0, dropped=0, links=0, failures=0)
    aborted = None
    user_turns = 0
    while True:
        ready = await extractor.ready_turns(1)
        if not ready:
            break
        turn = ready[0]
        users = [r for r in turn if isinstance(r.event, UserMessage)]
        if users and limit is not None and user_turns >= limit:
            break
        if users:
            user_turns += 1
        clock.at = users[0].event.ts if (turn_clock and users) else None
        turn_id = turn[0].event.turn_id
        started = time.perf_counter()
        try:
            # The observation pass for the turn's conversation, as the job runs it.
            seen = await asyncio.wait_for(extractor.observe(turn), TURN_TIMEOUT)
        except TRANSIENT_JOB_ERRORS as exc:
            print(f"  stopped at turn {turn_id}: {type(exc).__name__}: {exc}")
            aborted = f"{type(exc).__name__}: {exc}"
            break
        except Exception as exc:  # noqa: BLE001 - the job skips a failing pass too
            passes["failures"] += 1
            print(f"  observations for turn {turn_id} FAILED: {type(exc).__name__}: {exc}")
            await extractor.skip_observing(turn)
            seen = None
        if seen is not None:
            passes["conversations"] += 1
            passes["calls"] += seen.calls
            passes["seconds"] += time.perf_counter() - started
            passes["dropped"] += len(seen.dropped)
            passes["links"] += seen.links
            notes = "; ".join(_cut(o.note, 50) for o in seen.stored[:4]) or "-"
            print(f"  conversation of {seen.turns} turn(s): {len(seen.stored)} observed: {notes}")
        started = time.perf_counter()
        try:
            report = await asyncio.wait_for(extractor.extract_turn(turn), TURN_TIMEOUT)
        except TRANSIENT_JOB_ERRORS as exc:
            # A server outage says nothing about the turn: stop, as the job would retry.
            print(f"  stopped at turn {turn_id}: {type(exc).__name__}: {exc}")
            aborted = f"{type(exc).__name__}: {exc}"
            break
        except Exception as exc:  # noqa: BLE001 - the job skips a failing turn too
            failures += 1
            print(f"  turn {turn_id} FAILED: {type(exc).__name__}: {exc}")
            await extractor.skip_turn(turn, f"replay failure: {exc}")
            rows.append(dict(turn_id=turn_id, error=str(exc)))
            continue
        finally:
            clock.at = None
        elapsed = time.perf_counter() - started
        if report.skipped:
            skipped[report.skipped] += 1
            continue
        seconds.append(elapsed)
        stored = [
            dict(text=r.statement.text, outcome=r.outcome.value)
            for r in report.results
            if r.statement is not None
        ]
        rows.append(
            dict(
                turn_id=turn_id,
                seconds=round(elapsed, 2),
                user=users[0].event.text if users else "",
                candidates=len(report.extraction.statements) if report.extraction else 0,
                stored=stored,
                outcomes=dict(Counter(r.outcome.value for r in report.results)),
                dropped=[(d.candidate.text, d.reason) for d in report.dropped],
                renamed_user=report.renamed_user,
            )
        )
        marks = ", ".join(f"{s['outcome']} {s['text']!r}" for s in stored) or "-"
        print(f"  {user_turns:4d} {elapsed:5.1f}s  {_cut(rows[-1]['user'], 60)!r} -> {marks}")
    return dict(
        user_turns=user_turns,
        seconds=seconds,
        rows=rows,
        skipped=dict(skipped),
        failures=failures,
        aborted=aborted,
        passes=passes,
    )


async def run_maintenance(settings) -> None:
    """`lucy memory work --maintenance` on the copy (profile, summaries, merges, reflection)."""
    from lucy.app import LucyApp
    from lucy.clients import memory_cli

    async with LucyApp(
        settings, background=False, tool_builder=lambda s: [], provider_builder=lambda s: []
    ) as app:
        await memory_cli.work(app, sys.stdout, maintenance=True)


async def replay(args: argparse.Namespace) -> int:
    from lucy.app import BUILTIN_ADAPTER_MODULES
    from lucy.core import registry
    from lucy.core.gateway import LLMGateway
    from lucy.memory.extraction import Extractor
    from lucy.memory.graph_store import SQLiteGraphStore
    from lucy.memory.reconcile import Reconciler

    if args.maintenance and args.limit is not None:
        raise SystemExit("--maintenance runs on the whole log; it cannot be combined with --limit")
    logging.basicConfig(level=logging.WARNING)
    base = out_dir(NAME, args.out)
    gold_path = Path(args.gold) if args.gold else base / "gold.toml"
    gold = load_gold(gold_path) if gold_path.exists() else []
    labelled = [t for t in gold if t.labelled]
    tests = {t.id for t in gold if t.test}

    settings = isolated_settings(args.config, base / args.label / "lucy.db")
    roles = ["extraction", "summary"] if args.maintenance else ["extraction"]
    llm_settings = local_roles(settings, roles, args.allow_hosted)
    if settings.embedder is None:
        raise SystemExit(f"{args.config} has no [embedder]")
    model = settings.llm.roles["extraction"].options.get("model")

    if (base / args.label).resolve() in gold_path.resolve().parents:
        raise SystemExit(f"keep the gold file out of {base / args.label}: a replay replaces it")
    db = copy_database(Path(args.db), base / args.label)
    print(f"copied {args.db} to {db}")
    removed = remove_turns(db, tests)
    print(
        f"gold: {gold_path if gold else 'none'} ({len(labelled)} labelled,"
        f" {len(tests)} test turns, {removed} of their episodes removed from the copy)"
    )

    registry.load_adapters(BUILTIN_ADAPTER_MODULES)
    gateway = LLMGateway.from_settings(llm_settings)
    embedder = registry.create("embedder", settings.embedder.adapter, **settings.embedder.options)
    clock = Clock()
    graph = SQLiteGraphStore(db, embedder, clock=clock)
    started = time.perf_counter()
    try:
        reset = await graph.reset_graph()  # what `lucy memory rebuild` does
        print(
            f"cleared {reset.statements_deleted} statements and {reset.entities_deleted}"
            f" entities; {reset.episodes_reset} episodes to re-extract with {model}"
        )
        # The same wiring as LucyApp._build_handlers for the extraction job.
        reconciler = Reconciler(graph, gateway, role="extraction", clock=clock)
        gap = timedelta(minutes=settings.learning.conversation_gap_minutes)
        extractor = Extractor(
            graph, gateway, clock=clock, reconciler=reconciler, conversation_gap=gap
        )
        run = await extract_all(extractor, args.limit, clock, args.turn_clock)
    finally:
        extraction_seconds = time.perf_counter() - started
        await graph.close()
        for llm in {id(gateway.for_role(r)): gateway.for_role(r) for r in gateway.roles()}.values():
            await llm.aclose()
    if args.maintenance:
        print("maintenance (lucy memory work --maintenance) on the copy:")
        await run_maintenance(settings)

    from lucy.memory.focus import sync_focus

    graph = SQLiteGraphStore(db, embedder, clock=clock)
    try:
        # Focus and interest as of today (the job does this after each pass and daily).
        synced = await sync_focus(graph, now=datetime.now(UTC))
        statements = await graph.list_statements(current_only=False)
        entities = await graph.list_entities()
        observed = await graph.list_observations()
    finally:
        await graph.close()
        await embedder.aclose()

    episode_turn = turn_episode_ids(db)
    by_turn: dict[str, list[dict]] = {}
    for s in statements:
        item = dict(text=s.text, kind=s.kind.value, origin=s.origin.value)
        for turn_id in {episode_turn[e] for e in s.sources if e in episode_turn}:
            by_turn.setdefault(turn_id, []).append(item)
    replayed = {r["turn_id"] for r in run["rows"]}
    if args.limit is None:  # every turn was processed, including skipped ones
        replayed |= set(episode_turn.values())
    scored = score(gold, by_turn, replayed) if labelled else None

    seconds = run["seconds"]
    report = dict(
        label=args.label,
        config=str(args.config),
        model=model,
        date=datetime.now(UTC).isoformat(timespec="seconds"),
        limit=args.limit,
        maintenance=args.maintenance,
        turn_clock=args.turn_clock,
        turns=dict(
            user_turns=run["user_turns"],
            extracted=len(seconds),
            skipped=run["skipped"],
            failures=run["failures"],
            aborted=run["aborted"],
            test_episodes_removed=removed,
        ),
        timing=dict(
            total_s=round(extraction_seconds, 1),
            per_turn_mean=round(statistics.mean(seconds), 2) if seconds else None,
            per_turn_median=round(statistics.median(seconds), 2) if seconds else None,
            per_turn_max=round(max(seconds), 2) if seconds else None,
        ),
        statements=dict(
            total=len(statements),
            current=sum(s.invalid_at is None for s in statements),
            by_kind=dict(Counter(s.kind.value for s in statements)),
            by_origin=dict(Counter(s.origin.value for s in statements)),
        ),
        entities=dict(total=len(entities), by_type=dict(Counter(e.type for e in entities))),
        dropped=sum(len(r.get("dropped", [])) for r in run["rows"]),
        observations=observation_summary(observed, entities, run["passes"]),
        focus=focus_summary(synced, entities),
        gold=scored,
        rows=run["rows"],
    )
    path = base / args.label / "report.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    print_report(report)
    print(f"\nreport written to {path}")
    return 0


def observation_summary(observed, entities, passes: dict, top: int = 25) -> dict:
    """Observations by type, and the topics with the most observations."""
    names = {e.id: e for e in entities}
    by_topic: dict[int, list] = {}
    for o in observed:
        if o.topic_id is not None:
            by_topic.setdefault(o.topic_id, []).append(o)
    topics = []
    for topic_id, items in sorted(by_topic.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        entity = names.get(topic_id)
        topics.append(
            dict(
                name=entity.name if entity else f"#{topic_id}",
                type=entity.type if entity else "?",
                observations=len(items),
                turns=len({o.turn_id for o in items}),
                conversations=len({o.conversation_start for o in items}),
                by_type=dict(Counter(o.type.value for o in items)),
            )
        )
    return dict(
        total=len(observed),
        by_type=dict(Counter(o.type.value for o in observed)),
        without_topic=sum(o.topic_id is None for o in observed),
        topic_entities=len(by_topic),
        passes=passes,
        topics=topics[:top],
        notes=[
            dict(
                turn_id=o.turn_id,
                type=o.type.value,
                topic=names[o.topic_id].name if o.topic_id in names else None,
                note=o.note,
            )
            for o in observed
        ],
    )


def focus_summary(synced, entities) -> dict:
    """Focus periods (current and lapsed) and interests per topic, with the counts
    behind them. A replay runs long after most of the log, so most periods have
    lapsed by now: they are what shows whether the rule fires on real data."""
    names = {e.id: e.name for e in entities}

    def day(value) -> str | None:
        return None if value is None else value.isoformat(timespec="minutes")

    topics = []
    for topic_id, state in sorted(synced.states.items()):
        if not state.periods:
            continue
        interest = state.interest
        topics.append(
            dict(
                topic=names.get(topic_id, f"#{topic_id}"),
                observations=state.observations,
                periods=[
                    dict(
                        start=day(p.start),
                        end=day(p.end) or "current",
                        observations=len(p.observations),
                        turns=p.turns,
                        conversations=p.conversations,
                        weeks=len(p.weeks),
                    )
                    for p in state.periods
                ],
                interest=None
                if interest is None
                else dict(
                    start=day(interest.start),
                    reason=interest.reason,
                    weeks=interest.weeks,
                    periods=interest.periods,
                    observations=len(interest.observations),
                ),
            )
        )
    periods = [p for t in topics for p in t["periods"]]
    return dict(
        topics_counted=len(synced.states),
        periods=len(periods),
        current=sum(p["end"] == "current" for p in periods),
        interests=sum(t["interest"] is not None for t in topics),
        topics=topics,
    )


def print_report(report: dict) -> None:
    t, timing, st, en = report["turns"], report["timing"], report["statements"], report["entities"]
    print(f"\n== {report['label']}: {report['model']}")
    print(
        f"turns: {t['user_turns']} user turns, {t['extracted']} extracted,"
        f" skipped {t['skipped'] or 0}, {t['failures']} failed"
    )
    print(
        f"time: {timing['total_s']} s; per turn mean {timing['per_turn_mean']} s,"
        f" median {timing['per_turn_median']} s, max {timing['per_turn_max']} s"
    )
    print(
        f"statements: {st['total']} ({st['current']} current); by kind {st['by_kind']};"
        f" by origin {st['by_origin']}; {report['dropped']} candidates dropped"
    )
    print(f"entities: {en['total']}; by type {en['by_type']}")
    ob = report.get("observations")
    if ob:
        p = ob["passes"]
        print(
            f"observations: {ob['total']}; by type {ob['by_type']}; {p['conversations']}"
            f" conversation pass(es), {p['calls']} call(s), {round(p['seconds'], 1)} s,"
            f" {p['dropped']} dropped, {p['links']} broader-topic link(s),"
            f" {p['failures']} failed; {ob['without_topic']} without a topic"
        )
        print("top topics (observations, turns, conversations):")
        for t in ob["topics"]:
            print(
                f"  {t['name']} ({t['type']}): {t['observations']}, {t['turns']},"
                f" {t['conversations']}  {t['by_type']}"
            )
    fo = report.get("focus")
    if fo:
        print(
            f"focus: {fo['periods']} period(s) ({fo['current']} current) over"
            f" {len(fo['topics'])} topic(s) of {fo['topics_counted']} counted;"
            f" {fo['interests']} interest(s)"
        )
        for topic in fo["topics"]:
            interest = topic["interest"]
            extra = (
                f"; INTEREST from {interest['start']} ({interest['reason']},"
                f" {interest['weeks']} weeks, {interest['periods']} periods)"
                if interest
                else ""
            )
            print(f"  {topic['topic']}: {topic['observations']} counting observation(s){extra}")
            for p in topic["periods"]:
                print(
                    f"      {p['start']} to {p['end']}: {p['observations']} obs,"
                    f" {p['turns']} turns, {p['conversations']} conversations, {p['weeks']} weeks"
                )
    if t.get("aborted"):
        print(f"STOPPED EARLY: {t['aborted']} (the totals cover only the turns before it)")
    gold = report.get("gold")
    if not gold:
        print("gold: no labelled turns, nothing scored")
        return
    print("\ngold turns:")
    for row in gold["rows"]:
        if row.get("nothing"):
            flag = "ok" if not row["statements"] else "SPURIOUS"
            print(f"  {row['when']} nothing: {flag}")
            for s in row["statements"]:
                print(f"      stored {s['text']!r} [{s['kind']}/{s['origin']}]")
            continue
        print(f"  {row['when']}")
        for item in row["items"]:
            if item["found"] is None:
                print(f"      MISSED {item['expect']}")
            else:
                kind = f" (kind {item['kind_wrong']})" if item.get("kind_wrong") else ""
                print(f"      ok {item['found']!r}{kind}")
        for text in row["extra"]:
            print(f"      extra {text!r}")
    print("TOTALS", json.dumps(gold["totals"]))


def cmd_compare(args: argparse.Namespace) -> int:
    reports = [json.loads(Path(p).read_text()) for p in (args.a, args.b)]

    def flat(r: dict) -> dict:
        out = {"model": r["model"], "extracted turns": r["turns"]["extracted"]}
        out["s/turn mean"] = r["timing"]["per_turn_mean"]
        out["statements"] = r["statements"]["total"]
        out["current"] = r["statements"]["current"]
        for kind, n in sorted(r["statements"]["by_kind"].items()):
            out[f"  {kind}"] = n
        for origin, n in sorted(r["statements"]["by_origin"].items()):
            out[f"  {origin}"] = n
        out["entities"] = r["entities"]["total"]
        out["dropped"] = r["dropped"]
        for key, n in ((r.get("gold") or {}).get("totals") or {}).items():
            out[f"gold {key}"] = n
        return out

    a, b = (flat(r) for r in reports)
    keys = list(dict.fromkeys([*a, *b]))
    print(f"{'':24s} {reports[0]['label']:>20s} {reports[1]['label']:>20s}")
    for key in keys:
        print(f"{key:24s} {str(a.get(key, '-')):>20s} {str(b.get(key, '-')):>20s}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=str(REAL_DB), help="the log to read (only read)")
    common.add_argument("--out", help="output directory (default: data/checks/learning_replay/)")
    common.add_argument("--gold", help="the gold file (default: OUT/gold.toml)")

    s = sub.add_parser("sample", parents=[common], help="write a labelling file")
    s.add_argument("--count", type=int, default=50)
    s.add_argument("--force", action="store_true", help="overwrite an existing gold file")

    r = sub.add_parser("replay", parents=[common], help="re-extract a copy and score it")
    r.add_argument("--config", default=str(REPO / "lucy.toml"))
    r.add_argument("--label", default="run")
    r.add_argument("--limit", type=int, help="only the first N user turns (smoke run)")
    r.add_argument(
        "--maintenance",
        action="store_true",
        help="afterwards run the profile, summary and other maintenance jobs (summary role)",
    )
    r.add_argument(
        "--turn-clock",
        action="store_true",
        help="give extraction each turn's own time as 'today' (as live), not the wall clock",
    )
    r.add_argument("--allow-hosted", action="store_true", help="allow a hosted learning model")

    c = sub.add_parser("compare", help="two runs' totals side by side")
    c.add_argument("a")
    c.add_argument("b")

    args = ap.parse_args(argv)
    if args.command == "sample":
        return cmd_sample(args)
    if args.command == "compare":
        return cmd_compare(args)
    return asyncio.run(replay(args))


if __name__ == "__main__":
    sys.exit(main())
