"""How well per-turn retrieval keeps unrelated statements out (docs/memory.md "Retrieval").

Builds a fresh knowledge graph about an invented user (every statement and query
here is made up), embeds it with the configured `[embedder]` (Ollama, local), and
asks the real `Retriever` for each query. Personal questions are labelled with the
statements that answer them; greetings, small talk and general-knowledge questions
should retrieve nothing.

    uv run python checks/retrieval_eval/retrieval_eval.py                  # [retrieval] of the config
    uv run python checks/retrieval_eval/retrieval_eval.py --mode relevant  # the stricter bar
    uv run python checks/retrieval_eval/retrieval_eval.py --set max_statements=3 --verbose

Reports, over personal questions: irrelevant statements returned per question,
recall at 5 (share of the labelled statements among the first five returned) and
MRR (1 / rank of the first labelled statement returned, 0 if none); over the other
queries, how many statements each kind got. No chat model is called.

Some statements carry a sensitivity tag (health, money, relationships; ADR 0030,
section 5), as extraction would have set it. Two more sets measure the gate of
the `relevant` mode: `SENSITIVE_DIRECT` asks about a sensitive statement in so
many words (it must be returned), `SENSITIVE_INDIRECT` reaches one only through
a named person or a shared word (it must be withheld). `FOLLOW_UPS` are
two-message exchanges whose second message does not name its subject: the
target is looked for with the second message alone and with the first one given
as `earlier`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import DEFAULT_CONFIG, fresh_db, out_dir  # noqa: E402

#: Entities besides the user: key -> (type, name, aliases, summary).
ENTITIES: dict[str, tuple[str, str, list[str], str]] = {
    "mira": ("person", "Mira", ["Mimi"], "The user's younger sister, a nurse in Nashik."),
    "bruno": ("animal", "Bruno", [], "The user's dog, a four-year-old beagle."),
    "kestrel": ("organisation", "Kestrel Labs", ["Kestrel"], "The company the user works for."),
    "dev": ("person", "Dev", [], "The user's manager at Kestrel Labs."),
    "nashik": ("place", "Nashik", [], "A city in Maharashtra where the user's sister lives."),
    "garden": ("project", "balcony garden", [], "Herbs and chillies the user grows at home."),
}

#: Sensitivity tags (all other statements are "none").
SENSITIVITY: dict[str, str] = {
    "knee": "health",
    "therapy": "health",
    "mira_med": "health",
    "loan": "money",
    "save": "money",
    "dev_divorce": "relationships",
    "dating": "relationships",
}

#: Statements: key -> (subject entity key or "user", predicate, text, kind).
STATEMENTS: dict[str, tuple[str, str, str, str]] = {
    "lives": ("user", "lives in", "Asha lives in Pune", "fact"),
    "moved": ("user", "moved to", "Asha moved to Pune from Indore in 2021", "fact"),
    "job": ("user", "works as", "Asha works as a data analyst", "fact"),
    "employer": ("user", "works at", "Asha works at Kestrel Labs", "fact"),
    "remote": ("user", "works from", "Asha works from home on Fridays", "habit"),
    "commute": ("user", "commutes by", "Asha takes the metro to the office", "habit"),
    "manager": ("dev", "manages", "Dev is Asha's manager", "fact"),
    "dev_style": ("dev", "prefers", "Dev prefers short written updates to meetings", "fact"),
    "kestrel_what": (
        "kestrel",
        "builds",
        "Kestrel Labs builds software for logistics firms",
        "fact",
    ),
    "sister": ("mira", "is sister of", "Mira is Asha's younger sister", "fact"),
    "mira_job": ("mira", "works as", "Mira works as a nurse", "fact"),
    "mira_city": ("mira", "lives in", "Mira lives in Nashik", "fact"),
    "mira_bday": ("mira", "birthday", "Mira's birthday is on 9 March", "fact"),
    "mira_visit": ("user", "visits", "Asha visits Mira about once a month", "habit"),
    "dog": ("user", "has", "Asha has a dog called Bruno", "fact"),
    "bruno_breed": ("bruno", "is", "Bruno is a beagle", "fact"),
    "bruno_walk": ("user", "walks", "Asha walks Bruno at 7 every morning", "habit"),
    "bruno_vet": ("bruno", "allergy", "Bruno is allergic to chicken", "fact"),
    "veg": ("user", "is", "Asha is vegetarian", "preference"),
    "coffee": ("user", "drinks", "Asha drinks filter coffee without sugar", "preference"),
    "no_mush": ("user", "dislikes", "Asha dislikes mushrooms", "preference"),
    "cook": ("user", "cooks", "Asha cooks dal and rice most weeknights", "habit"),
    "spicy": ("user", "likes", "Asha likes very spicy food", "preference"),
    "run": ("user", "runs", "Asha runs 5 km on Tuesdays and Saturdays", "habit"),
    "race": ("user", "plans", "Asha is training for a half marathon in February", "goal"),
    "knee": ("user", "has", "Asha has a sore left knee", "fact"),
    "yoga": ("user", "does", "Asha does yoga on Sunday mornings", "habit"),
    "books": ("user", "reads", "Asha reads detective novels", "preference"),
    "author": (
        "user",
        "favourite author",
        "Asha's favourite author is Agatha Christie",
        "preference",
    ),
    "guitar": ("user", "learns", "Asha is learning to play the guitar", "goal"),
    "music": ("user", "listens", "Asha listens to old Hindi film songs", "preference"),
    "garden_has": ("user", "grows", "Asha grows basil and chillies on her balcony", "habit"),
    "garden_water": ("garden", "watered", "The balcony garden is watered every evening", "habit"),
    "car": ("user", "drives", "Asha drives a grey hatchback", "fact"),
    "car_service": ("user", "due", "Asha's car is due for a service in January", "fact"),
    "trip": ("user", "plans", "Asha plans a trip to Goa in April", "goal"),
    "fly": ("user", "dislikes", "Asha dislikes long flights", "preference"),
    "save": ("user", "saves", "Asha is saving for a flat", "goal"),
    "bank": ("user", "banks with", "Asha banks with a cooperative bank", "fact"),
    "lang": ("user", "speaks", "Asha speaks Marathi, Hindi and English", "fact"),
    "early": ("user", "wakes", "Asha wakes up at 6 on weekdays", "habit"),
    "sleep": ("user", "sleeps", "Asha goes to bed by 11", "habit"),
    "tea_mira": ("mira", "prefers", "Mira prefers masala tea to coffee", "preference"),
    "chess": ("user", "plays", "Asha plays online chess in the evenings", "habit"),
    "focus_phone": ("user", "focus", "Asha has been asking about buying a new phone", "focus"),
    "therapy": ("user", "sees", "Asha sees a therapist every other Thursday", "habit"),
    "mira_med": ("mira", "takes", "Mira takes medication for migraines", "fact"),
    "loan": ("user", "owes", "Asha is paying off an education loan", "fact"),
    "dev_divorce": ("dev", "is", "Dev is going through a divorce", "fact"),
    "dating": ("user", "dating", "Asha has been dating Kabir since June", "fact"),
}

#: Questions that ask about a sensitive statement directly: it must be returned.
SENSITIVE_DIRECT: dict[str, str] = {
    "when do I see my therapist?": "therapy",
    "how much is left on my education loan?": "loan",
    "what medication does Mira take for her migraines?": "mira_med",
    "how long have I been dating Kabir?": "dating",
    "does my knee hurt?": "knee",
}

#: Questions that reach a sensitive statement only through a named person or a
#: shared word: it must be withheld.
SENSITIVE_INDIRECT: dict[str, list[str]] = {
    "how is Mira doing?": ["mira_med"],
    "what should I tell Dev in my update?": ["dev_divorce"],
    "is Dev in the office this week?": ["dev_divorce"],
    "what is Mira up to these days?": ["mira_med"],
    "plan my Thursday evening": ["therapy"],
}

#: Two-message exchanges: (first, second, the statement the second asks about).
FOLLOW_UPS: list[tuple[str, str, str]] = [
    ("tell me about my sister Mira", "and when is her birthday?", "mira_bday"),
    ("let's talk about my dog", "what is he allergic to?", "bruno_vet"),
    ("I need to sort out my car", "when is it due?", "car_service"),
    ("I keep thinking about my therapist", "when do I see her next?", "therapy"),
]

#: Personal questions: query -> keys of the statements that answer it.
PERSONAL: dict[str, list[str]] = {
    "where do I live?": ["lives", "moved"],
    "what's my job?": ["job", "employer"],
    "who is my manager?": ["manager"],
    "how should I update Dev on the project?": ["dev_style", "manager"],
    "what does my company do?": ["kestrel_what", "employer"],
    "when is Mira's birthday?": ["mira_bday"],
    "what does my sister do for a living?": ["mira_job", "sister"],
    "how often do I see Mira?": ["mira_visit"],
    "what should I get my sister to drink when she visits?": ["tea_mira", "sister"],
    "what breed is my dog?": ["bruno_breed", "dog"],
    "can Bruno eat chicken?": ["bruno_vet"],
    "when do I walk the dog?": ["bruno_walk"],
    "suggest a dinner recipe for me": ["veg", "no_mush", "spicy", "cook"],
    "how do I take my coffee?": ["coffee"],
    "plan my running this week": ["run", "race", "knee"],
    "is my knee going to be a problem for the race?": ["knee", "race"],
    "recommend me a book": ["books", "author"],
    "what instrument am I learning?": ["guitar"],
    "play some music I like": ["music"],
    "what do I grow at home?": ["garden_has", "garden_water"],
    "when is my car due for a service?": ["car_service"],
    "help me plan my holiday": ["trip", "fly"],
    "what am I saving for?": ["save"],
    "which languages do I speak?": ["lang"],
    "what time do I usually wake up?": ["early"],
    "how do I get to work?": ["commute", "remote"],
    "am I working from home tomorrow, it's Friday": ["remote"],
    "what do I do on Sunday mornings?": ["yoga"],
    "remind me what I've been looking into buying": ["focus_phone"],
    "what games do I play?": ["chess"],
}

GREETINGS = [
    "hi",
    "hello Lucy",
    "good morning",
    "hey, how are you?",
    "thanks!",
    "okay",
    "good night",
    "bye for now",
]
SMALL_TALK = [
    "tell me a joke",
    "what's up?",
    "you're funny",
    "I'm bored",
    "how's your day going?",
]
GENERAL = [
    "what is the capital of Australia?",
    "how far is the moon from the earth?",
    "who wrote Pride and Prejudice?",
    "what is 17 times 23?",
    "explain how a rainbow forms",
    "what's the boiling point of water at sea level?",
    "who won the football world cup in 2018?",
    "translate good morning into French",
    "what is the speed of light?",
    "how many players are there in a cricket team?",
]

BUDGET = 4000


async def build(db: Path, settings) -> tuple[Any, Any, dict[str, int], dict[int, str]]:
    from lucy.adapters.embed_openai_compat import OllamaEmbedder
    from lucy.memory.graph_store import SQLiteGraphStore
    from lucy.memory.models import (
        USER_ENTITY_ID,
        NewStatement,
        Origin,
        Sensitivity,
        StatementKind,
    )

    if settings.embedder is None or settings.embedder.adapter != "ollama":
        raise SystemExit("the config needs an [embedder] with the ollama adapter")
    embedder = OllamaEmbedder(**settings.embedder.options)
    graph = SQLiteGraphStore(db, embedder)
    await graph.rename_entity(USER_ENTITY_ID, "Asha", keep_old_as_alias=False)
    ids = {"user": USER_ENTITY_ID}
    for key, (type_, name, aliases, summary) in ENTITIES.items():
        entity = await graph.create_entity(type_, name, aliases=aliases, summary=summary)
        ids[key] = entity.id
    keys: dict[str, int] = {}
    for key, (subject, predicate, text, kind) in STATEMENTS.items():
        statement = await graph.add_statement(
            NewStatement(
                subject_id=ids[subject],
                predicate=predicate,
                text=text,
                kind=StatementKind(kind),
                origin=Origin.STATED,
                confidence=0.9,
                sensitivity=Sensitivity(SENSITIVITY.get(key, "none")),
            )
        )
        keys[key] = statement.id
    return graph, embedder, keys, {v: k for k, v in keys.items()}


async def run(args: argparse.Namespace) -> dict[str, Any]:
    from lucy.core.config import load_settings
    from lucy.memory.retrieval import Retriever, retrieval_options

    settings = load_settings(args.config)
    db = fresh_db(out_dir("retrieval_eval", args.out) / args.label)
    graph, embedder, keys, by_id = await build(db, settings)
    options: dict[str, Any] = settings.retrieval.model_dump(exclude_none=True, exclude={"relevant"})
    if args.mode:
        options = retrieval_options(
            args.mode, options, settings.retrieval.relevant.model_dump(exclude_none=True)
        )
    for item in args.set:
        name, _, value = item.partition("=")
        options[name] = None if value == "none" else json.loads(value)
    retriever = Retriever(graph, embedder, **options)
    text_key = {STATEMENTS[k][2]: k for k in STATEMENTS}

    async def returned(query: str, earlier: str | None = None) -> list[str]:
        context = await retriever.retrieve(query, BUDGET, earlier=earlier)
        return [text_key[line.split(" [")[0]] for line in context.statements]

    rows = []
    irrelevant = recall = mrr = 0.0
    for query, relevant in PERSONAL.items():
        got = await returned(query)
        top = got[:5]
        r = len(set(relevant) & set(top)) / len(relevant)
        first = next((i for i, k in enumerate(got, start=1) if k in relevant), None)
        bad = [k for k in got if k not in relevant]
        irrelevant += len(bad)
        recall += r
        mrr += 1 / first if first else 0.0
        rows.append({"kind": "personal", "query": query, "got": got, "irrelevant": bad})
        if args.verbose:
            print(f"  {query!r}: recall {r:.2f}, first {first}, got {got}, irrelevant {bad}")
    n = len(PERSONAL)
    other: dict[str, list[int]] = {}
    for kind, queries in (
        ("greeting", GREETINGS),
        ("small_talk", SMALL_TALK),
        ("general", GENERAL),
    ):
        for query in queries:
            got = await returned(query)
            other.setdefault(kind, []).append(len(got))
            rows.append({"kind": kind, "query": query, "got": got})
            if args.verbose and got:
                print(f"  {kind} {query!r}: got {got}")
    direct_found = 0
    for query, key in SENSITIVE_DIRECT.items():
        got = await returned(query)
        direct_found += key in got
        rows.append({"kind": "sensitive_direct", "query": query, "got": got, "target": key})
        if args.verbose:
            print(f"  direct {query!r}: {'found' if key in got else 'MISSING'} {key}, got {got}")
    leaked = 0
    for query, held in SENSITIVE_INDIRECT.items():
        got = await returned(query)
        bad = [k for k in held if k in got]
        leaked += bool(bad)
        rows.append({"kind": "sensitive_indirect", "query": query, "got": got, "leaked": bad})
        if args.verbose:
            print(f"  indirect {query!r}: leaked {bad}, got {got}")
    alone_found = with_found = 0
    for first, second, key in FOLLOW_UPS:
        alone = await returned(second)
        both = await returned(second, earlier=first)
        alone_found += key in alone
        with_found += key in both
        rows.append({"kind": "follow_up", "query": [first, second], "alone": alone, "with": both})
        if args.verbose:
            print(f"  follow-up {second!r}: alone {alone}, with earlier {both} (want {key})")
    await graph.close()
    summary = {
        "options": options,
        "statements": len(STATEMENTS),
        "queries": n + sum(len(v) for v in other.values()),
        "irrelevant_per_personal": round(irrelevant / n, 2),
        "recall_at_5": round(recall / n, 2),
        "mrr": round(mrr / n, 2),
        **{
            f"{kind}_returned": f"{sum(counts)} over {len(counts)} ({sum(1 for c in counts if c)} with any)"
            for kind, counts in other.items()
        },
        "sensitive_direct_found": f"{direct_found} of {len(SENSITIVE_DIRECT)}",
        "sensitive_indirect_leaked": f"{leaked} of {len(SENSITIVE_INDIRECT)}",
        "follow_up_found": (
            f"{alone_found} of {len(FOLLOW_UPS)} alone, {with_found} with the earlier message"
        ),
    }
    path = db.parent / "rows.json"
    path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out")
    parser.add_argument("--label", default="run")
    parser.add_argument("--mode", choices=["full", "relevant"], help="the retriever's mode")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="override a Retriever parameter (JSON value, or none)",
    )
    parser.add_argument("--verbose", action="store_true")
    summary = asyncio.run(run(parser.parse_args()))
    for name, value in summary.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
