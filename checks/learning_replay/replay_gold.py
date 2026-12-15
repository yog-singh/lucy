"""The gold set of checks/learning_replay: choosing turns, the labelling file, scoring.

Pure functions only (no database, no model), so they can be tested on invented data.
See checks/README.md, section `learning_replay`.
"""

from __future__ import annotations

import json
import random
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lucy.evals.matching import Match

KINDS = (
    "fact",
    "preference",
    "habit",
    "decision",
    "goal",
    "instruction",
    "interest",
    "opinion",
)
SEED = 30  # ADR 0030
REPLY_CHARS = 200
CONTEXT_CHARS = 200
COMMENT_WIDTH = 96

HEADER = """\
# Gold set for checks/learning_replay: what Lucy should learn from these turns.
#
# Each [[turn]] below is one thing you said to Lucy. The lines starting with "#"
# under it are context only (when it was, what you said just before, what Lucy
# answered); `id`, `when` and `user` are there to identify it. Editing those
# changes nothing. Fill in the three fields after them:
#
#   test = true      the turn was you testing Lucy, not telling her about yourself.
#                    It is removed from the log before the replay learns anything.
#   nothing = true   nothing should be learned from this turn (a question, a request,
#                    small talk). Anything stored from it counts as spurious.
#   expect = [...]   what should be learned. One item per thing, each a few keywords
#                    that the stored statement's text must all contain:
#                      expect = ["sister Pune", "coffee black"]
#                    A plain string is split on spaces and every word must appear.
#                    For a phrase, alternatives or a kind, write a table instead:
#                      expect = [{ words = ["dark roast"], kind = "preference" },
#                                { words = ["gym"], any = ["Monday", "weekly"] }]
#                    `words`: all must appear; `any`: at least one must appear;
#                    `kind` (optional, one or a list): fact, preference, habit,
#                    decision, goal, instruction, interest or opinion.
#
# Matching ignores case and accepts a plural or possessive ending ("cat" matches
# "Cats", "cat's"), but whole words only ("physio" does not match
# "physiotherapist"). Statements are written in the third person ("Yogesh likes
# ..." or "The user likes ..."), so do not use "I" or "my" as keywords.
#
# A turn left at the defaults (test = false, nothing = false, expect = []) is
# unlabelled and not scored. You can label as many or as few as you like.
"""


# --- The labelling file -------------------------------------------------------------


class Expect(BaseModel):
    """One thing that should be learned: keywords a statement's text must contain."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    words: list[str] = Field(default_factory=list)
    any_of: list[str] = Field(default_factory=list, alias="any")
    kind: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _from_string(cls, value: object) -> object:
        if isinstance(value, str):
            return {"words": value.split()}
        return value

    @field_validator("kind", mode="before")
    @classmethod
    def _kinds(cls, value: object) -> object:
        kinds = [value] if isinstance(value, str) else value
        for kind in kinds or []:
            if kind not in KINDS:
                raise ValueError(f"unknown kind {kind!r} (one of {', '.join(KINDS)})")
        return kinds

    @model_validator(mode="after")
    def _not_empty(self) -> Expect:
        if not self.words and not self.any_of:
            raise ValueError("an expected item needs at least one keyword")
        return self

    @property
    def match(self) -> Match:
        return Match(require=self.words, any=self.any_of)

    def describe(self) -> str:
        kind = f" ({'/'.join(self.kind)})" if self.kind else ""
        return self.match.describe() + kind


class GoldTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    when: str | None = None
    user: str | None = None
    test: bool = False
    nothing: bool = False
    expect: list[Expect] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> GoldTurn:
        if self.nothing and self.expect:
            raise ValueError(f"turn {self.id}: `nothing = true` but `expect` is not empty")
        return self

    @property
    def labelled(self) -> bool:
        return self.test or self.nothing or bool(self.expect)


def load_gold(path: Path) -> list[GoldTurn]:
    """The turns of a gold file (raises ValueError naming the bad turn)."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    turns = []
    for index, raw in enumerate(data.get("turn", []), start=1):
        try:
            turns.append(GoldTurn.model_validate(raw))
        except ValueError as exc:
            raise ValueError(f"{path}, turn {index} ({raw.get('id')}): {exc}") from exc
    return turns


# --- Choosing turns ---------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """An owner's turn that could go in the gold set."""

    turn_id: str
    ts: datetime
    text: str
    reply: str = ""
    previous: str = ""
    previous_ts: datetime | None = None


def spread_sample(items: Sequence[Candidate], count: int, seed: int = SEED) -> list[Candidate]:
    """`count` items spread over the whole of `items` (which are in time order).

    The list is cut into `count` consecutive slices of (nearly) equal size and one
    item is drawn from each with a fixed seed, so a re-run gives the same sample and
    every stretch of the log is represented in proportion to how much was said.
    """
    if count >= len(items):
        return list(items)
    rng = random.Random(seed)
    n = len(items)
    return [items[rng.randrange(i * n // count, (i + 1) * n // count)] for i in range(count)]


def _one_line(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _comment(label: str, text: str) -> list[str]:
    """`# label: text`, wrapped at COMMENT_WIDTH with indented continuation lines."""
    words = text.split()
    lines: list[str] = []
    line = f"# {label}:"
    indent = "#   "
    for word in words:
        if len(line) + 1 + len(word) > COMMENT_WIDTH and line.strip("# ").strip():
            lines.append(line)
            line = indent + word
        else:
            line += " " + word
    lines.append(line)
    return lines


def _toml_string(text: str) -> str:
    # A JSON string is a valid TOML basic string (same escapes, \\uXXXX for controls).
    return json.dumps(text, ensure_ascii=False)


def _gap(earlier: datetime, later: datetime) -> str:
    seconds = (later - earlier).total_seconds()
    if seconds < 90:
        return f"{max(seconds, 0):.0f} s earlier"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min earlier"
    if seconds < 36 * 3600:
        return f"{seconds / 3600:.0f} h earlier"
    return f"{seconds / 86400:.0f} days earlier"


def render_gold(turns: Iterable[Candidate], *, source: str, total: int) -> str:
    """The labelling file for `turns` (all fields at their defaults)."""
    turns = list(turns)
    out = [
        HEADER,
        f"# {len(turns)} turns sampled from {total} owner turns in {source}"
        f" (seed {SEED}), oldest first. Times are local.",
        "",
    ]
    for turn in turns:
        local = turn.ts.astimezone()
        out += ["[[turn]]", f"id = {_toml_string(turn.turn_id)}"]
        out.append(f"when = {_toml_string(local.strftime('%Y-%m-%d %a %H:%M'))}")
        if turn.previous:
            when = f"before ({_gap(turn.previous_ts, turn.ts)})" if turn.previous_ts else "before"
            out += _comment(when, _one_line(turn.previous, CONTEXT_CHARS))
        else:
            out.append("# before: (nothing, the first turn)")
        out.append(f"user = {_toml_string(turn.text)}")
        out += _comment("Lucy", _one_line(turn.reply, REPLY_CHARS) or "(no reply)")
        out += ["test = false", "nothing = false", "expect = []", ""]
    return "\n".join(out)


# --- Scoring ---------------------------------------------------------------------


def score(
    gold: Sequence[GoldTurn],
    stored: Mapping[str, Sequence[Mapping[str, str]]],
    replayed: set[str],
) -> dict:
    """Score a replay against the labelled turns of `gold`.

    `stored` maps a turn id to the statements sourced from that turn (each a mapping
    with `text`, `kind`, `origin`); `replayed` holds the turn ids the replay processed.
    Turns marked `test`, unlabelled turns and turns not replayed are not scored.
    Each expected item takes the first statement it matches that no earlier item took.
    """
    totals = dict(
        labelled=0,
        test=0,
        not_replayed=0,
        expect_turns=0,
        expected=0,
        matched=0,
        missed=0,
        kind_wrong=0,
        extra=0,
        nothing_turns=0,
        nothing_ok=0,
        spurious=0,
    )
    rows = []
    for turn in gold:
        if not turn.labelled:
            continue
        totals["labelled"] += 1
        if turn.test:
            totals["test"] += 1
            continue
        if turn.id not in replayed:
            totals["not_replayed"] += 1
            continue
        statements = list(stored.get(turn.id, []))
        row: dict = dict(id=turn.id, when=turn.when, statements=statements, items=[])
        if turn.nothing:
            totals["nothing_turns"] += 1
            totals["spurious"] += len(statements)
            totals["nothing_ok"] += not statements
            row["nothing"] = True
            rows.append(row)
            continue
        totals["expect_turns"] += 1
        used: set[int] = set()
        for item in turn.expect:
            totals["expected"] += 1
            hit = next(
                (
                    j
                    for j, s in enumerate(statements)
                    if j not in used and item.match.matches(s["text"])
                ),
                None,
            )
            entry: dict = dict(expect=item.describe(), found=None)
            if hit is None:
                totals["missed"] += 1
            else:
                used.add(hit)
                totals["matched"] += 1
                entry["found"] = statements[hit]["text"]
                if item.kind and statements[hit]["kind"] not in item.kind:
                    totals["kind_wrong"] += 1
                    entry["kind_wrong"] = statements[hit]["kind"]
            row["items"].append(entry)
        row["extra"] = [s["text"] for j, s in enumerate(statements) if j not in used]
        totals["extra"] += len(row["extra"])
        rows.append(row)
    return dict(totals=totals, rows=rows)
