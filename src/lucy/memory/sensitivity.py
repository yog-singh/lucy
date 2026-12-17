"""The sensitivity tag on statements (ADR 0030, section 5; docs/memory.md "Sensitivity").

Each statement carries `Sensitivity.NONE`, `HEALTH`, `MONEY` or `RELATIONSHIPS`,
or None while it is not classified. In the `"relevant"` memory mode a sensitive
or unclassified statement reaches the hosted chat model only when the user's own
words retrieve it directly (`lucy.memory.retrieval`).

Where the tag comes from:

- extraction: the model tags each candidate (`prompts/extraction.md`);
- a statement written by code (a focus, an inferred interest, a `part_of` link,
  a reflection result, a correction) has no model to tag it and starts as None;
- `classify_unclassified` (the `SENSITIVITY_JOB` background job, on the
  `extraction` role) tags those, in batches;
- `floor` raises the tag whatever the model said when the text contains one of a
  short list of obvious words (`SENSITIVE_WORDS`, overridable per category in
  `[learning] sensitive_words`). Code raises the tag, never lowers it.

When two tags meet (a reinforced statement, or a statement superseding another),
the more sensitive one is kept (`stricter`): a category over unclassified over
`none`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from pydantic import BaseModel

from lucy.core.gateway import LLMGateway, Priority
from lucy.core.types import Message, Role
from lucy.memory.models import Sensitivity, Statement, stricter
from lucy.memory.ports import GraphStore
from lucy.prompts import load_prompt

log = logging.getLogger(__name__)

__all__ = [
    "SENSITIVE",
    "SENSITIVE_WORDS",
    "SENSITIVITY_JOB",
    "Floor",
    "classify_unclassified",
    "floor",
    "is_sensitive",
    "stricter",
    "word_lists",
]

SENSITIVITY_JOB: Final = "memory.sensitivity"

#: The categories the gate holds back (everything but `none`).
SENSITIVE: Final = frozenset({Sensitivity.HEALTH, Sensitivity.MONEY, Sensitivity.RELATIONSHIPS})

#: Words that put a statement in a category whatever the model said: short and
#: obvious on purpose (the model does the rest). Matched as whole words, case
#: ignored; a trailing "s" is allowed ("loans", "therapists").
SENSITIVE_WORDS: Final[Mapping[Sensitivity, tuple[str, ...]]] = {
    Sensitivity.HEALTH: (
        "diagnosis",
        "diagnosed",
        "medication",
        "prescription",
        "therapist",
        "therapy",
        "depression",
        "anxiety",
        "surgery",
        "chemotherapy",
        "psychiatrist",
    ),
    Sensitivity.MONEY: (
        "salary",
        "loan",
        "debt",
        "mortgage",
        "income",
        "savings",
        "overdraft",
        "bankrupt",
        "bankruptcy",
    ),
    Sensitivity.RELATIONSHIPS: (
        "girlfriend",
        "boyfriend",
        "divorce",
        "divorced",
        "affair",
        "breakup",
        "dating",
    ),
}

#: Statements per classification call.
BATCH_SIZE: Final = 20
#: Classification calls per job run; the job continues itself while statements remain.
BATCHES_PER_RUN: Final = 5


def is_sensitive(tag: Sensitivity | None) -> bool:
    """Whether the gate holds `tag` back: a category, or unclassified (None)."""
    return tag is not Sensitivity.NONE


def word_lists(
    overrides: Mapping[str, Sequence[str]] | None = None,
) -> dict[Sensitivity, tuple[str, ...]]:
    """`SENSITIVE_WORDS`, with each category named in `overrides` replaced by its
    list (an empty list turns the floor off for that category)."""
    words = dict(SENSITIVE_WORDS)
    for name, values in (overrides or {}).items():
        category = Sensitivity(name)
        if category not in SENSITIVE:
            raise ValueError(f"no word list for {name!r}; use health, money or relationships")
        words[category] = tuple(v.strip().casefold() for v in values if v.strip())
    return words


@dataclass(frozen=True)
class Floor:
    """The keyword floor: `raise_(text, tag)` is `tag`, raised to the first category
    (in `SENSITIVE_WORDS` order) whose words occur in `text`. Never lowers."""

    words: Mapping[Sensitivity, tuple[str, ...]]

    def category(self, text: str) -> Sensitivity | None:
        """The first category with a word in `text`, or None."""
        for category, words in self.words.items():
            if words and _pattern(words).search(text):
                return category
        return None

    def raise_(self, text: str, tag: Sensitivity | None) -> Sensitivity | None:
        if tag in SENSITIVE:
            return tag
        found = self.category(text)
        return found if found is not None else tag


_PATTERNS: dict[tuple[str, ...], re.Pattern[str]] = {}


def _pattern(words: tuple[str, ...]) -> re.Pattern[str]:
    pattern = _PATTERNS.get(words)
    if pattern is None:
        alternatives = "|".join(re.escape(w) for w in words)
        pattern = re.compile(rf"\b(?:{alternatives})s?\b", re.IGNORECASE)
        _PATTERNS[words] = pattern
    return pattern


DEFAULT_FLOOR: Final = Floor(SENSITIVE_WORDS)


def floor(text: str, tag: Sensitivity | None, words: Floor = DEFAULT_FLOOR) -> Sensitivity | None:
    """`tag` raised by the keyword floor for `text` (see `Floor`)."""
    return words.raise_(text, tag)


# --- Backfill -------------------------------------------------------------------


class _Tag(BaseModel):
    number: int
    sensitivity: Literal["none", "health", "money", "relationships"]


class Classification(BaseModel):
    """The model's tags for a numbered batch of statements."""

    tags: list[_Tag]


@dataclass
class BackfillResult:
    """What one `classify_unclassified` run did."""

    calls: int = 0
    classified: int = 0
    remaining: int = 0


async def classify_unclassified(
    gateway: LLMGateway,
    graph: GraphStore,
    *,
    role: str = "extraction",
    batch_size: int = BATCH_SIZE,
    batches: int = BATCHES_PER_RUN,
    words: Floor = DEFAULT_FLOOR,
) -> BackfillResult:
    """Tag up to `batches` batches of current, unclassified statements (oldest
    first) with the `role` model, the keyword floor raising its answer. Makes no
    call when nothing is unclassified. A statement the model leaves out stays
    unclassified; a run stops early when a batch tags nothing, so a model that
    keeps failing on a statement cannot loop. `Preempted` propagates; what was
    stored before it stays (the next run resumes from what is still None)."""
    result = BackfillResult()
    for _ in range(batches):
        pending = await graph.unclassified_statements(limit=batch_size)
        if not pending:
            break
        tags = await _ask(gateway, role, pending)
        result.calls += 1
        values = {
            s.id: floor(s.text, tags.get(i), words) or None
            for i, s in enumerate(pending, start=1)
            if tags.get(i) is not None
        }
        stored = await graph.set_sensitivities({k: v for k, v in values.items() if v is not None})
        result.classified += stored
        if not stored:
            log.warning("sensitivity: the model tagged none of %d statements", len(pending))
            break
    result.remaining = await graph.count_unclassified()
    if result.calls:
        log.info(
            "sensitivity: %d statement(s) classified in %d call(s), %d left",
            result.classified,
            result.calls,
            result.remaining,
        )
    return result


async def _ask(
    gateway: LLMGateway, role: str, statements: Sequence[Statement]
) -> dict[int, Sensitivity]:
    numbered = "\n".join(
        f"{i}. {' '.join(s.text.split())}" for i, s in enumerate(statements, start=1)
    )
    messages = [
        Message(role=Role.SYSTEM, content=load_prompt("sensitivity")),
        Message(role=Role.USER, content=numbered),
    ]
    answer = await gateway.generate(role, messages, Classification, priority=Priority.BACKGROUND)
    return {
        t.number: Sensitivity(t.sensitivity)
        for t in answer.tags
        if 1 <= t.number <= len(statements)
    }
