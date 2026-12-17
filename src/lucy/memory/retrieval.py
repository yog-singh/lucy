"""Per-turn memory retrieval (docs/memory.md "Retrieval").

`Retriever.retrieve` returns the current profile and all active instructions
(always), plus the statements most relevant to the user's message, ranked and
packed into a token budget. Relevance combines three channels over current,
non-instruction statements:

(a) vector similarity between the query (embedded with `kind="query"`) and
    statement texts;
(b) full-text keyword match on statement texts;
(c) entities named in the query (by name or alias) or similar to it (by vector
    over name plus summary), expanded one hop to their current statements.

The three ranked lists are fused with reciprocal rank fusion, then weighted by
confidence and recency (`last_observed_at`); a stated statement always outranks
an inferred one with the same subject and predicate. At most `max_statements`
are returned.

Gating (what keeps unrelated statements out). Measured with `embeddinggemma-2`
("query: " / "passage: " prefixes) on a test set of 61 statements about an
invented user and 44 queries (scratch `retrieval_eval`, 2026-11-12): unrelated
statements score 0.53 to 0.76 against a query and relevant ones 0.61 to 0.85;
the best match of a personal question scored 0.67 to 0.85, of a general-knowledge
question or small talk 0.62 to 0.74. So:

- vector matches must reach `vector_min_similarity` (absolute) and lie within
  `vector_margin` of the best match (relative);
- keyword matches must also be at least `keyword_min_similarity` similar by
  vector (a shared common word such as "works" or "new" is not relevance), and
  the keyword channel searches content words only (no fallback to stopwords);
- entities found by vector similarity must reach `entity_min_similarity`: entity
  vectors (name plus summary) score 0.58 to 0.72 against unrelated queries, so a
  low floor expanded five unrelated people on every turn (the "pets" question
  ranked a statement about the user's brother first). Entities named in the
  query are always expanded.

With these defaults: recall@5 0.86 (0.71 before), MRR 0.93 (0.71), 2.2
irrelevant statements per personal question (39), and 6 of 11 general or
small-talk queries retrieve nothing (0 before; each got about 41).

Two modes (`[context] memory`, ADR 0030 section 5). `"full"` is the above, with
the whole profile. `"relevant"` (the default when the chat model is hosted)
replaces the profile with a short core (`core_text`: the user's name) and applies
a stricter bar (`RELEVANT_DEFAULTS`, overridable in `[retrieval.relevant]`):

- a message with no content words once stop words and `SMALL_TALK_WORDS` are
  removed ("hi", "thanks!", "good night") retrieves nothing (`skip_small_talk`);
- the best vector match must stand out from the nearest statements: its
  similarity minus their average must reach `min_lift`, or the message retrieves
  nothing unless it names an entity in memory. Measured on `checks/retrieval_eval`
  (2026-12-15, over the 40 nearest): personal questions 0.049 to 0.22; small
  talk and general-knowledge questions up to 0.059, except one at 0.12 (a
  question about a novel, matching the user's favourite author);
- entities are expanded only when the message names them (`similar_entities`
  off), keyword matches need the vector floor's similarity, the vector margin
  is narrower and fewer statements are returned;
- the sensitivity gate (`gate_sensitive`): a statement tagged health, money or
  relationships, or not classified yet, is sent only when it is among the vector
  hits for the user's words (the channel's hits at its floor and margin). One
  that came only through a named entity's expansion or a keyword match is
  withheld. When the message names someone or something, a gated vector hit must
  also reach the floor with those names removed from the message: measured on
  `checks/retrieval_eval` (2026-12-15), "how is Mira doing?" matched "Mira takes
  medication for migraines" at 0.81 on the name alone (0.67 without it, below
  the 0.68 floor), while a question about the migraines kept 0.87. The ids of
  withheld statements that ranked high enough to be considered are in
  `MemoryContext.withheld_ids`;
- a follow-up (`retrieve(..., earlier=...)`): when the message alone retrieves
  nothing and is not small talk, the query is tried once more with the user's
  previous message of the same conversation before it ("and when is her
  birthday?" after "tell me about my sister"). The caller decides what
  `earlier` is: only the user's own words, never Lucy's replies or a guest's.

The profile is replaced by the core (the user's name) in this mode, so no
entity summary or profile text reaches the prompt; the standing instructions
are sent whole in both modes.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Final

from lucy.core.context import estimate_tokens
from lucy.core.jobs import utc_now
from lucy.core.ports import Embedder
from lucy.core.types import MemoryContext, MemoryMode
from lucy.memory import fts
from lucy.memory.models import (
    DEFAULT_USER_NAME,
    USER_ENTITY_ID,
    Entity,
    Origin,
    Sensitivity,
    Statement,
    StatementKind,
)
from lucy.memory.ports import GraphStore

log = logging.getLogger(__name__)

#: Kinds searched per query; instructions are always included separately.
SEARCHED_KINDS: Final = tuple(k for k in StatementKind if k is not StatementKind.INSTRUCTION)

#: Reciprocal rank fusion constant: a hit at rank r in one list scores 1 / (RRF_K + r).
#: Larger values flatten the difference between top and lower ranks.
RRF_K: Final = 60
#: Share of the score that depends on confidence: the factor is
#: (1 - CONFIDENCE_WEIGHT) + CONFIDENCE_WEIGHT * confidence.
CONFIDENCE_WEIGHT: Final = 0.5
#: Share of the score that depends on recency: the factor is
#: (1 - RECENCY_WEIGHT) + RECENCY_WEIGHT * 0.5 ** (age / RECENCY_HALF_LIFE),
#: where age is the time since `last_observed_at`.
RECENCY_WEIGHT: Final = 0.3
RECENCY_HALF_LIFE: Final = timedelta(days=90)
#: Inferred statements below this confidence are marked as unconfirmed.
UNCERTAIN_BELOW: Final = 0.6
#: Candidates taken from the vector and keyword channels.
VECTOR_K: Final = 40
#: Vector hits less similar than this (cosine) are dropped: KNN always returns the
#: k nearest, however unrelated. Specific to the embedding model (see the module
#: docstring for the measurement); overridable in `[retrieval]`.
VECTOR_MIN_SIMILARITY: Final = 0.68
#: Vector hits more than this below the best hit are dropped (None: no relative floor).
VECTOR_MARGIN: Final = 0.06
KEYWORD_K: Final = 40
#: Keyword hits need at least this vector similarity to the query (None: no check;
#: skipped when the query could not be embedded). A hit outside the `vector_k`
#: nearest statements counts as below it.
KEYWORD_MIN_SIMILARITY: Final = 0.62
#: Entities found by vector similarity: at most ENTITY_K, each at least this similar.
ENTITY_K: Final = 5
ENTITY_MIN_SIMILARITY: Final = 0.75
#: Statements returned per turn at most (None: as many as the budget allows).
MAX_STATEMENTS: Final = 8
#: Statements taken per expanded entity (its strongest, most recent ones).
EXPANSION_LIMIT: Final = 15
#: The marker appended to an uncertain inference.
UNCERTAIN_MARKER: Final = "unconfirmed inference"
#: `min_lift` is checked only when the vector search found at least this many
#: statements: with fewer, their average says little.
LIFT_MIN_HITS: Final = 10
#: Words that carry no request about the user's life: greetings, thanks, assent
#: and the assistant's name. With `skip_small_talk`, a message made only of these
#: and stop words retrieves nothing.
SMALL_TALK_WORDS: Final = frozenset(
    """
    hi hii hello hey hiya yo lucy thanks thank thx ok okay okey yes yeah yep no nope sure
    cool great nice fine good morning afternoon evening night bye goodbye later see
    please sorry well oh ah hmm wow lol haha right alright
    """.split()
)

#: Retriever parameters in the `"relevant"` mode (overridable in
#: `[retrieval.relevant]`); the `"full"` mode keeps the constructor's defaults.
#: Measured on `checks/retrieval_eval` (see docs/memory.md "As implemented").
RELEVANT_DEFAULTS: Final[dict[str, Any]] = {
    "vector_margin": 0.03,
    "keyword_min_similarity": 0.68,
    "max_statements": 4,
    "skip_small_talk": True,
    "min_lift": 0.06,
    "similar_entities": False,
    "gate_sensitive": True,
}


def retrieval_options(
    mode: MemoryMode, full: dict[str, Any], relevant: dict[str, Any]
) -> dict[str, Any]:
    """The `Retriever` keyword arguments for `mode`. `full` (the `[retrieval]` values
    set) in the `"full"` mode. In the `"relevant"` mode the same, with
    `RELEVANT_DEFAULTS` over them and `relevant` (`[retrieval.relevant]`) over both:
    a `[retrieval]` value applies to both modes only where the `"relevant"` mode
    sets none of its own (the similarity floors)."""
    if mode == "full":
        return {**full, "mode": mode}
    return {**full, **RELEVANT_DEFAULTS, **relevant, "mode": mode}


def core_text(user: Entity) -> str:
    """The core the `"relevant"` mode sends in place of the profile: the user's name
    and aliases, e.g. "The user's name is Asha (also called Ash)."; "" while the
    name is unknown (the placeholder `DEFAULT_USER_NAME` with no aliases)."""
    aliases = [a for a in user.aliases if a.casefold() != DEFAULT_USER_NAME.casefold()]
    if user.name == DEFAULT_USER_NAME and not aliases:
        return ""
    names = [user.name, *aliases] if user.name != DEFAULT_USER_NAME else aliases
    also = f" (also called {', '.join(names[1:])})" if len(names) > 1 else ""
    return f"The user's name is {names[0]}{also}."


@dataclass(frozen=True)
class Ranked:
    """A candidate with its fused relevance and final score (for tests and debugging).
    `direct`: it was among the vector hits for the query (not only a keyword match
    or a named entity's expansion), which is what the sensitivity gate asks."""

    statement: Statement
    relevance: float
    score: float
    direct: bool = False


def is_small_talk(query: str) -> bool:
    """Whether `query` has no content words once stop words and `SMALL_TALK_WORDS`
    are removed ("hi", "thanks!", "good night")."""
    return not [w for w in fts.tokens(query) if w not in fts.STOPWORDS | SMALL_TALK_WORDS]


def strip_names(query: str, entities: list[Entity]) -> str:
    """`query` without the names and aliases of `entities` (whole words, case
    ignored, with a possessive "'s"), spaces normalised."""
    names = sorted({n for e in entities for n in e.names if n.strip()}, key=len, reverse=True)
    if not names:
        return query
    pattern = r"\b(?:" + "|".join(re.escape(n) for n in names) + r")(?:'s|’s)?\b"
    return " ".join(re.sub(pattern, " ", query, flags=re.IGNORECASE).split())


def gated(statement: Statement) -> bool:
    """Whether the sensitivity gate applies to `statement`: tagged health, money or
    relationships, or not classified yet."""
    return statement.sensitivity is not Sensitivity.NONE


def lift(scores: list[float]) -> float:
    """How far the best of `scores` (similarities, best first) stands above their
    average: 0 for none."""
    return scores[0] - sum(scores) / len(scores) if scores else 0.0


def render(statement: Statement, *, now: datetime, uncertain_below: float = UNCERTAIN_BELOW) -> str:
    """The statement as one memory line: its text, plus a bracketed note when needed.

    The note marks an uncertain inference (inferred, confidence below
    `uncertain_below`) and gives validity dates (UTC days): "since" a past
    `valid_from`, "from" a future one, "until" an `invalid_at`. For example
    "Goes to the gym on Mondays [unconfirmed inference; since 2026-03-02]".
    """
    notes = []
    if statement.origin is Origin.INFERRED and statement.confidence < uncertain_below:
        notes.append(UNCERTAIN_MARKER)
    dates = []
    if statement.valid_from is not None:
        word = "since" if statement.valid_from <= now else "from"
        dates.append(f"{word} {statement.valid_from.date().isoformat()}")
    if statement.invalid_at is not None:
        dates.append(f"until {statement.invalid_at.date().isoformat()}")
    if dates:
        notes.append(", ".join(dates))
    text = " ".join(statement.text.split())
    return f"{text} [{'; '.join(notes)}]" if notes else text


class Retriever:
    """Builds the `MemoryContext` for a turn from the knowledge graph.

    `embedder` embeds queries; it must have the same model and dimensions as
    the graph's embedder, whose vectors it searches. `count_tokens` must match
    the context builder's counter. All weighting constants are parameters,
    defaulting to the module constants documented above.
    """

    def __init__(
        self,
        graph: GraphStore,
        embedder: Embedder,
        *,
        count_tokens: Callable[[str], int] = estimate_tokens,
        clock: Callable[[], datetime] = utc_now,
        rrf_k: int = RRF_K,
        confidence_weight: float = CONFIDENCE_WEIGHT,
        recency_weight: float = RECENCY_WEIGHT,
        recency_half_life: timedelta = RECENCY_HALF_LIFE,
        uncertain_below: float = UNCERTAIN_BELOW,
        vector_k: int = VECTOR_K,
        vector_min_similarity: float = VECTOR_MIN_SIMILARITY,
        vector_margin: float | None = VECTOR_MARGIN,
        keyword_k: int = KEYWORD_K,
        keyword_min_similarity: float | None = KEYWORD_MIN_SIMILARITY,
        entity_k: int = ENTITY_K,
        entity_min_similarity: float = ENTITY_MIN_SIMILARITY,
        expansion_limit: int = EXPANSION_LIMIT,
        max_statements: int | None = MAX_STATEMENTS,
        expand_user: bool = False,
        mode: MemoryMode = "full",
        skip_small_talk: bool = False,
        min_lift: float | None = None,
        similar_entities: bool = True,
        gate_sensitive: bool = False,
    ) -> None:
        mine, theirs = embedder.capabilities, graph.embedder.capabilities
        if (mine.model, mine.dimensions) != (theirs.model, theirs.dimensions):
            raise ValueError(
                f"the retriever's embedder ({mine.model}, {mine.dimensions}) differs from the"
                f" graph's ({theirs.model}, {theirs.dimensions}); their vectors are not comparable"
            )
        if not 0 <= confidence_weight <= 1 or not 0 <= recency_weight <= 1:
            raise ValueError("confidence_weight and recency_weight must be within [0, 1]")
        if recency_half_life <= timedelta(0):
            raise ValueError("recency_half_life must be positive")
        if vector_margin is not None and vector_margin < 0:
            raise ValueError("vector_margin must not be negative")
        if max_statements is not None and max_statements < 1:
            raise ValueError("max_statements must be at least 1")
        if min_lift is not None and min_lift < 0:
            raise ValueError("min_lift must not be negative")
        self._graph = graph
        self._embedder = embedder
        self._count = count_tokens
        self._clock = clock
        self.rrf_k = rrf_k
        self.confidence_weight = confidence_weight
        self.recency_weight = recency_weight
        self.recency_half_life = recency_half_life
        self.uncertain_below = uncertain_below
        self.vector_k = vector_k
        self.vector_min_similarity = vector_min_similarity
        self.vector_margin = vector_margin
        self.keyword_k = keyword_k
        self.keyword_min_similarity = keyword_min_similarity
        self.entity_k = entity_k
        self.entity_min_similarity = entity_min_similarity
        self.expansion_limit = expansion_limit
        self.max_statements = max_statements
        #: `"full"`: the profile; `"relevant"`: the core in its place (`core_text`).
        self.mode: MemoryMode = mode
        self.skip_small_talk = skip_small_talk
        self.min_lift = min_lift or None
        #: Whether entities similar to the query (not named in it) are expanded.
        self.similar_entities = similar_entities
        #: Whether sensitive and unclassified statements need a direct vector hit.
        self.gate_sensitive = gate_sensitive
        #: Whether the last query embedding failed (to log a failure and recovery once).
        self._embedder_failing = False
        #: Whether the user entity is expanded when it is matched. Off by default:
        #: most statements are about the user, so expanding it adds no signal.
        self.expand_user = expand_user

    async def base(self) -> MemoryContext:
        """What every turn gets whatever it says: the profile (`"full"`) or the core
        (`"relevant"`), and the texts of all active instructions (oldest first)."""
        if self.mode == "relevant":
            profile = core_text(await self._graph.user_entity())
        else:
            current = await self._graph.current_profile()
            profile = current.content if current else ""
        instructions = await self._graph.active_instructions()
        return MemoryContext(
            profile=profile, instructions=[s.text for s in instructions], mode=self.mode
        )

    async def retrieve(
        self, query: str, budget: int, *, earlier: str | None = None
    ) -> MemoryContext:
        """The memory context for a turn whose user input is `query`.

        `profile` and `instructions` are as `base` gives them; neither counts
        against `budget`. `statements` are the best-ranked current non-instruction
        statements, rendered by `render`, in rank order, as many as fit `budget`
        tokens when each is counted as the context builder renders it ("- " +
        line), and at most `max_statements`; `statement_ids` are their ids and
        `statement_sensitivities` their tags. A blank query or non-positive
        budget yields no statements. If the embedder fails, the vector channels
        are skipped and keyword and name matching still run (a warning is logged
        when it starts failing, and an info line when it works again).

        In the `"relevant"` mode, `earlier` (the user's previous message of the
        same conversation, if the caller has one) is put before `query` for a
        second try when `query` alone retrieves nothing and is not small talk;
        `follow_up` is then set. With `gate_sensitive`, gated statements that are
        not direct hits are skipped and their ids are in `withheld_ids`.
        """
        context = await self.base()
        if not query.strip() or budget <= 0:
            return context
        now = self._clock()
        ranked = await self.rank(query)
        follow_up = False
        if (
            not ranked
            and self.mode == "relevant"
            and earlier
            and earlier.strip()
            and not is_small_talk(query)
        ):
            ranked = await self.rank(f"{earlier.strip()} {query.strip()}")
            follow_up = bool(ranked)
        lines: list[str] = []
        ids: list[int] = []
        tags: list[str | None] = []
        withheld: list[int] = []
        remaining = budget
        for candidate in ranked:
            if self.max_statements is not None and len(lines) >= self.max_statements:
                break
            statement = candidate.statement
            if self.gate_sensitive and gated(statement) and not candidate.direct:
                withheld.append(statement.id)
                continue
            line = render(statement, now=now, uncertain_below=self.uncertain_below)
            cost = self._count(f"- {line}")
            if cost <= remaining:
                lines.append(line)
                ids.append(statement.id)
                tags.append(None if statement.sensitivity is None else statement.sensitivity.value)
                remaining -= cost
        return context.model_copy(
            update={
                "statements": lines,
                "statement_ids": ids,
                "statement_sensitivities": tags,
                "withheld_ids": withheld,
                "follow_up": follow_up,
            }
        )

    async def _embed_query(self, query: str) -> list[float] | None:
        try:
            [vector] = await self._embedder.embed([query], kind="query")
            if len(vector) != self._embedder.capabilities.dimensions:
                raise ValueError(
                    f"query embedding has {len(vector)} dimensions,"
                    f" expected {self._embedder.capabilities.dimensions}"
                )
        except Exception as exc:
            if not self._embedder_failing:
                self._embedder_failing = True
                log.warning(
                    "query embedding failed (%s: %s); retrieving without vectors until it"
                    " works again",
                    type(exc).__name__,
                    exc,
                )
            else:
                log.debug("query embedding still failing: %s: %s", type(exc).__name__, exc)
            return None
        if self._embedder_failing:
            self._embedder_failing = False
            log.info("query embedding works again; retrieving with vectors")
        return [float(x) for x in vector]

    async def _entities(self, named: list[Entity], vector: list[float] | None) -> list[Entity]:
        """Entities `named` in the query, then those similar to it (unless
        `similar_entities` is off); de-duplicated."""
        found: dict[int, Entity] = {e.id: e for e in named}
        if vector is not None and self.entity_k > 0 and self.similar_entities:
            for hit in await self._graph.similar_entities_by_vector(vector, self.entity_k):
                if hit.score >= self.entity_min_similarity:
                    found.setdefault(hit.entity.id, hit.entity)
        return [e for e in found.values() if self.expand_user or e.id != USER_ENTITY_ID]

    async def rank(self, query: str) -> list[Ranked]:
        """All candidates for `query` that pass the gates, best first (no budget or
        `max_statements` applied)."""
        content = [w for w in fts.tokens(query) if w not in fts.STOPWORDS]
        if self.skip_small_talk and is_small_talk(query):
            return []
        vector = await self._embed_query(query)
        named = await self._graph.entities_mentioned_in(query)
        lists: list[list[Statement]] = []
        similarity: dict[int, float] = {}
        direct: set[int] = set()
        if vector is not None:
            hits = await self._graph.similar_statements_by_vector(
                vector, k=self.vector_k, kinds=SEARCHED_KINDS
            )
            if (
                self.min_lift is not None
                and len(hits) >= LIFT_MIN_HITS
                and lift([h.score for h in hits]) < self.min_lift
                and not any(e.id != USER_ENTITY_ID for e in named)
            ):
                return []
            similarity = {h.statement.id: h.score for h in hits}
            floor = self.vector_min_similarity
            if hits and self.vector_margin is not None:
                floor = max(floor, hits[0].score - self.vector_margin)
            lists.append([h.statement for h in hits if h.score >= floor])
            direct = {s.id for s in lists[0]}
            if self.gate_sensitive:
                direct = await self._without_names(query, named, lists[0], direct)
        keywords = " ".join(content)
        keyword_hits = []
        if keywords:
            keyword_hits = [
                h.statement
                for h in await self._graph.keyword_statements(
                    keywords, k=self.keyword_k, kinds=SEARCHED_KINDS
                )
            ]
        if vector is not None and self.keyword_min_similarity is not None:
            least = self.keyword_min_similarity
            keyword_hits = [s for s in keyword_hits if similarity.get(s.id, -2.0) >= least]
        lists.append(keyword_hits)
        expanded: list[Statement] = []
        for entity in await self._entities(named, vector):
            expanded.extend(
                await self._graph.neighbours(
                    entity.id, kinds=SEARCHED_KINDS, limit=self.expansion_limit
                )
            )
        lists.append(expanded)
        return self.fuse(lists, direct=direct)

    async def _without_names(
        self, query: str, named: list[Entity], hits: list[Statement], direct: set[int]
    ) -> set[int]:
        """`direct`, less the gated statements that are vector hits only because the
        query names someone or something: when the query names an entity (not the
        user), a gated hit must also reach `vector_min_similarity` against the query
        with the names and aliases removed ("how is Mira doing?" matches "Mira takes
        medication for migraines" on the name alone; "what does Mira take for her
        migraines?" still matches without it)."""
        others = [e for e in named if e.id != USER_ENTITY_ID]
        gated_hits = {s.id for s in hits if gated(s) and s.id in direct}
        if not others or not gated_hits:
            return direct
        stripped = strip_names(query, others)
        keep: set[int] = set()
        if not is_small_talk(stripped):
            vector = await self._embed_query(stripped)
            if vector is not None:
                again = await self._graph.similar_statements_by_vector(
                    vector, k=self.vector_k, kinds=SEARCHED_KINDS
                )
                keep = {h.statement.id for h in again if h.score >= self.vector_min_similarity}
        return {sid for sid in direct if sid not in gated_hits or sid in keep}

    def fuse(self, lists: list[list[Statement]], *, direct: Collection[int] = ()) -> list[Ranked]:
        """Fuse ranked lists, weight, enforce stated-over-inferred, de-duplicate, sort.
        A statement whose id is in `direct` (the vector hits) is marked `direct`."""
        relevance: dict[int, float] = {}
        statements: dict[int, Statement] = {}
        for ranked in lists:
            seen: set[int] = set()
            for rank, statement in enumerate(ranked, start=1):
                if statement.id in seen:
                    continue
                seen.add(statement.id)
                statements[statement.id] = statement
                relevance[statement.id] = relevance.get(statement.id, 0.0) + 1 / (self.rrf_k + rank)
        now = self._clock()
        score = {sid: relevance[sid] * self._weight(s, now) for sid, s in statements.items()}

        # A stated statement outranks every inferred one with the same subject and predicate.
        floor: dict[tuple[int, str], float] = {}
        for sid, s in statements.items():
            if s.origin is Origin.STATED:
                key = (s.subject_id, fts.normalise(s.predicate))
                floor[key] = min(floor.get(key, math.inf), score[sid])
        for sid, s in statements.items():
            key = (s.subject_id, fts.normalise(s.predicate))
            if s.origin is Origin.INFERRED and key in floor and score[sid] >= floor[key]:
                score[sid] = floor[key] * 0.999

        order = sorted(statements, key=lambda sid: (-score[sid], sid))
        result: list[Ranked] = []
        texts: set[str] = set()
        for sid in order:
            key = fts.normalise(statements[sid].text)
            if key in texts:
                continue  # the same sentence twice (e.g. stated and inferred): keep the best
            texts.add(key)
            result.append(Ranked(statements[sid], relevance[sid], score[sid], direct=sid in direct))
        return result

    def _weight(self, statement: Statement, now: datetime) -> float:
        confidence = (1 - self.confidence_weight) + self.confidence_weight * statement.confidence
        age = max(timedelta(0), now - statement.last_observed_at)
        decay = 0.5 ** (age / self.recency_half_life)
        recency = (1 - self.recency_weight) + self.recency_weight * decay
        return confidence * recency
