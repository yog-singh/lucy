"""Focus and interest: what the user keeps asking about, inferred in code from
observations (ADR 0030 section 4). No model is called.

The rule (`infer`) is a set of pure functions over the observation log, the
current `part_of` links between topics and a `now`, so its result depends only
on the log: the same however often it runs, and the same after a rebuild.
Numbers are `FocusPolicy` values (`lucy.memory.policy`).

- Only `asked_about` and `mentioned` observations count, and only those at or
  before `now`. An observation on a narrower topic also counts for every
  broader topic reachable through `part_of` links (cycles are cut).
- A topic **becomes a focus** at the first counting observation at which the
  trailing `window` (7 days, the observation included) holds counting
  observations in at least `min_turns` (3) distinct turns and
  `min_conversations` (2) distinct conversations. The period's evidence is the
  observations of that window, and every later one that continues it.
- A focus **continues** while each next counting observation comes less than
  `lapse` (14 days) after the previous one, and **lapses** `lapse` after its
  last one: the period's end. A later burst that qualifies again starts a new
  period.
- A current focus's **confidence** is `start_confidence` (0.9) at its last
  observation, halving every `half_life` (7 days) since, with no grace period.
  A lapsed one keeps the value it had when it lapsed.
- A topic **becomes an interest** at the moment its focus periods hold
  counting observations in `interest_weeks` (3) different ISO calendar weeks
  (of the UTC date), or when its period number `interest_periods` (3) starts,
  whichever comes first. A lapsing focus does not end it.

`sync_focus` then makes the graph's inferred `focus` and `interest` statements
match the rule (see its docstring for each case).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Final

from lucy.memory.models import (
    DEFAULT_USER_NAME,
    USER_ENTITY_ID,
    NewStatement,
    Observation,
    ObservationType,
    Origin,
    Statement,
    StatementKind,
)
from lucy.memory.policy import FocusPolicy
from lucy.memory.ports import GraphStore

log = logging.getLogger(__name__)

#: Observation types that count towards a focus or an interest.
COUNTING_TYPES: Final = (ObservationType.ASKED_ABOUT, ObservationType.MENTIONED)
#: The predicate linking a narrower topic to a broader one (`observing.PART_OF`).
PART_OF: Final = "part_of"
#: Predicates of the statements written here (subject: the user, object: the topic).
FOCUS_PREDICATE: Final = "focused_on"
INTEREST_PREDICATE: Final = "interested_in"
_PAGE: Final = 500


# --- The rule (pure) ------------------------------------------------------------


@dataclass(frozen=True)
class FocusPeriod:
    """One period during which a topic was a focus."""

    topic_id: int
    start: datetime
    """When the topic qualified (the observation that completed the burst)."""
    end: datetime | None
    """When it lapsed (`lapse` after `last_observed`), or None if current at `now`."""
    last_observed: datetime
    observations: tuple[Observation, ...]
    """The counting observations behind it: the qualifying window and the rest."""

    @property
    def turns(self) -> int:
        return len({o.turn_id for o in self.observations})

    @property
    def conversations(self) -> int:
        return len({o.conversation_start for o in self.observations})

    @property
    def weeks(self) -> set[tuple[int, int]]:
        return {iso_week(o.observed_at) for o in self.observations}

    def confidence(self, now: datetime, policy: FocusPolicy) -> float:
        """`start_confidence` halved every `half_life` since the last observation,
        counted up to `now`, or up to the end of a lapsed period."""
        at = now if self.end is None else min(now, self.end)
        return focus_confidence(self.last_observed, at, policy)


@dataclass(frozen=True)
class Interest:
    """A topic that became an interest."""

    topic_id: int
    start: datetime
    last_observed: datetime
    """The topic's latest counting observation (in a focus period or not)."""
    observations: tuple[Observation, ...]
    """Every observation of its focus periods (the statement's evidence)."""
    weeks: int
    """ISO weeks with observations in its focus periods (up to `now`)."""
    periods: int
    reason: str
    """"weeks" or "periods": which condition made it one first."""


@dataclass(frozen=True)
class TopicState:
    """What the rule says about one topic."""

    topic_id: int
    observations: int
    """Counting observations for the topic (its own and narrower topics')."""
    periods: tuple[FocusPeriod, ...]
    interest: Interest | None

    @property
    def current_focus(self) -> FocusPeriod | None:
        last = self.periods[-1] if self.periods else None
        return last if last is not None and last.end is None else None


def iso_week(at: datetime) -> tuple[int, int]:
    """The ISO (year, week) of `at`'s date."""
    year, week, _ = at.isocalendar()
    return year, week


def focus_confidence(last_observed: datetime, at: datetime, policy: FocusPolicy) -> float:
    """A focus's confidence at `at` given its last observation."""
    elapsed = max(0.0, (at - last_observed) / policy.half_life)
    return policy.start_confidence * math.pow(0.5, elapsed)


def broader_topics(topic_id: int, links: Mapping[int, Collection[int]]) -> list[int]:
    """`topic_id` and every topic reachable from it through `links` (narrower to
    broader), each once, in breadth-first order; cycles are cut."""
    seen = [topic_id]
    queue = [topic_id]
    while queue:
        for broader in sorted(links.get(queue.pop(0), ())):
            if broader not in seen:
                seen.append(broader)
                queue.append(broader)
    return seen


def counting_by_topic(
    observations: Iterable[Observation], links: Mapping[int, Collection[int]], now: datetime
) -> dict[int, list[Observation]]:
    """The counting observations at or before `now` per topic, each topic also
    getting those of its narrower topics, oldest first."""
    by_topic: dict[int, dict[int, Observation]] = {}
    for o in observations:
        if o.type not in COUNTING_TYPES or o.topic_id is None or o.observed_at > now:
            continue
        for topic in broader_topics(o.topic_id, links):
            by_topic.setdefault(topic, {})[o.id] = o
    return {
        topic: sorted(found.values(), key=lambda o: (o.observed_at, o.id))
        for topic, found in by_topic.items()
    }


def focus_periods(
    topic_id: int, observations: Sequence[Observation], policy: FocusPolicy, now: datetime
) -> list[FocusPeriod]:
    """The focus periods of one topic from its counting observations (oldest first)."""
    ordered = sorted(observations, key=lambda o: (o.observed_at, o.id))
    periods: list[FocusPeriod] = []
    current: list[Observation] = []
    start: datetime | None = None
    floor: datetime | None = None  # observations up to here belong to an earlier period

    def close(end: datetime | None) -> None:
        assert start is not None
        periods.append(
            FocusPeriod(
                topic_id=topic_id,
                start=start,
                end=end,
                last_observed=current[-1].observed_at,
                observations=tuple(current),
            )
        )

    for i, o in enumerate(ordered):
        t = o.observed_at
        if current:
            if t - current[-1].observed_at < policy.lapse:
                current.append(o)
                continue
            close(current[-1].observed_at + policy.lapse)
            floor = current[-1].observed_at
            current, start = [], None
        window = [
            p
            for p in ordered[: i + 1]
            if p.observed_at > t - policy.window and (floor is None or p.observed_at > floor)
        ]
        if (
            len({p.turn_id for p in window}) >= policy.min_turns
            and len({p.conversation_start for p in window}) >= policy.min_conversations
        ):
            current, start = window, t
    if current:
        last = current[-1].observed_at
        close(None if now - last < policy.lapse else last + policy.lapse)
    return periods


def interest_from(
    topic_id: int,
    periods: Sequence[FocusPeriod],
    observations: Sequence[Observation],
    policy: FocusPolicy,
) -> Interest | None:
    """The interest a topic's focus periods make, or None."""
    weeks: set[tuple[int, int]] = set()
    start: datetime | None = None
    reason = ""
    for number, period in enumerate(periods, start=1):
        if number == policy.interest_periods:
            start, reason = period.start, "periods"
            break
        for o in period.observations:
            weeks.add(iso_week(o.observed_at))
            if len(weeks) >= policy.interest_weeks:
                start, reason = max(o.observed_at, period.start), "weeks"
                break
        if start is not None:
            break
    if start is None:
        return None
    evidence = {o.id: o for p in periods for o in p.observations}
    return Interest(
        topic_id=topic_id,
        start=start,
        last_observed=max(o.observed_at for o in observations),
        observations=tuple(sorted(evidence.values(), key=lambda o: (o.observed_at, o.id))),
        weeks=len({w for p in periods for w in p.weeks}),
        periods=len(periods),
        reason=reason,
    )


def infer(
    observations: Iterable[Observation],
    links: Mapping[int, Collection[int]],
    now: datetime,
    policy: FocusPolicy | None = None,
) -> dict[int, TopicState]:
    """What the rule says about every topic with counting observations."""
    policy = policy or FocusPolicy()
    states: dict[int, TopicState] = {}
    for topic, counted in sorted(counting_by_topic(observations, links, now).items()):
        periods = focus_periods(topic, counted, policy, now)
        states[topic] = TopicState(
            topic_id=topic,
            observations=len(counted),
            periods=tuple(periods),
            interest=interest_from(topic, periods, counted, policy),
        )
    return states


# --- Keeping the graph in step --------------------------------------------------


@dataclass
class FocusSyncResult:
    """What one `sync_focus` run did, and the rule's result it applied."""

    now: datetime
    states: dict[int, TopicState] = field(default_factory=dict)
    created: list[int] = field(default_factory=list)
    updated: list[int] = field(default_factory=list)
    deleted: list[int] = field(default_factory=list)


async def part_of_links(graph: GraphStore, now: datetime) -> dict[int, set[int]]:
    """`part_of` statements current at `now`, as narrower topic -> broader topics."""
    links: dict[int, set[int]] = {}
    after: int | None = None
    while True:
        page = await graph.list_statements(current_only=False, after_id=after, limit=_PAGE)
        if not page:
            return links
        after = page[-1].id
        for s in page:
            if (
                s.predicate == PART_OF
                and s.object_id is not None
                and s.object_id != s.subject_id
                and s.is_current(now)
            ):
                links.setdefault(s.subject_id, set()).add(s.object_id)


def _overlaps(statement: Statement, start: datetime, end: datetime | None) -> bool:
    s_start = statement.valid_from or statement.recorded_at
    s_end = statement.invalid_at
    return (end is None or s_start < end) and (s_end is None or start < s_end)


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


async def sync_focus(
    graph: GraphStore, *, now: datetime, policy: FocusPolicy | None = None
) -> FocusSyncResult:
    """Make the inferred `focus` and `interest` statements match `infer` at `now`.

    - A focus period is one statement (user `focused_on` topic, kind focus,
      origin inferred): `valid_from` the period's start, `invalid_at` its end if
      lapsed, `last_observed_at` its last observation, confidence as the rule
      says, `evidence_count` its observations, sources their episodes. An
      existing statement is matched by start, else by overlapping time, and
      updated in place; a period with no match is created.
    - An interest is one statement per topic (user `interested_in` topic, kind
      interest, origin inferred), from the interest's start, with the topic's
      last counting observation, the episodes of its focus periods as sources,
      and `interest_confidence`, set again only when `last_observed_at` moves
      (in between, decay lowers it as for other inferences).
    - A current stated interest in the topic blocks the inferred one (an
      existing inferred one is deleted). Stated statements are never touched.
    - A focus or interest statement that was superseded or ended by something
      else (a correction) is left alone, and blocks recreating what it covers.
    - Every other inferred focus or interest the rule no longer supports
      (observations forgotten, merged, or a rebuild) is deleted, not closed, so
      the graph is what it would be had those observations never existed.
    """
    policy = policy or FocusPolicy()
    result = FocusSyncResult(now=now)
    links = await part_of_links(graph, now)
    observations = await graph.list_observations(
        types=COUNTING_TYPES, end=now + timedelta(microseconds=1)
    )
    states = infer(observations, links, now, policy)
    result.states = states

    mine = await graph.list_statements(
        subject_id=USER_ENTITY_ID,
        kinds=[StatementKind.FOCUS, StatementKind.INTEREST],
        current_only=False,
    )
    stated_interest = {
        s.object_id
        for s in mine
        if s.kind is StatementKind.INTEREST and s.origin is Origin.STATED and s.is_current(now)
    }
    derived = [
        s
        for s in mine
        if s.origin is Origin.INFERRED
        and s.object_id is not None
        and s.predicate in (FOCUS_PREDICATE, INTEREST_PREDICATE)
    ]
    topics = sorted(set(states) | {s.object_id for s in derived if s.object_id is not None})
    names = {e.id: e.name for e in await graph.get_entities(topics)}
    user = await graph.user_entity()
    user_name = user.name if user.name != DEFAULT_USER_NAME else "The user"

    def episodes_of(obs: Iterable[Observation]) -> list[int]:
        return sorted({episode for o in obs for episode in o.sources})

    for topic in topics:
        state = states.get(topic)
        mine_here = [s for s in derived if s.object_id == topic]
        focus_have = [s for s in mine_here if s.kind is StatementKind.FOCUS]
        interest_have = [s for s in mine_here if s.kind is StatementKind.INTEREST]
        name = names.get(topic)
        if name is None:  # the topic entity is gone; nothing can be said about it
            result.deleted += [s.id for s in mine_here if s.superseded_by is None]
            continue

        # Focus periods.
        corrected = [s for s in focus_have if s.superseded_by is not None]
        free = sorted(
            (s for s in focus_have if s.superseded_by is None),
            key=lambda s: (s.valid_from or s.recorded_at, s.id),
        )
        periods = list(state.periods) if state else []
        matched: dict[int, Statement] = {}
        for i, p in enumerate(periods):
            hit = next((s for s in free if s.valid_from == p.start), None)
            if hit is not None:
                matched[i] = hit
                free.remove(hit)
        for i, p in enumerate(periods):
            if i in matched:
                continue
            hit = next((s for s in free if _overlaps(s, p.start, p.end)), None)
            if hit is not None:
                matched[i] = hit
                free.remove(hit)
        result.deleted += [s.id for s in free]
        for i, p in enumerate(periods):
            confidence = p.confidence(now, policy)
            episodes = episodes_of(p.observations)
            have = matched.get(i)
            if have is None:
                if any(_overlaps(s, p.start, p.end) for s in corrected):
                    continue
                created = await graph.add_statement(
                    NewStatement(
                        subject_id=USER_ENTITY_ID,
                        predicate=FOCUS_PREDICATE,
                        object_id=topic,
                        text=f"{user_name} has been asking about {name} lately",
                        kind=StatementKind.FOCUS,
                        origin=Origin.INFERRED,
                        confidence=confidence,
                        valid_from=p.start,
                        invalid_at=p.end,
                        observed_at=p.last_observed,
                    ),
                    episodes,
                )
                if created.evidence_count != len(p.observations):
                    created = await _set(
                        graph,
                        created,
                        p.start,
                        p.end,
                        p.last_observed,
                        confidence,
                        len(p.observations),
                        episodes,
                    )
                result.created.append(created.id)
                continue
            if _differs(
                have, p.start, p.end, p.last_observed, confidence, len(p.observations), episodes
            ):
                await _set(
                    graph,
                    have,
                    p.start,
                    p.end,
                    p.last_observed,
                    confidence,
                    len(p.observations),
                    episodes,
                )
                result.updated.append(have.id)

        # Interest.
        interest = state.interest if state else None
        blocked = topic in stated_interest or any(
            s.superseded_by is not None or not s.is_current(now) for s in interest_have
        )
        live = [s for s in interest_have if s.superseded_by is None and s.is_current(now)]
        if interest is None or blocked:
            result.deleted += [s.id for s in live]
            continue
        keep, extra = (live[0], live[1:]) if live else (None, [])
        result.deleted += [s.id for s in extra]
        episodes = episodes_of(interest.observations)
        count = max(1, len(interest.observations))
        if keep is None:
            created = await graph.add_statement(
                NewStatement(
                    subject_id=USER_ENTITY_ID,
                    predicate=INTEREST_PREDICATE,
                    object_id=topic,
                    text=f"{user_name} is interested in {name}",
                    kind=StatementKind.INTEREST,
                    origin=Origin.INFERRED,
                    confidence=policy.interest_confidence,
                    valid_from=interest.start,
                    observed_at=interest.last_observed,
                ),
                episodes,
            )
            if created.evidence_count != count:
                created = await _set(
                    graph,
                    created,
                    interest.start,
                    None,
                    interest.last_observed,
                    created.confidence,
                    count,
                    episodes,
                )
            result.created.append(created.id)
            continue
        confidence = (
            keep.confidence
            if keep.last_observed_at == interest.last_observed
            else policy.interest_confidence
        )
        if _differs(
            keep, interest.start, None, interest.last_observed, confidence, count, episodes
        ):
            await _set(
                graph,
                keep,
                interest.start,
                None,
                interest.last_observed,
                confidence,
                count,
                episodes,
            )
            result.updated.append(keep.id)

    if result.deleted:
        await graph.delete_derived_statements(result.deleted)
    if result.created or result.updated or result.deleted:
        log.info(
            "focus: %d created, %d updated, %d deleted (%d topic(s) with counting observations)",
            len(result.created),
            len(result.updated),
            len(result.deleted),
            len(states),
        )
    return result


def _differs(
    s: Statement,
    start: datetime,
    end: datetime | None,
    last: datetime,
    confidence: float,
    evidence: int,
    episodes: list[int],
) -> bool:
    return (
        s.valid_from != start
        or s.invalid_at != end
        or s.last_observed_at != last
        or not _same(s.confidence, confidence)
        or s.evidence_count != max(1, evidence)
        or s.sources != episodes
    )


async def _set(
    graph: GraphStore,
    s: Statement,
    start: datetime,
    end: datetime | None,
    last: datetime,
    confidence: float,
    evidence: int,
    episodes: list[int],
) -> Statement:
    return await graph.update_derived_statement(
        s.id,
        valid_from=start,
        invalid_at=end,
        last_observed_at=last,
        confidence=confidence,
        evidence_count=evidence,
        episode_ids=episodes,
    )
