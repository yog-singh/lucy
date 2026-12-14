"""Conversations: runs of turns close together in time (ADR 0030 section 2).

A conversation is a run of turns in one session where each turn starts less
than `gap` after the previous one ended. A turn starts at its first episode and
ends at its last (usually its `turn_ended`); episodes without a turn id count as
turns of their own. A conversation is *closed* once a later turn of the session
starts `gap` or more after its last turn ended, or once `gap` has passed since
then by the caller's clock. Learning waits for that (`Extractor.ready_turns`),
so it sees the whole conversation.

`conversation_of` reads the session's episodes around a turn in batches, so a
conversation costs a few queries however long the log is.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

from lucy.memory.models import EpisodeRecord
from lucy.memory.ports import GraphStore

#: Episodes read per query while looking for the ends of a conversation.
BATCH: Final = 200
#: Episodes read around one turn at most; a longer run is cut there.
MAX_EPISODES: Final = 5000


def span_key(record: EpisodeRecord) -> str:
    """The key of the turn `record` belongs to (as `extraction.turn_key`)."""
    turn_id = record.event.turn_id
    return f"turn:{turn_id}" if turn_id is not None else f"episode:{record.id}"


@dataclass(frozen=True)
class TurnSpan:
    """One turn: every episode of it (all types), oldest first, and its time span."""

    key: str
    turn_id: str | None
    episodes: list[EpisodeRecord]

    @property
    def start(self) -> datetime:
        return min(r.event.ts for r in self.episodes)

    @property
    def end(self) -> datetime:
        return max(r.event.ts for r in self.episodes)


@dataclass(frozen=True)
class Conversation:
    """The turns of one conversation, oldest first, and whether it is closed."""

    session_id: str
    turns: list[TurnSpan]
    closed: bool

    @property
    def start(self) -> datetime:
        """The start of its first turn: the same for every turn, so it identifies it."""
        return self.turns[0].start

    @property
    def end(self) -> datetime:
        """The end of its last turn."""
        return self.turns[-1].end

    @property
    def key(self) -> str:
        """A stable identifier, without spaces: `session@start`."""
        return f"{self.session_id}@{self.start.isoformat()}"

    def span(self, key: str) -> TurnSpan | None:
        return next((t for t in self.turns if t.key == key), None)


def segment(episodes: Sequence[EpisodeRecord]) -> list[TurnSpan]:
    """`episodes` grouped into turns, ordered by start."""
    groups: dict[str, list[EpisodeRecord]] = {}
    for record in sorted(episodes, key=lambda r: r.id):
        groups.setdefault(span_key(record), []).append(record)
    spans = [TurnSpan(key, group[0].event.turn_id, group) for key, group in groups.items()]
    return sorted(spans, key=lambda s: (s.start, s.episodes[0].id))


def _breaks(before: TurnSpan, after: TurnSpan, gap: timedelta) -> bool:
    return after.start - before.end >= gap


async def conversation_of(
    graph: GraphStore, record: EpisodeRecord, gap: timedelta, now: datetime
) -> Conversation:
    """The conversation of the turn `record` belongs to, closed or not at `now`."""
    turn_id = record.event.turn_id
    own = await graph.turn_episodes(turn_id, types=None) if turn_id is not None else []
    window = {r.id: r for r in own or [record]}
    target = span_key(record)
    back_done = fwd_done = False
    while True:
        spans = segment(list(window.values()))
        index = next(i for i, s in enumerate(spans) if s.key == target)
        first = next((i for i in range(index, 0, -1) if _breaks(spans[i - 1], spans[i], gap)), None)
        last = next(
            (i for i in range(index, len(spans) - 1) if _breaks(spans[i], spans[i + 1], gap)),
            None,
        )
        full = len(window) >= MAX_EPISODES
        if first is None and not back_done and not full:
            more = await graph.episodes_before(min(window), BATCH, types=None)
            back_done = len(more) < BATCH
            window.update((r.id, r) for r in more)
            continue
        if last is None and not fwd_done and not full:
            more = await graph.episodes_after(max(window), BATCH, types=None)
            fwd_done = len(more) < BATCH
            window.update((r.id, r) for r in more)
            continue
        break
    turns = spans[first or 0 : (len(spans) if last is None else last + 1)]
    closed = last is not None or now - turns[-1].end >= gap
    return Conversation(record.event.session_id, turns, closed)
