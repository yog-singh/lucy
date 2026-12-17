"""Suggestions: things Lucy brings up herself (ADR 0030 section 6), the model, the
`SuggestionStore` port and their delivery as proactive turns (ADR 0020).

A suggestion is written by the daily maintenance pass on the local model
(`lucy.memory.suggesting`) and waits as PENDING until it is said or expires.
It is said only at the start of a conversation (`conversation_start`), as a
proactive turn with code-authored text, the same way a reminder is: the client
asks at a moment it knows is idle (`fire`), the orchestrator's turn calls
`handle` (the "suggestion" timer handler), says the words and then marks the
suggestion delivered with the turn's id.

A question (ADR 0030 section 7, `lucy.memory.asking`) is a row of kind
`question` in the same queue and is delivered the same way, in the same daily
slot.

Claiming works like a reminder's, without a separate status: `claim_next`
stamps `claimed_by` and `claimed_at` on a PENDING row in one statement that also
checks the daily budget and the weekly question limit, so two processes on one
database cannot both say one on the same local day. A claim older than the lease
no longer counts. Which row takes the slot: a dated suggestion first; otherwise
the kind not said last (a question after a suggestion, a suggestion after a
question, a suggestion when nothing was said yet), then the earliest expiry. A
question is skipped when `questions_per_week` were delivered in the last 7 days,
and a kind is skipped while it is paused (`paused_until`), so a suggestion may
still take the slot.

Feedback (ADR 0030 section 8, `lucy.memory.feedback`): each delivered row gets a
`reaction` once. `topic_cooloff` and `paused_until` derive what follows from the
stored reactions alone, so a restart gives the same answer.

`ProactiveService` puts reminders and suggestions behind the interface the
clients already drive (`wait_due`, `fire`, `poll`): a due reminder always goes
first and alone.

Everything here is storage-agnostic; the SQLite store lives in `lucy.memory`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from enum import StrEnum
from typing import Final, Protocol, runtime_checkable

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from lucy.core.confirm import open_request
from lucy.core.events import (
    AnyEvent,
    AssistantMessage,
    NotLearned,
    TimerFired,
    TurnEnded,
    TurnWith,
    UserMessage,
)
from lucy.core.reminders import DEFAULT_LEASE, POLL_SECONDS, TimerReply, default_owner

logger = logging.getLogger(__name__)

SUGGESTION_TIMER: Final = "suggestion"
"""`TimerFired.name` of a suggestion delivery."""


class SuggestionKind(StrEnum):
    SUGGESTION = "suggestion"
    QUESTION = "question"
    """A question Lucy asks to learn (ADR 0030 section 7)."""


class Reaction(StrEnum):
    """How the user took a delivered item (ADR 0030 section 8)."""

    ANSWERED = "answered"
    """A user turn in the same session within the window after it."""
    IGNORED = "ignored"
    """No user turn within the window."""
    DECLINED = "declined"
    """That user turn was a plain refusal ("no", "not now", "no thanks") and nothing else."""
    INTERRUPTED = "interrupted"
    """Its playback was cut short."""


NEGATIVE: Final = frozenset({Reaction.IGNORED, Reaction.DECLINED, Reaction.INTERRUPTED})


class SuggestionTrigger(StrEnum):
    CONVERSATION_START = "conversation_start"
    """Said at the start of a conversation."""
    ON_DATE = "on_date"
    """Said at the start of a conversation on or after `not_before` (a local date)."""


class SuggestionStatus(StrEnum):
    PENDING = "pending"
    DELIVERED = "delivered"
    EXPIRED = "expired"
    SUPPRESSED = "suppressed"
    """A standing instruction asks Lucy not to talk about its topic."""
    DROPPED = "dropped"
    """Dropped by the user (`lucy memory suggestions --drop`), or its statements
    stopped being current before it was said."""


class NewSuggestion(BaseModel):
    """A suggestion to store."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)
    topic_id: int | None = None
    statement_ids: tuple[int, ...] = Field(min_length=1)
    """The statements it rests on: forgetting any of them deletes it."""
    trigger: SuggestionTrigger = SuggestionTrigger.CONVERSATION_START
    not_before: date | None = None
    expires_at: AwareDatetime
    kind: SuggestionKind = SuggestionKind.SUGGESTION


class Suggestion(BaseModel):
    """One suggestion, as stored. Times are UTC; `not_before` is a local date."""

    model_config = ConfigDict(frozen=True)

    id: int
    kind: SuggestionKind
    text: str
    topic_id: int | None
    statement_ids: tuple[int, ...]
    trigger: SuggestionTrigger
    not_before: date | None
    expires_at: AwareDatetime
    status: SuggestionStatus
    created_at: AwareDatetime
    updated_at: AwareDatetime
    claimed_by: str | None = None
    claimed_at: AwareDatetime | None = None
    delivered_at: AwareDatetime | None = None
    delivered_session: str | None = None
    delivered_turn: str | None = None
    """The turn that said it: the user's reaction is the next user turn after it."""
    reaction: Reaction | None = None
    reacted_at: AwareDatetime | None = None


@runtime_checkable
class SuggestionStore(Protocol):
    """Durable suggestions. `claim_next` must be atomic across connections and processes."""

    async def add(self, new: NewSuggestion) -> Suggestion: ...

    async def get(self, suggestion_id: int) -> Suggestion | None: ...

    async def list(
        self,
        *,
        statuses: Sequence[SuggestionStatus] | None = None,
        since: datetime | None = None,
        limit: int | None = None,
    ) -> list[Suggestion]:
        """Newest first; `since` keeps rows created or delivered at or after it."""
        ...

    async def counts(self) -> dict[SuggestionStatus, int]: ...

    async def set_status(self, ids: Sequence[int], status: SuggestionStatus) -> list[Suggestion]:
        """Move PENDING rows among `ids` to `status`; returns those changed."""
        ...

    async def expire(self, now: datetime) -> int:
        """Mark PENDING rows whose expiry is at or before `now` EXPIRED; how many."""
        ...

    async def has_ready(self, now: datetime, today: date) -> bool:
        """Whether some PENDING, unexpired, unclaimed (or lapsed) row may be said today."""
        ...

    async def delivered_since(self, since: datetime) -> int:
        """How many were delivered at or after `since`."""
        ...

    async def claim_next(
        self,
        now: datetime,
        today: date,
        day_start: datetime,
        owner: str,
        *,
        per_day: int = 1,
        lease: timedelta = DEFAULT_LEASE,
        kinds: Collection[SuggestionKind] | None = None,
        questions_per_week: int = 2,
    ) -> Suggestion | None:
        """Claim one PENDING row of `kinds` (default all) that may be said `today`,
        unless `per_day` were already delivered since `day_start` or are claimed by
        a live claim; a question only while fewer than `questions_per_week` were
        delivered (or are claimed) in the 7 days before `now`. Atomic. Order: see
        the module docstring."""
        ...

    async def set_reaction(
        self, suggestion_id: int, reaction: Reaction, at: datetime
    ) -> Suggestion | None:
        """Record the reaction of a DELIVERED row that has none yet; None otherwise."""
        ...

    async def begin_delivery(self, suggestion_id: int, owner: str) -> Suggestion | None:
        """Renew `owner`'s claim; the row if it is still PENDING and `owner`'s."""
        ...

    async def release(self, suggestion_id: int, owner: str) -> None:
        """Give up `owner`'s claim (nothing was said)."""
        ...

    async def mark_delivered(
        self, suggestion_id: int, owner: str, session_id: str | None, turn_id: str | None
    ) -> Suggestion | None: ...


# --- Feedback ---------------------------------------------------------------------


@dataclass(frozen=True)
class FeedbackPolicy:
    """How reactions shape what follows (ADR 0030 section 8). Starting values chosen
    without data; overridable in `[suggestions]`."""

    window: timedelta = timedelta(minutes=2)
    """A user turn within this long after delivery is an answer; none is "ignored"."""
    cooloff: timedelta = timedelta(days=7)
    """No new item on a topic that had one delivered this long ago or less."""
    max_cooloff: timedelta = timedelta(days=56)
    """The cool-off doubles after each ignored, declined or interrupted item on a
    topic in a row (14, 28, 56 days), up to this."""
    pause_after: int = 3
    """This many items of one kind in a row ignored, declined or interrupted pause
    that kind (0: never)."""
    pause: timedelta = timedelta(days=14)
    """How long a pause lasts, from the delivery of the last of those items."""
    question_repeat: timedelta = timedelta(days=30)
    """No question on a topic or statement that was asked about this long ago or less."""
    questions_per_week: int = 2
    """At most this many questions delivered in any 7 days (0: no questions)."""


def _delivered(rows: Iterable[Suggestion]) -> list[Suggestion]:
    """Delivered rows, latest first."""
    done = [s for s in rows if s.delivered_at is not None]
    return sorted(done, key=lambda s: (s.delivered_at, s.id), reverse=True)


def topic_cooloff(
    delivered: Iterable[Suggestion], topic_id: int, policy: FeedbackPolicy
) -> timedelta:
    """The cool-off of `topic_id`: the default, doubled for each ignored, declined or
    interrupted item on it since the last answered one (capped). Items with no
    reaction yet are passed over."""
    misses = 0
    for row in _delivered(s for s in delivered if s.topic_id == topic_id):
        if row.reaction is None:
            continue
        if row.reaction not in NEGATIVE:
            break
        misses += 1
    if misses == 0:
        return policy.cooloff
    return min(policy.cooloff * 2 ** min(misses, 16), policy.max_cooloff)


def cooling_topics(
    delivered: Iterable[Suggestion], now: datetime, policy: FeedbackPolicy
) -> set[int]:
    """Topics whose latest delivered item (of either kind) is within its cool-off."""
    rows = _delivered(delivered)
    latest: dict[int, datetime] = {}
    for row in rows:
        if row.topic_id is not None and row.topic_id not in latest:
            latest[row.topic_id] = row.delivered_at  # type: ignore[assignment]
    return {t for t, at in latest.items() if now - at <= topic_cooloff(rows, t, policy)}


def paused_until(
    delivered: Iterable[Suggestion],
    kind: SuggestionKind,
    now: datetime,
    policy: FeedbackPolicy,
) -> datetime | None:
    """When the pause of `kind` ends, if it is paused at `now`: the last
    `pause_after` items of `kind` with a reaction were all ignored, declined or
    interrupted, and the latest was delivered less than `pause` ago."""
    if policy.pause_after < 1:
        return None
    rows = [s for s in _delivered(delivered) if s.kind == kind and s.reaction is not None]
    last = rows[: policy.pause_after]
    if len(last) < policy.pause_after or any(s.reaction not in NEGATIVE for s in last):
        return None
    until = last[0].delivered_at + policy.pause  # type: ignore[operator]
    return until if until > now else None


def paused_kinds(
    delivered: Iterable[Suggestion], now: datetime, policy: FeedbackPolicy
) -> dict[SuggestionKind, datetime]:
    """Every paused kind with the end of its pause."""
    rows = list(delivered)
    found = {k: paused_until(rows, k, now, policy) for k in SuggestionKind}
    return {k: v for k, v in found.items() if v is not None}


# --- When one may be said ----------------------------------------------------------


@dataclass(frozen=True)
class QuietHours:
    """Local times between which nothing is suggested; `start == end` means none."""

    start: time = time(22, 0)
    end: time = time(8, 0)

    def __contains__(self, moment: time) -> bool:
        if self.start == self.end:
            return False
        if self.start < self.end:
            return self.start <= moment < self.end
        return moment >= self.start or moment < self.end


START_WINDOW: Final = timedelta(minutes=2)
"""How long after the first turn of a conversation ended it still counts as its start."""

_CONTENT = (UserMessage, AssistantMessage, TimerFired, TurnEnded)


def conversation_start(
    episodes: Sequence[AnyEvent],
    now: datetime,
    gap: timedelta,
    window: timedelta = START_WINDOW,
) -> bool:
    """Whether `now` is the start of a conversation: the session's latest user turn
    came after a quiet spell of at least `gap` (or is the session's first), it has
    ended, at most `window` ago, and nothing was said after it (no other turn, no
    proactive turn). At wake without a request, nothing has been said yet, so this
    is False; the request that follows makes it True."""
    last = next((e for e in reversed(episodes) if isinstance(e, UserMessage)), None)
    if last is None or last.turn_id is None:
        return False
    index = max(i for i, e in enumerate(episodes) if e.id == last.id)
    ended: TurnEnded | None = None
    for event in episodes[index + 1 :]:
        if isinstance(event, TimerFired):
            return False
        if isinstance(event, TurnEnded) and event.turn_id == last.turn_id:
            ended = event
    if ended is None or now - ended.ts > window:
        return False
    before = next(
        (
            e
            for e in reversed(episodes[:index])
            if isinstance(e, _CONTENT) and e.turn_id != last.turn_id
        ),
        None,
    )
    return before is None or last.ts - before.ts >= gap


def blocked_by_turn(episodes: Sequence[AnyEvent]) -> str | None:
    """Why the latest user turn forbids a suggestion: a guest's turn (ADR 0027) or a
    `--no-learn` turn; None when it does not."""
    last = next((e for e in reversed(episodes) if isinstance(e, UserMessage)), None)
    if last is None or last.turn_id is None:
        return None
    for event in episodes:
        if event.turn_id != last.turn_id:
            continue
        if isinstance(event, TurnWith) and event.role != "owner":
            return "guest"
        if isinstance(event, NotLearned):
            return "no-learn"
    return None


Vet = Callable[[Suggestion], Awaitable[bool]]
"""Checks a claimed suggestion just before it is said (suppressed, statements still
current); False drops it. Marking it suppressed or dropped is the vet's job."""


def _utc_now() -> datetime:
    return datetime.now(UTC)


class SuggestionService:
    """Delivers pending suggestions as proactive turns (see the module docstring).

    `fire(session_id)` returns a `TimerFired` only when all hold: outside quiet
    hours, at the start of a conversation (`conversation_start`), no confirmation
    question open, the latest user turn neither a guest's nor `--no-learn`, and the
    store grants a claim within the daily budget (and, for a question, the weekly
    limit) of a kind that is not paused. Questions go through exactly the same
    path. `handle` is the "suggestion" timer handler."""

    def __init__(
        self,
        store: SuggestionStore,
        episodes: _EpisodeLog,
        *,
        conversation_gap: timedelta,
        clock: Callable[[], datetime] = _utc_now,
        zone: tzinfo | None = None,
        quiet: QuietHours | None = None,
        per_day: int = 1,
        feedback: FeedbackPolicy | None = None,
        vet: Vet | None = None,
        owner: str | None = None,
        lease: timedelta = DEFAULT_LEASE,
        poll: float = POLL_SECONDS,
        window: timedelta = START_WINDOW,
        history_limit: int = 200,
    ) -> None:
        self.store = store
        self._episodes = episodes
        self._gap = conversation_gap
        self._clock = clock
        self._zone = zone
        self.quiet = quiet or QuietHours()
        self.per_day = per_day
        self.feedback = feedback or FeedbackPolicy()
        self._vet = vet
        self.owner = owner or default_owner()
        self.lease = lease
        self.poll = poll
        self._window = window
        self._history_limit = history_limit
        self._backoff_until: datetime | None = None

    def _local(self, now: datetime) -> datetime:
        return now.astimezone(self._zone) if self._zone is not None else now.astimezone()

    def day(self, now: datetime) -> tuple[date, datetime]:
        """The local date of `now` and the instant that day began."""
        local = self._local(now)
        start = datetime.combine(local.date(), time(0), tzinfo=local.tzinfo)
        return local.date(), start.astimezone(UTC)

    async def ready(self) -> bool:
        """Whether one could be said now, as far as the store can tell (no session)."""
        now = self._clock()
        if self._local(now).time() in self.quiet:
            return False
        today, start = self.day(now)
        if await self.store.delivered_since(start) >= self.per_day:
            return False
        return await self.store.has_ready(now, today)

    async def wait_due(self) -> None:
        """Return when a suggestion could be said (checks every `poll` seconds, and
        waits `poll` after a `fire` that gave nothing)."""
        while True:
            now = self._clock()
            if self._backoff_until is not None and now < self._backoff_until:
                await asyncio.sleep(min((self._backoff_until - now).total_seconds(), self.poll))
                continue
            self._backoff_until = None
            if await self.ready():
                return
            await asyncio.sleep(self.poll)

    async def fire(self, session_id: str) -> TimerFired | None:
        """Claim a suggestion for a proactive turn of `session_id`, or None (see the
        class docstring). Call it only when the client is idle."""
        now = self._clock()
        self._backoff_until = now + timedelta(seconds=self.poll)
        if self._local(now).time() in self.quiet:
            return None
        episodes = await self._episodes.recent_episodes(session_id, self._history_limit)
        if open_request(episodes, now) is not None:
            return None
        if blocked_by_turn(episodes) is not None:
            return None
        if not conversation_start(episodes, now, self._gap, self._window):
            return None
        today, start = self.day(now)
        delivered = await self.store.list(statuses=[SuggestionStatus.DELIVERED])
        paused = paused_kinds(delivered, now, self.feedback)
        kinds = [k for k in SuggestionKind if k not in paused]
        if not kinds:
            return None
        claimed = await self.store.claim_next(
            now,
            today,
            start,
            self.owner,
            per_day=self.per_day,
            lease=self.lease,
            kinds=kinds,
            questions_per_week=self.feedback.questions_per_week,
        )
        if claimed is None:
            return None
        self._backoff_until = None
        return TimerFired(
            session_id=session_id,
            name=SUGGESTION_TIMER,
            payload={"id": claimed.id, "owner": self.owner, "kind": claimed.kind.value},
        )

    async def handle(self, event: TimerFired, turn_id: str) -> TimerReply | None:
        """The "suggestion" timer handler: its text, or None when the claim is lost
        or the vet drops it."""
        suggestion_id = event.payload.get("id")
        owner = event.payload.get("owner")
        if not isinstance(suggestion_id, int) or not isinstance(owner, str):
            logger.warning("suggestion timer %s has no id or owner", event.id)
            return None
        row = await self.store.begin_delivery(suggestion_id, owner)
        if row is None:
            return None
        if self._vet is not None and not await self._vet(row):
            await self.store.release(suggestion_id, owner)
            return None

        async def delivered() -> None:
            await self.store.mark_delivered(suggestion_id, owner, event.session_id, turn_id)

        return TimerReply(text=row.text, delivered=delivered)


class _EpisodeLog(Protocol):
    async def recent_episodes(self, session_id: str, limit: int) -> list[AnyEvent]: ...


class _Source(Protocol):
    poll: float

    async def wait_due(self) -> None: ...

    async def fire(self, session_id: str) -> TimerFired | None: ...


class _Reminders(_Source, Protocol):
    async def due_now(self) -> bool: ...


class ProactiveService:
    """Reminders and suggestions behind one `wait_due` / `fire` for the clients.

    `fire` tries reminders first: when one is due it is fired alone, and a
    suggestion is never put in the same turn. A suggestion's own rules
    (`SuggestionService.fire`) then keep it out of the conversation the reminder
    was said in."""

    def __init__(self, reminders: _Reminders | None, suggestions: _Source | None) -> None:
        if reminders is None and suggestions is None:
            raise ValueError("ProactiveService needs reminders or suggestions")
        self.reminders = reminders
        self.suggestions = suggestions

    @property
    def poll(self) -> float:
        return min(s.poll for s in (self.reminders, self.suggestions) if s is not None)

    async def wait_due(self) -> None:
        sources = [s for s in (self.reminders, self.suggestions) if s is not None]
        if len(sources) == 1:
            await sources[0].wait_due()
            return
        tasks = [asyncio.ensure_future(s.wait_due()) for s in sources]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def fire(self, session_id: str) -> TimerFired | None:
        if self.reminders is not None and await self.reminders.due_now():
            return await self.reminders.fire(session_id)
        if self.suggestions is not None:
            return await self.suggestions.fire(session_id)
        return None
