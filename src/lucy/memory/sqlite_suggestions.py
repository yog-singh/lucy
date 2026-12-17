"""SQLite implementation of the `SuggestionStore` port (`lucy.core.suggestions`).

Suggestions live in the `suggestions` table (migration 10) of the memory file, on
a connection of their own in autocommit mode, like reminders
(`lucy.memory.sqlite_reminders`). `claim_next` is one statement, so the daily
budget and the weekly question limit hold across connections and processes;
the order in which rows take the slot is in `lucy.core.suggestions`. The statements a suggestion
rests on are in `suggestion_statements`; a trigger deletes the suggestion when
one of them is deleted.

Timestamps are fixed-width UTC ISO 8601 text, so comparing the text compares the
instants; `not_before` is a local date as `YYYY-MM-DD`.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable, Collection, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import aiosqlite

from lucy.core.reminders import DEFAULT_LEASE
from lucy.core.suggestions import (
    NewSuggestion,
    Reaction,
    Suggestion,
    SuggestionKind,
    SuggestionStatus,
    SuggestionTrigger,
)
from lucy.memory.db import open_database

_COLUMNS = (
    "s.id, s.kind, s.text, s.topic_id, s.trigger_type, s.not_before, s.expires_at, s.status,"
    " s.created_at, s.updated_at, s.claimed_by, s.claimed_at, s.delivered_at,"
    " s.delivered_session, s.delivered_turn, s.reaction, s.reacted_at,"
    " (SELECT json_group_array(statement_id) FROM"
    "   (SELECT statement_id FROM suggestion_statements WHERE suggestion_id = s.id"
    "    ORDER BY statement_id))"
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _ts(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError(f"naive datetime {value!r}; suggestion times must be timezone-aware")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def _dt(value: str | None) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def _suggestion(row: Any) -> Suggestion:
    return Suggestion(
        id=row[0],
        kind=SuggestionKind(row[1]),
        text=row[2],
        topic_id=row[3],
        trigger=SuggestionTrigger(row[4]),
        not_before=None if row[5] is None else date.fromisoformat(row[5]),
        expires_at=datetime.fromisoformat(row[6]),
        status=SuggestionStatus(row[7]),
        created_at=datetime.fromisoformat(row[8]),
        updated_at=datetime.fromisoformat(row[9]),
        claimed_by=row[10],
        claimed_at=_dt(row[11]),
        delivered_at=_dt(row[12]),
        delivered_session=row[13],
        delivered_turn=row[14],
        reaction=None if row[15] is None else Reaction(row[15]),
        reacted_at=_dt(row[16]),
        statement_ids=tuple(json.loads(row[17] or "[]")),
    )


class SQLiteSuggestionStore:
    """Suggestions in the Lucy SQLite file. Connects lazily; safe to share between
    coroutines. `clock` stamps `created_at`, `updated_at` and renewed claims."""

    def __init__(
        self, path: str | os.PathLike[str], *, clock: Callable[[], datetime] = _utc_now
    ) -> None:
        self.path = Path(path)
        self._clock = clock
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()
        self._statement_lock = asyncio.Lock()

    async def _connection(self) -> aiosqlite.Connection:
        if self._conn is not None:
            return self._conn
        async with self._lock:
            if self._conn is None:
                self._conn = await open_database(self.path)
            return self._conn

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                conn, self._conn = self._conn, None
                await conn.close()

    async def __aenter__(self) -> Self:
        await self._connection()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def _run(self, sql: str, params: Sequence[Any] = ()) -> list[Any]:
        conn = await self._connection()
        async with self._statement_lock:
            async with conn.execute(sql, params) as cursor:
                return list(await cursor.fetchall())

    async def _rows(self, ids: Sequence[int]) -> list[Suggestion]:
        if not ids:
            return []
        rows = await self._run(
            f"SELECT {_COLUMNS} FROM suggestions s"
            " WHERE s.id IN (SELECT value FROM json_each(?)) ORDER BY s.id",
            (json.dumps(list(ids)),),
        )
        return [_suggestion(r) for r in rows]

    async def add(self, new: NewSuggestion) -> Suggestion:
        now = _ts(self._clock())
        conn = await self._connection()
        async with self._statement_lock:
            await conn.execute("BEGIN IMMEDIATE")
            try:
                async with conn.execute(
                    "INSERT INTO suggestions (kind, text, topic_id, trigger_type, not_before,"
                    " expires_at, status, created_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?) RETURNING id",
                    (
                        new.kind.value,
                        new.text,
                        new.topic_id,
                        new.trigger.value,
                        None if new.not_before is None else new.not_before.isoformat(),
                        _ts(new.expires_at),
                        now,
                        now,
                    ),
                ) as cursor:
                    (suggestion_id,) = await cursor.fetchone()  # type: ignore[misc]
                await conn.executemany(
                    "INSERT OR IGNORE INTO suggestion_statements (suggestion_id, statement_id)"
                    " VALUES (?, ?)",
                    [(suggestion_id, sid) for sid in new.statement_ids],
                )
                await conn.execute("COMMIT")
            except BaseException:
                await conn.execute("ROLLBACK")
                raise
        (row,) = await self._rows([suggestion_id])
        return row

    async def get(self, suggestion_id: int) -> Suggestion | None:
        rows = await self._rows([suggestion_id])
        return rows[0] if rows else None

    async def list(
        self,
        *,
        statuses: Sequence[SuggestionStatus] | None = None,
        since: datetime | None = None,
        limit: int | None = None,
    ) -> list[Suggestion]:
        where, params = ["1"], []
        if statuses is not None:
            where.append("s.status IN (SELECT value FROM json_each(?))")
            params.append(json.dumps([SuggestionStatus(s).value for s in statuses]))
        if since is not None:
            where.append("(s.created_at >= ? OR s.delivered_at >= ?)")
            params += [_ts(since), _ts(since)]
        params.append(-1 if limit is None else limit)
        rows = await self._run(
            f"SELECT {_COLUMNS} FROM suggestions s WHERE {' AND '.join(where)}"
            " ORDER BY s.id DESC LIMIT ?",
            params,
        )
        return [_suggestion(r) for r in rows]

    async def counts(self) -> dict[SuggestionStatus, int]:
        rows = await self._run("SELECT status, count(*) FROM suggestions GROUP BY status")
        counts = dict.fromkeys(SuggestionStatus, 0)
        for status, count in rows:
            counts[SuggestionStatus(status)] = count
        return counts

    async def set_status(self, ids: Sequence[int], status: SuggestionStatus) -> list[Suggestion]:
        rows = await self._run(
            "UPDATE suggestions SET status = ?, updated_at = ?, claimed_by = NULL,"
            " claimed_at = NULL WHERE status = 'pending'"
            " AND id IN (SELECT value FROM json_each(?)) RETURNING id",
            (SuggestionStatus(status).value, _ts(self._clock()), json.dumps(list(ids))),
        )
        return await self._rows([r[0] for r in rows])

    async def expire(self, now: datetime) -> int:
        rows = await self._run(
            "UPDATE suggestions SET status = 'expired', updated_at = ?"
            " WHERE status = 'pending' AND expires_at <= ? RETURNING id",
            (_ts(now), _ts(now)),
        )
        return len(rows)

    async def has_ready(self, now: datetime, today: date) -> bool:
        rows = await self._run(
            "SELECT EXISTS (SELECT 1 FROM suggestions WHERE status = 'pending'"
            " AND expires_at > ? AND (not_before IS NULL OR not_before <= ?))",
            (_ts(now), today.isoformat()),
        )
        return bool(rows[0][0])

    async def delivered_since(self, since: datetime) -> int:
        rows = await self._run(
            "SELECT count(*) FROM suggestions WHERE status = 'delivered' AND delivered_at >= ?",
            (_ts(since),),
        )
        return int(rows[0][0])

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
        # One statement: the write lock is taken before the budget is read, so two
        # processes cannot both claim within one day's budget or the week's questions.
        cut = _ts(now - lease)
        chosen = kinds if kinds is not None else list(SuggestionKind)
        allowed = [SuggestionKind(k).value for k in chosen]
        rows = await self._run(
            "UPDATE suggestions SET claimed_by = ?, claimed_at = ?, updated_at = ?"
            " WHERE id = (SELECT id FROM suggestions WHERE status = 'pending'"
            "   AND expires_at > ? AND (not_before IS NULL OR not_before <= ?)"
            "   AND (claimed_at IS NULL OR claimed_at <= ?)"
            "   AND kind IN (SELECT value FROM json_each(?))"
            "   AND (kind <> 'question' OR (SELECT count(*) FROM suggestions WHERE"
            "     kind = 'question' AND ((status = 'delivered' AND delivered_at >= ?)"
            "     OR (status = 'pending' AND claimed_at > ?))) < ?)"
            "   ORDER BY trigger_type = 'on_date' DESC,"
            "     kind = COALESCE((SELECT CASE kind WHEN 'question' THEN 'suggestion'"
            "       ELSE 'question' END FROM suggestions WHERE status = 'delivered'"
            "       ORDER BY delivered_at DESC, id DESC LIMIT 1), 'suggestion') DESC,"
            "     expires_at, id LIMIT 1)"
            " AND (SELECT count(*) FROM suggestions WHERE"
            "   (status = 'delivered' AND delivered_at >= ?)"
            "   OR (status = 'pending' AND claimed_at > ?)) < ?"
            " RETURNING id",
            (
                owner,
                _ts(now),
                _ts(now),
                _ts(now),
                today.isoformat(),
                cut,
                json.dumps(allowed),
                _ts(now - timedelta(days=7)),
                cut,
                questions_per_week,
                _ts(day_start),
                cut,
                per_day,
            ),
        )
        if not rows:
            return None
        return await self.get(rows[0][0])

    async def begin_delivery(self, suggestion_id: int, owner: str) -> Suggestion | None:
        now = _ts(self._clock())
        rows = await self._run(
            "UPDATE suggestions SET claimed_at = ?, updated_at = ?"
            " WHERE id = ? AND status = 'pending' AND claimed_by = ? RETURNING id",
            (now, now, suggestion_id, owner),
        )
        return await self.get(suggestion_id) if rows else None

    async def release(self, suggestion_id: int, owner: str) -> None:
        await self._run(
            "UPDATE suggestions SET claimed_by = NULL, claimed_at = NULL, updated_at = ?"
            " WHERE id = ? AND claimed_by = ?",
            (_ts(self._clock()), suggestion_id, owner),
        )

    async def mark_delivered(
        self, suggestion_id: int, owner: str, session_id: str | None, turn_id: str | None
    ) -> Suggestion | None:
        now = _ts(self._clock())
        rows = await self._run(
            "UPDATE suggestions SET status = 'delivered', delivered_at = ?,"
            " delivered_session = ?, delivered_turn = ?, updated_at = ?"
            " WHERE id = ? AND status = 'pending' AND claimed_by = ? RETURNING id",
            (now, session_id, turn_id, now, suggestion_id, owner),
        )
        return await self.get(suggestion_id) if rows else None

    async def set_reaction(
        self, suggestion_id: int, reaction: Reaction, at: datetime
    ) -> Suggestion | None:
        rows = await self._run(
            "UPDATE suggestions SET reaction = ?, reacted_at = ?, updated_at = ?"
            " WHERE id = ? AND status = 'delivered' AND reaction IS NULL RETURNING id",
            (Reaction(reaction).value, _ts(at), _ts(self._clock()), suggestion_id),
        )
        return await self.get(suggestion_id) if rows else None
