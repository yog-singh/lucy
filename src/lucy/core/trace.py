"""Per-turn traces (ADR 0004).

A `TurnTrace` records what the model was actually shown at every step of a turn
and how the turn ended, so "why did she say that?" can be answered from storage.
"""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from lucy.core.context import SectionReport
from lucy.core.presence import Presence
from lucy.core.types import FinishReason, MemoryContext, MemoryMode, Message


class SentStatement(BaseModel):
    """A retrieved statement put in the chat prompt: its id (None when the memory
    adapter gave no ids) and the line as sent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: int | None
    text: str
    #: Its sensitivity tag; None when not classified (or not known).
    sensitivity: str | None = None


class SentMemory(BaseModel):
    """What memory a turn's chat prompt carried (ADR 0030, section 5), so what left
    the machine can be reviewed: the memory mode and the retrieved statements that
    fitted the memories section, each with its sensitivity tag. `withheld` are the
    ids of statements the sensitivity gate kept out (no text); `follow_up` says
    the query included the user's previous message. The profile (or core) and
    the standing instructions are in the steps' messages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: MemoryMode
    statements: list[SentStatement] = Field(default_factory=list)
    withheld: list[int] = Field(default_factory=list)
    follow_up: bool = False


def sent_memory(memory: MemoryContext, report: list[SectionReport]) -> SentMemory:
    """The `SentMemory` of a prompt built from `memory` with section `report`: the
    first statements, as many as the memories section included."""
    included = next((r.included for r in report if r.name == "memories"), 0)
    ids: list[int | None] = list(memory.statement_ids)
    if len(ids) != len(memory.statements):
        ids = [None] * len(memory.statements)
    tags: list[str | None] = list(memory.statement_sensitivities)
    if len(tags) != len(memory.statements):
        tags = [None] * len(memory.statements)
    rows = [
        (i, t.strip(), tag)
        for i, t, tag in zip(ids, memory.statements, tags, strict=True)
        if t.strip()
    ]
    return SentMemory(
        mode=memory.mode,
        statements=[SentStatement(id=i, text=t, sensitivity=tag) for i, t, tag in rows[:included]],
        withheld=list(memory.withheld_ids),
        follow_up=memory.follow_up,
    )


class StepFallback(BaseModel):
    """How a step was served when its role's stream produced nothing (`LLMGateway`).

    It records either a fallback to another role or a retry of the same role
    (`served_by` equal to `role`).

    `served_by` is the fallback role that was asked instead; `reason` says why
    the first attempt was given up; `lost_seconds` is the time spent on it.
    `at` is when the fallback attempt started.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str
    served_by: str
    reason: str
    lost_seconds: float
    at: AwareDatetime


class StepTrace(BaseModel):
    """One LLM call within a turn.

    `messages` are exactly the messages sent; `tools` are the names of the tools
    offered. `first_token_at` is when the first text or tool call arrived;
    `finish_reason` is unset if the model never reported one (for example
    because the step was interrupted). `fallback` is set when the role's stream
    produced nothing and another role was asked instead; `retries` lists the
    times the same role was asked again first (`served_by` equal to `role`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str
    messages: list[Message]
    tools: list[str] = Field(default_factory=list)
    started_at: AwareDatetime
    first_token_at: AwareDatetime | None = None
    ended_at: AwareDatetime
    finish_reason: FinishReason | None = None
    fallback: StepFallback | None = None
    retries: list[StepFallback] = Field(default_factory=list)


class TurnTrace(BaseModel):
    """Everything needed to explain one turn after the fact.

    `context` is the `ContextBuilder` report (empty if the turn failed before
    the context was built). `error` is set when `outcome` is "error".
    `presence` is who the turn was with, with `[people]` enabled (ADR 0027).
    `memory` is what memory the prompt carried; None when the turn asked memory
    for nothing (a guest's turn) or failed before the context was built.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    turn_id: str
    session_id: str
    started_at: AwareDatetime
    ended_at: AwareDatetime
    steps: list[StepTrace] = Field(default_factory=list)
    context: list[SectionReport] = Field(default_factory=list)
    presence: Presence | None = None
    memory: SentMemory | None = None
    outcome: Literal["completed", "interrupted", "error"]
    error: str | None = None
