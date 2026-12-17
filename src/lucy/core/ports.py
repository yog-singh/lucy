"""Ports: the small interfaces the core depends on (ADR 0002).

Adapters implement these structurally; they do not need to subclass them. All
are `runtime_checkable`, which checks only that the members exist, not their
signatures.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from lucy.core.events import AnyEvent
from lucy.core.trace import TurnTrace
from lucy.core.types import (
    AudioChunk,
    EmbedderCaps,
    Image,
    LLMCaps,
    LLMChunk,
    MemoryContext,
    Message,
    Prefill,
    Risk,
    STTCaps,
    ToolOutput,
    ToolSpec,
    Transcript,
    TTSCaps,
)


@runtime_checkable
class LLM(Protocol):
    """A language model that streams normalised chunks."""

    capabilities: LLMCaps

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        *,
        response_schema: dict[str, Any] | None = None,
    ) -> AsyncIterator[LLMChunk]:
        """Stream the model's response to `messages`, offering `tools`.

        Implementations are async generators (`async def` containing `yield`), so
        callers iterate the result directly with `async for` and do not await
        the call. Tool calls are yielded only once complete.

        If `response_schema` (a JSON Schema) is given, the streamed text must
        form a single JSON document conforming to it. Only adapters whose
        `capabilities.json_schema` is true accept it; others raise. Callers
        normally use `LLMGateway.generate`, which falls back to prompting.
        """
        ...


@runtime_checkable
class ResidentLLM(LLM, Protocol):
    """An LLM whose model a server keeps loaded, and which can manage that
    (`capabilities.residency`; used by `lucy.core.residency`).

    All of these talk to the model server only; none generates visible output.
    """

    @property
    def residency_key(self) -> str:
        """Identifies the loaded model: adapters (roles) with the same key share it."""
        ...

    async def unload(self) -> None:
        """Ask the server to unload the model now, freeing its memory."""
        ...

    async def load(self) -> None:
        """Load the model without generating anything."""
        ...

    async def loaded_size(self) -> int | None:
        """Bytes the loaded model occupies on the server; None when it is not loaded."""
        ...

    async def prefill(self, messages: Sequence[Message], tools: Sequence[ToolSpec] = ()) -> Prefill:
        """Process `messages` (offering `tools`, rendered exactly as `stream` would)
        with a one-token limit, so the server caches the prompt; the output is discarded."""
        ...


@runtime_checkable
class STT(Protocol):
    """Speech to text. Input audio is in the core input format."""

    capabilities: STTCaps

    async def transcribe(self, audio: AudioChunk) -> Transcript:
        """Transcribe one utterance."""
        ...


@dataclass(frozen=True)
class SpeakerMatch:
    """One enrolled speaker scored against a clip. `accepted`: the score reached the
    threshold. A match is a label, never an authorisation (ADR 0021)."""

    name: str
    score: float
    accepted: bool


@runtime_checkable
class SpeakerIdentifier(Protocol):
    """Who is speaking in an audio file (blocking: call it off the event loop)."""

    def identify(self, path: Path) -> list[SpeakerMatch]:
        """Enrolled speakers ranked best first; empty when nobody is enrolled."""
        ...

    def enroll(self, name: str, paths: Sequence[Path]) -> None: ...

    def speakers(self) -> dict[str, int]:
        """Enrolled names and how many clips each was enrolled from."""
        ...

    def remove(self, name: str) -> None: ...


@runtime_checkable
class TTS(Protocol):
    """Text to speech. Output audio is in the core output format."""

    capabilities: TTSCaps

    def synthesize(self, text: str) -> AsyncIterator[AudioChunk]:
        """Synthesise `text`. Implementations are async generators, like `LLM.stream`."""
        ...


@runtime_checkable
class Camera(Protocol):
    """A still camera (ADR 0026). The device is on only while one capture runs."""

    async def capture(self, *, warmup_frames: int | None = None) -> Image:
        """Take one frame, as a JPEG `Image`. Raises `CameraError` with what the
        user should do when the camera cannot be used. `warmup_frames`, when given,
        overrides the adapter's own count of frames discarded first (the glance uses
        fewer); callers pass it only when they need it."""
        ...


class CameraError(RuntimeError):
    """The camera could not be used; the message says what the user can do."""


@dataclass(frozen=True)
class DetectedFace:
    """One face found in an image (ADR 0026, stage 2). `box` is (left, top, right,
    bottom) as fractions of the image's width and height; `score` the detector's
    confidence; `embedding` the face's L2-normalised recognition vector."""

    box: tuple[float, float, float, float]
    score: float
    embedding: tuple[float, ...]


@runtime_checkable
class FaceRecognizer(Protocol):
    """Finds faces in an image and embeds each (ADR 0026). Matching the embeddings
    against enrolled people is Lucy's code (`lucy.vision.faces`), not the adapter's."""

    async def faces(self, image: Image) -> list[DetectedFace]:
        """Every face found in `image`, largest first. Raises `FaceRecognizerError`."""
        ...


class FaceRecognizerError(RuntimeError):
    """Faces could not be found: the models are missing or the recogniser failed."""


@runtime_checkable
class Embedder(Protocol):
    """Turns texts into vectors of `capabilities.dimensions` floats."""

    capabilities: EmbedderCaps

    async def embed(
        self, texts: Sequence[str], *, kind: Literal["document", "query"] = "document"
    ) -> list[list[float]]:
        """Return one vector per input text, in order.

        `kind` says whether the texts are documents to be stored and searched
        (statements, summaries) or search queries; retrieval models embed the
        two differently. Empty input returns `[]`.
        """
        ...


@runtime_checkable
class MemoryStore(Protocol):
    """The episode log plus everything derived from it (see docs/memory.md)."""

    async def append_episode(self, event: AnyEvent) -> None:
        """Append an event to the append-only episode log."""
        ...

    async def retrieve(
        self, query: str, budget: int, *, earlier: str | None = None
    ) -> MemoryContext:
        """Return memory relevant to `query`, fitting within `budget` tokens.
        `earlier` is the user's previous message of the same conversation, which
        retrieval may use for a follow-up that does not name its subject."""
        ...

    async def recent_episodes(self, session_id: str, limit: int) -> list[AnyEvent]:
        """The most recent `limit` persisted events of `session_id`, oldest first."""
        ...


@runtime_checkable
class Tool(Protocol):
    """Something the assistant can do, with a JSON-schema input and a risk tier (ADR 0006).

    Optional attributes for the private-data guard (ADR 0022, `lucy.core.privacy`):
    `private_source` (results are private, from that source), `sends_out` (a call
    sends data off this machine) and `destination` (where, in plain words).
    """

    name: str
    description: str
    parameters: dict[str, Any]
    risk: Risk

    async def run(self, args: dict[str, Any]) -> ToolOutput:
        """Run the tool.

        The orchestrator builds the `ToolResult` by attaching the originating
        `ToolCall` id to the returned output.
        """
        ...


@runtime_checkable
class ConfirmableTool(Tool, Protocol):
    """A tool that can describe a call before running it. Every `Risk.DANGEROUS`
    tool must be one: the orchestrator asks the user `preview(args).content` and
    runs the call only on a yes (ADR 0006).

    `preview` must have no side effects. Its content is the question put to the
    user, naming the real target the call would act on as resolved now (e.g.
    "Delete 'Dentist' on Tuesday 17 November at 15:00?"), not the raw arguments.
    It must be deterministic for an unchanged target: the orchestrator previews
    again just before running and refuses to run if the text differs. An error
    output (or an exception) means the call cannot be asked about; the error is
    given to the model and nothing is asked.
    """

    async def preview(self, args: dict[str, Any]) -> ToolOutput:
        """Describe, as a question to the user, what `run(args)` would do."""
        ...


@runtime_checkable
class ToolProvider(Protocol):
    """A source of tools other than the built-in catalogue, such as an MCP server
    (ADR 0022). The app offers its tools alongside the built-in ones.

    - `tools()` is cheap, has no side effects and may be called right after
      construction, before `start`: the tools it returns are fixed at
      construction (from the settings), so the prompt and the confirmation
      checks see them up front. Each obeys the `Tool` contract, including
      `ConfirmableTool` for `Risk.DANGEROUS`.
    - `start()` is idempotent. It may do little and defer the real work (such as
      starting a server process) to a tool's first call.
    - `aclose()` is idempotent, safe after a failed or missing `start`, and leaves
      nothing running.
    - Nothing may block the event loop: blocking work goes to a thread.
    """

    async def start(self) -> None: ...

    def tools(self) -> list[Tool]: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class TraceSink(Protocol):
    """Stores one trace per turn, so "why did she say that?" can be answered (ADR 0004)."""

    async def record(self, trace: TurnTrace) -> None:
        """Store `trace`."""
        ...


def tool_spec(tool: Tool) -> ToolSpec:
    """Describe a tool to the LLM."""
    return ToolSpec(name=tool.name, description=tool.description, parameters=tool.parameters)
