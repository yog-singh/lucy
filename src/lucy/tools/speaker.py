"""The `set_speaker` tool (act tier): Lucy switches the speaker she plays through when
the user asks ("switch to my AirPods", "use the laptop speakers").

The switch happens during the tool call, so the reply is already spoken from the new
speaker. It lasts while Lucy runs; nothing is saved (`[voice] output_device` stays
the speaker she starts on).

The voice client owns the sound devices: after it builds them (`SoundDeviceIO` in
`lucy voice` and `lucy listen`) it hands them to the app, which sets
`speaker_switch` on this tool. Without one (`lucy chat`, or `--input-wav` audio
files) the tool refuses with a plain sentence. This module never imports
`sounddevice`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, Protocol

from lucy.core.types import Risk, ToolOutput
from lucy.tools.common import error, required_text

if TYPE_CHECKING:
    from lucy.voice.audio import OutputChoice

DEFAULT_WORDS: Final = frozenset(
    {"default", "system default", "the default", "default speaker", "default speakers"}
)
"""What the model may pass for "the system's default speaker"."""

NO_SPEAKERS: Final = (
    "Switching the speaker works only when Lucy talks through the sound devices, in "
    "`lucy voice` or `lucy listen`; this session has no speaker to switch."
)


class SpeakerSwitch(Protocol):
    """What the tool needs from the sound devices (`lucy.voice.audio.SoundDeviceIO`)."""

    def set_output_device(self, wanted: str | None) -> OutputChoice:
        """Switch to the speaker whose name contains `wanted`, or to the system
        default for None; on failure the previous speaker stays."""
        ...

    def output_devices(self) -> tuple[list[str], str]:
        """(the speaker names known, the speaker in use)."""
        ...


def _wanted(device: str) -> str | None:
    """The name fragment to look for, or None for the system default."""
    text = " ".join(device.split())
    lowered = text.casefold()
    if lowered in DEFAULT_WORDS:
        return None
    for prefix in ("my ", "the "):
        if lowered.startswith(prefix) and len(text) > len(prefix):
            text, lowered = text[len(prefix) :], lowered[len(prefix) :]
    return text


class SetSpeakerTool:
    """Switch the speaker Lucy plays through (risk tier act)."""

    name = "set_speaker"
    description = (
        "Switch which speaker or headphones Lucy's voice plays through, such as AirPods, "
        "headphones, a Bluetooth speaker or the laptop speakers. Use it when the user asks "
        "to switch, move or change the audio output to a device. Not for volume, music "
        "or muting."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "device": {
                "type": "string",
                "description": (
                    "Part of the speaker's name as the user said it, in English, such as "
                    "'AirPods', 'headphones' or 'MacBook'; or 'default' for the system's "
                    "default speaker."
                ),
            }
        },
        "required": ["device"],
    }
    risk = Risk.ACT

    def __init__(self, *, speaker_switch: SpeakerSwitch | None = None) -> None:
        self.speaker_switch = speaker_switch
        """Set by the voice client (through the app) once it has opened the sound devices."""

    async def run(self, args: dict[str, Any]) -> ToolOutput:
        device = required_text(args, "device")
        if device is None:
            return error("Say which speaker: part of its name, or 'default'.")
        switch = self.speaker_switch
        if switch is None:
            return error(NO_SPEAKERS)
        wanted = _wanted(device)
        choice = switch.set_output_device(wanted)
        if choice.ok:
            return ToolOutput(content=f"Now playing through {choice.speaker}.")
        available = ", ".join(choice.available) or "none found"
        still = f" Still playing through {choice.speaker}." if choice.speaker else ""
        problem = (choice.problem or "it did not work").rstrip(".")
        return error(
            f"Could not switch the speaker: {problem}.{still} Speakers available: "
            f"{available}. Ask the user which one they mean, or call the tool again with "
            "part of one of these names."
        )
