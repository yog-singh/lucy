"""The `set_speaker` tool: switching the speaker on request, refusing without sound
devices, its group for dynamic loading, and the app handing it the devices. The
devices are `SoundDeviceIO` on the fake `sounddevice` of the audio tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lucy.app import LucyApp
from lucy.core.config import LLMSettings, Settings, ToolsSettings
from lucy.core.events import ToolFinished
from lucy.core.toolsets import keyword_pattern
from lucy.core.types import FinishReason, LLMChunk, Risk, ToolCall
from lucy.tools import CATALOGUE, DEFAULT_CORE, GROUPS, build_tools
from lucy.tools.speaker import NO_SPEAKERS, SetSpeakerTool, SpeakerSwitch
from lucy.voice.audio import OutputChoice, SoundDeviceIO
from tests.fakes import FakeLLM
from tests.test_app import make_registry, make_settings, reply, run_turn
from tests.test_voice_audio import FakeSD


class FakeSwitch:
    def __init__(self, choice: OutputChoice) -> None:
        self.choice = choice
        self.asked: list[str | None] = []

    def set_output_device(self, wanted: str | None) -> OutputChoice:
        self.asked.append(wanted)
        return self.choice

    def output_devices(self) -> tuple[list[str], str]:
        return list(self.choice.available), self.choice.speaker


async def started_devices() -> SoundDeviceIO:
    io = SoundDeviceIO(sd=FakeSD(), poll_s=None)
    await io.start()
    return io


def test_the_tool_is_in_the_catalogue_and_acts() -> None:
    tool = CATALOGUE["set_speaker"](
        Settings(llm=LLMSettings(roles={"chat": {"adapter": "fake"}})), None, None, None
    )  # type: ignore[arg-type]
    assert isinstance(tool, SetSpeakerTool)
    assert tool.risk == Risk.ACT
    assert tool.parameters["required"] == ["device"]
    assert "volume" in tool.description  # told it is not for volume


async def test_switching_to_a_named_speaker() -> None:
    io = await started_devices()
    tool = SetSpeakerTool(speaker_switch=io)
    result = await tool.run({"device": "my USB headset"})
    assert not result.is_error
    assert result.content == "Now playing through USB Headset."
    assert "speaker: USB Headset" in io.describe()
    await io.close()


async def test_no_match_lists_the_speakers() -> None:
    io = await started_devices()
    tool = SetSpeakerTool(speaker_switch=io)
    result = await tool.run({"device": "AirPods"})
    assert result.is_error
    assert "no speaker matches 'AirPods'" in result.content
    assert "Still playing through Built-in Speakers." in result.content
    assert "Speakers available: Monitor, Built-in Speakers, USB Headset." in result.content
    await io.close()


async def test_default_means_the_system_default() -> None:
    switch = FakeSwitch(OutputChoice(True, "MacBook Pro Speakers", ("MacBook Pro Speakers",)))
    tool = SetSpeakerTool(speaker_switch=switch)
    for said in ("default", "System default", "the default"):
        assert (await tool.run({"device": said})).content == (
            "Now playing through MacBook Pro Speakers."
        )
    await tool.run({"device": "the laptop speakers"})
    assert switch.asked == [None, None, None, "laptop speakers"]


async def test_refuses_without_sound_devices() -> None:
    tool = SetSpeakerTool()  # lucy chat, or audio files with --input-wav
    result = await tool.run({"device": "AirPods"})
    assert result.is_error and result.content == NO_SPEAKERS
    assert "lucy voice" in result.content
    missing = await SetSpeakerTool(speaker_switch=FakeSwitch(OutputChoice(True, "x"))).run({})
    assert missing.is_error and "which speaker" in missing.content


def test_sound_devices_satisfy_the_seam() -> None:
    switch: SpeakerSwitch = SoundDeviceIO(sd=FakeSD())
    assert callable(switch.set_output_device)


def test_the_sound_group_is_offered_for_speaker_requests_not_volume() -> None:
    (group,) = [g for g in GROUPS if g.name == "sound"]
    assert group.tools == ("set_speaker",)
    assert "set_speaker" not in DEFAULT_CORE
    pattern = keyword_pattern(group.keywords)
    assert pattern is not None
    for said in (
        "switch to my airpods",
        "use the laptop speakers",
        "play through the headphones",
        "bluetooth speaker pe chalao",
    ):
        assert pattern.search(said), said
    for said in ("turn the volume up", "play some music", "mute yourself", "louder please"):
        assert not pattern.search(said), said


def with_speaker_tool(db: Path) -> Settings:
    return make_settings(db).model_copy(
        update={"tools": ToolsSettings(enabled=["set_speaker"], dynamic=False)}
    )


async def test_the_app_hands_the_devices_to_the_tool_and_the_call_switches(
    tmp_path: Path,
) -> None:
    call = ToolCall(id="c1", name="set_speaker", arguments={"device": "usb"})
    llm = FakeLLM(
        [
            [LLMChunk(tool_call=call), LLMChunk(finish_reason=FinishReason.TOOL_CALLS)],
            reply("Switched to your headset."),
        ]
    )
    io = await started_devices()
    results: list[Any] = []
    async with LucyApp(
        with_speaker_tool(tmp_path / "lucy.db"),
        registry=make_registry(llm),
        tool_builder=build_tools,
    ) as app:
        app.set_speaker_switch(io)
        events = await run_turn(app, "Switch to my headset")
        results = [e for e in events if isinstance(e, ToolFinished)]
    assert [r.result.content for r in results] == ["Now playing through USB Headset."]
    assert "speaker: USB Headset" in io.describe()
    await io.close()


async def test_without_the_devices_the_app_tool_refuses(tmp_path: Path) -> None:
    call = ToolCall(id="c1", name="set_speaker", arguments={"device": "usb"})
    llm = FakeLLM(
        [
            [LLMChunk(tool_call=call), LLMChunk(finish_reason=FinishReason.TOOL_CALLS)],
            reply("I can't switch speakers here."),
        ]
    )
    async with LucyApp(
        with_speaker_tool(tmp_path / "lucy.db"), registry=make_registry(llm),
        tool_builder=build_tools,
    ) as app:  # fmt: skip
        events = await run_turn(app, "Switch to my headset")
    (finished,) = [e for e in events if isinstance(e, ToolFinished)]
    assert finished.result.is_error and finished.result.content == NO_SPEAKERS
