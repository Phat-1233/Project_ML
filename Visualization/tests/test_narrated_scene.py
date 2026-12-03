"""Speech boundaries must drive visuals and subtitles in standalone renders."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Rectangle, Scene, tempconfig

import mixup_visuals.narrated_scene as narrated
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.voiceover import SceneVoiceover, VoiceoverSettings
from scene01_erm import Scene01ERM


NOMINAL = [0, 5, 10, 16, 22, 30, 32, 35]
ACTUAL = [0, 10, 15, 23, 35, 50, 57, 70]


def bare_scene(scene_type=NarratedScene):
    # Avoid initializing a renderer/file writer: these checks exercise scene
    # scheduling and cue changes without producing frames or opening audio.
    scene = scene_type.__new__(scene_type)
    scene.renderer = SimpleNamespace(time=0.0)
    scene._narration_origin = 0.0
    return scene


@pytest.mark.parametrize("enabled,has_audio,expected_calls", [
    (True, True, 1), (False, True, 0), (True, False, 0),
])
def test_independent_scene_attaches_its_own_audio(monkeypatch, enabled, has_audio,
                                                expected_calls):
    settings = VoiceoverSettings(enabled=enabled)
    track = SceneVoiceover(Path("scene01.wav") if has_audio else None,
                           70.0, [], [], [], 35.0)
    ensure = Mock(return_value=track)
    monkeypatch.setattr(narrated.VoiceoverSettings, "load", lambda: settings)
    monkeypatch.setattr(narrated, "ensure_voiceover", ensure)
    scene = bare_scene()
    scene.add_sound = Mock()

    assert scene.prepare_narration(1) is track
    ensure.assert_called_once_with(1, settings)
    assert scene.add_sound.call_count == expected_calls
    if expected_calls:
        scene.add_sound.assert_called_once_with(str(track.audio_path))


def test_scene01_anchors_each_visual_beat_to_corresponding_narration():
    scene = bare_scene(Scene01ERM)
    scene.renderer.camera = SimpleNamespace(background_color=None)
    cues = [{"start": 0.2, "end": 9.9, "text": "Nguyên văn."}]
    track = SceneVoiceover(Path("scene01.wav"), 70, cues,
                           [{"start": time} for time in (0.2, 15, 23, 35, 50, 57)],
                           [{"start": 0.2}, {"start": 10}], 35)
    scene.prepare_narration = Mock(return_value=track)
    scene._add_chrome = Mock()
    scene._add_captions = Mock()
    for name in ("_training_problem", "_generalization", "_expected_risk",
                 "_finite_sample", "_empirical_risk", "_erm_and_transition"):
        setattr(scene, name, Mock())

    scene.construct()

    scene.prepare_narration.assert_called_once_with(1)
    scene._add_captions.assert_called_once_with(cues)
    assert scene._actual_times == tuple(ACTUAL)
    assert scene.narration_time(19) == 29
    assert scene.narration_time(35) == track.duration


def test_uncached_silent_scene_uses_storyboard_without_audio_generation():
    scene = bare_scene(Scene01ERM)
    scene.renderer.camera = SimpleNamespace(background_color=None)
    scene.prepare_narration = Mock(return_value=SceneVoiceover(None, 35, [], [], [], 35))
    scene._add_chrome = Mock()
    scene._add_captions = Mock()
    for name in ("_training_problem", "_generalization", "_expected_risk",
                 "_finite_sample", "_empirical_risk", "_erm_and_transition"):
        setattr(scene, name, Mock())

    scene.construct()

    assert scene._actual_times == tuple(NOMINAL)
    cues = scene._add_captions.call_args.args[0]
    assert cues[0]["start"] == 0
    assert cues[-1]["end"] == 35
    assert cues[-1]["text"].endswith("hay không?")


def test_play_scales_each_beat_and_wait_is_already_on_audio_clock(monkeypatch):
    scene = bare_scene()
    scene.configure_timeline(NOMINAL, ACTUAL)
    played = Mock()
    monkeypatch.setattr(Scene, "play", played)

    with tempconfig({"frame_rate": 15}):
        scene.play(run_time=1.5)
        assert played.call_args.kwargs["run_time"] == pytest.approx(3.0)
        scene._timing_segment = 1
        scene.play(run_time=1.5)
        assert round(played.call_args.kwargs["run_time"] * 15) == round(1.5 * 15)
        # Scene.wait dispatches to play without an explicit run_time kwarg.
        scene.play("wait-placeholder")
        assert "run_time" not in played.call_args.kwargs


def test_hold_reaches_speech_boundary_and_advances_segment():
    scene = bare_scene()
    scene.configure_timeline(NOMINAL, ACTUAL)
    scene.renderer.time = 8.0

    def wait(duration, **kwargs):
        assert kwargs == {"frozen_frame": False}
        scene.renderer.time += duration

    scene.wait = Mock(side_effect=wait)
    with tempconfig({"frame_rate": 15}):
        scene._hold_to(5)
        assert scene.time == pytest.approx(10)
        assert scene._timing_segment == 1
        assert round(scene.wait.call_args.args[0] * 15) == 30


def test_hold_reports_animation_overrun():
    scene = bare_scene()
    scene.configure_timeline(NOMINAL, ACTUAL)
    scene.renderer.time = 11
    with tempconfig({"frame_rate": 15}):
        with pytest.raises(ValueError, match="overran speech boundary.*15 frames"):
            scene._hold_to(5)


@pytest.mark.parametrize("nominal,actual", [
    ([0], [0]), ([0, 5], [0]), ([0, 5, 5], [0, 6, 10]),
    ([0, 5, 10], [0, 7, 7]),
])
def test_invalid_speech_timeline_is_rejected(nominal, actual):
    with pytest.raises(ValueError):
        bare_scene().configure_timeline(nominal, actual)


def test_subtitles_follow_audio_onsets_gaps_and_scene_origin(monkeypatch):
    scene = bare_scene()
    scene.voiceover_settings = VoiceoverSettings()
    scene._narration_origin = 5
    scene.add = Mock()

    def fake_label(text, size):
        caption = Rectangle(width=1, height=0.3)
        caption.original_text = text
        return caption

    monkeypatch.setattr(narrated, "label", fake_label)
    cues = [
        {"start": 0.2, "end": 1.0, "text": "Trong học máy."},
        {"start": 2.0, "end": 3.0, "text": "Câu chuyển tiếp?"},
    ]
    scene._add_captions(cues)
    holder = scene.add.call_args.args[0]
    for absolute_time, expected_text in (
        (5.0, None), (5.3, "Trong học máy."), (6.5, None),
        (7.3, "Câu chuyển tiếp?"), (8.0, None),
    ):
        scene.renderer.time = absolute_time
        holder.update(0)
        visible = [caption for caption in holder if caption.get_fill_opacity() > 0]
        if expected_text is None:
            assert not visible
        else:
            assert len(visible) == 1
            assert visible[0].original_text == expected_text


def test_subtitles_can_be_disabled_independently():
    scene = bare_scene()
    scene.voiceover_settings = VoiceoverSettings(subtitles=False)
    scene.add = Mock()
    scene._add_captions([{"start": 0, "end": 1, "text": "Câu đọc."}])
    scene.add.assert_not_called()

