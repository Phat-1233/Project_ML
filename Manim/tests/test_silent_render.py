"""The grading render runs without local audio or training-result directories."""

from dataclasses import replace
import importlib
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig

import render
from mixup_visuals import experiment_results, narrated_scene, voiceover
from mixup_visuals.voiceover import VoiceoverSettings
from test_scene10_timing import _install_animation_clock


@pytest.mark.parametrize("scene_id", render.SCENES)
@pytest.mark.parametrize("fps", [15, 30])
def test_silent_scene_finishes_without_voiceover_or_training_results(monkeypatch, tmp_path,
                                                                    scene_id, fps):
    def no_voiceover(*args, **kwargs):
        pytest.fail("A silent render must not read or create voiceover cache")

    monkeypatch.setattr(narrated_scene, "ensure_voiceover", no_voiceover)
    monkeypatch.setattr(voiceover, "ensure_voiceover", no_voiceover)
    monkeypatch.setattr(voiceover, "_read_cache", no_voiceover)
    monkeypatch.setattr(experiment_results, "COMPARISON_PATH", tmp_path / "missing_results.csv")
    settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=False,
                       cache_dir=tmp_path / "missing_voiceover")
    scene_type, module = render.SCENES[scene_id]
    if isinstance(scene_type, str):
        scene_type = getattr(importlib.import_module(module), scene_type)
    with tempconfig({"media_dir": str(tmp_path), "text_dir": str(tmp_path / "texts"),
                     "tex_dir": str(tmp_path / "Tex"), "frame_rate": fps,
                     "dry_run": True, "write_to_movie": False,
                     "frame_width": 128 / 9, "frame_height": 8}):
        scene = scene_type()
        scene.voiceover_settings = settings
        scene.silent_preflight = True
        _install_animation_clock(monkeypatch, scene, fps)
        scene.construct()
    assert scene.voiceover_track.audio_path is None
    assert scene.time == pytest.approx(scene.video_duration, abs=1 / fps)
    assert not settings.cache_dir.exists()


def test_cli_defaults_to_silent_video(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["render.py", "--scene", "0"])
    monkeypatch.setattr(render, "render_scene", lambda *args: calls.append(args))
    render.main()
    scene_id, settings, args, *_ = calls[0]
    assert scene_id == 0
    assert not settings.enabled and not settings.subtitles
    assert args.silent_preflight


def test_cli_can_explicitly_enable_local_voiceover(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["render.py", "--voiceover", "--subtitles"])
    monkeypatch.setattr(render, "render_scene", lambda *args: calls.append(args))
    render.main()
    _, settings, args, *_ = calls[0]
    assert settings.enabled and settings.subtitles
    assert not args.silent_preflight
