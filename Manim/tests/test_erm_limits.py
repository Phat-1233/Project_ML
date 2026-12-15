"""Check the illustration's mathematical claims and its speech boundaries."""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from manim import Scene, Write, tempconfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.erm_models import (
    EMPTY_HALF_WIDTH, OSCILLATING_MODEL, SMOOTH_MODEL, TRAINING_CLASSES,
    TRAINING_POINTS, X_RANGE, Y_RANGE, probe_position,
)
from mixup_visuals.voiceover import SceneVoiceover, VoiceoverSettings, ensure_voiceover
from scene02_erm_limits import Scene02ERMLimits
from english_scene_fixture import english_track, bind_english_track


@pytest.mark.parametrize("model", [SMOOTH_MODEL, OSCILLATING_MODEL])
def test_both_models_classify_every_training_point_correctly(model):
    probability = model.probability(*TRAINING_POINTS.T)
    predictions = np.where(probability >= 0.5, 0, 1)
    np.testing.assert_array_equal(predictions, TRAINING_CLASSES)
    assert np.all(np.abs(TRAINING_POINTS[:, 0]) > EMPTY_HALF_WIDTH)


@pytest.mark.parametrize("model", [SMOOTH_MODEL, OSCILLATING_MODEL])
def test_rendered_boundary_is_the_half_probability_contour(model):
    y = np.linspace(*Y_RANGE, 501)
    np.testing.assert_allclose(model.probability(model.boundary_x(y), y), 0.5)
    x, y = np.meshgrid(np.linspace(*X_RANGE, 100), y)
    probability = model.probability(x, y)
    assert np.all((probability >= 0) & (probability <= 1))


def test_shared_probe_stays_in_empty_region_and_reveals_different_behaviors():
    points = probe_position(np.linspace(0, 1, 1001))
    assert np.all(np.abs(points[:, 0]) < EMPTY_HALF_WIDTH)
    stable = SMOOTH_MODEL.probability(*points.T)
    oscillating = OSCILLATING_MODEL.probability(*points.T)
    assert np.all(np.diff(stable) < 0)
    assert np.count_nonzero(np.diff(stable >= 0.5)) == 1
    assert np.count_nonzero(np.diff(oscillating >= 0.5)) >= 4
    assert np.max(np.abs(stable - oscillating)) > 0.4


@pytest.mark.parametrize("cached", [True, False])
def test_scene02_uses_final_english_word_onsets_and_holds_to_video_end(cached):
    starts = (6.2, 14.8, 21.9, 26.1, 31.7, 39.2)
    anchors = list(zip(("A high-capacity neural network", "Consider these two models",
                                  "But between those points", "One changes its predictions smoothly",
                                  "That's because ERM", "So how can we help"), starts))
    # Keep both earlier mentions in the recording: neither starts the transition.
    anchors.insert(1, ("Low training error", 9.2))
    anchors.insert(-1, ("Low training error", 34.4))
    track = english_track(2, anchors, cached=cached)
    scene = Scene02ERMLimits.__new__(Scene02ERMLimits)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.prepare_narration = Mock(return_value=track)
    bind_english_track(scene, track)
    scene._add_captions = Mock()
    for name in ("_add_chrome", "_finite_samples", "_compare_models",
                 "_verify_training_points", "_unobserved_region",
                 "_probe_predictions", "_explain_limitation", "_transition"):
        setattr(scene, name, Mock())

    scene.construct()

    scene.prepare_narration.assert_called_once_with(2)
    scene._add_captions.assert_called_once_with(track.cues)
    assert scene._actual_times == ((0, *starts, 45) if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(27) == (starts[3] if cached else 27)
    assert scene.narration_time(45) == scene.video_duration


@pytest.mark.parametrize("fps", [15, 30])
def test_scene02_takeaway_and_transition_follow_spoken_cues_without_rendering(
    monkeypatch, tmp_path, fps,
):
    settings = VoiceoverSettings.load()
    try:
        track = ensure_voiceover(2, settings, allow_synthesis=False)
    except FileNotFoundError:
        pytest.skip("Scene02 final English recording is not prepared locally")

    takeaway_starts = []

    def check_takeaway_hidden_before_cue(scene):
        if not hasattr(scene, "takeaway"):
            return
        cue_start = scene.phrase_time("Low training error, therefore")
        if scene.time < cue_start - 0.5 / fps:
            assert scene.takeaway not in scene.get_mobject_family_members()

    def finish_play(scene, *pending, **kwargs):
        check_takeaway_hidden_before_cue(scene)
        animations = scene.compile_animations(*pending, **kwargs)
        takeaway_starts.extend(
            scene.time for animation in animations
            if isinstance(animation, Write)
            and animation.mobject is getattr(scene, "takeaway", None)
        )
        scene.add_mobjects_from_animations(animations)
        for animation in animations:
            animation._setup_scene(scene)
            animation.begin()
        for alpha in (0, 0.5, 1):
            for animation in animations:
                animation.interpolate(alpha)
            scene.update_mobjects(0)
        for animation in animations:
            animation.finish()
            animation.clean_up_from_scene(scene)
        seconds = kwargs.get("run_time", max(a.run_time for a in animations))
        scene.renderer.time += round(seconds * fps) / fps
        check_takeaway_hidden_before_cue(scene)

    monkeypatch.setattr(Scene, "play", finish_play)
    monkeypatch.setattr(Scene, "render", lambda *_: pytest.fail("No render is permitted"))
    with tempconfig({"media_dir": str(tmp_path), "text_dir": str(tmp_path / "texts"),
                     "frame_rate": fps, "dry_run": True, "write_to_movie": False,
                     "save_last_frame": False, "frame_width": 128 / 9,
                     "frame_height": 8}):
        scene = Scene02ERMLimits()
        scene.voiceover_settings = replace(settings, enabled=False, subtitles=False)

        def advance_wait(seconds, **kwargs):
            check_takeaway_hidden_before_cue(scene)
            scene.renderer.time += round(seconds * fps) / fps
            scene.update_mobjects(0)
            check_takeaway_hidden_before_cue(scene)

        monkeypatch.setattr(scene, "wait", advance_wait)
        transition_starts = []
        transition = scene._transition

        def check_transition():
            transition_starts.append(scene.time)
            transition()

        monkeypatch.setattr(scene, "_transition", check_transition)
        scene.construct()

    question_start, question_end = scene.phrase_span(
        "So how can we help the model generalize beyond the training samples?",
    )
    takeaway_start = scene.phrase_time("Low training error, therefore")
    assert takeaway_starts == pytest.approx([takeaway_start], abs=0.5 / fps)
    assert transition_starts == pytest.approx([question_start], abs=0.5 / fps)
    assert question_end <= track.duration <= scene.video_duration
    assert scene.time == pytest.approx(scene.video_duration, abs=0.5 / fps)
    assert len(scene.merged_points) == len(TRAINING_POINTS)
    np.testing.assert_allclose(
        [point.get_center() for point in scene.merged_points],
        [scene.left.axes.c2p(*coordinates) - [scene.left.frame.get_x(), 0, 0]
         for coordinates in TRAINING_POINTS],
        atol=1e-6,
    )
    family = scene.get_mobject_family_members()
    assert scene.question_region in family
    assert scene.question_mark in family
    assert scene.right.points not in family
