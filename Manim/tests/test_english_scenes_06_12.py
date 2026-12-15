"""English semantic anchors, independent video ends and evidence integrity."""

import importlib
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig
from mixup_visuals.figure2_paper import load_figure2_data
from mixup_visuals.narration import load_narrations
from mixup_visuals.voiceover import SceneVoiceover


SCENES = {
    6: ("scene06_label_interpolation", "Scene06LabelInterpolation", 70),
    7: ("scene07_regularization", "Scene07Regularization", 60),
    8: ("scene08_prediction_behavior", "Scene08PredictionBehavior", 45),
    9: ("scene09_generalization", "Scene09Generalization", 35),
    10: ("scene10_experiments", "Scene10Experiments", 40),
    11: ("scene11_evidence", "Scene11Evidence", 24),
    12: ("scene12_memorization", "Scene12Memorization", 34),
    13: ("scene13_conclusion", "Scene13Conclusion", 30),
}


class TimelineCaptured(Exception):
    pass


def scene_with_english_words(number, *, missing=False):
    module, name, target = SCENES[number]
    scene_type = getattr(importlib.import_module(module), name)
    narration = load_narrations(ROOT / "scripts/Mixup_Scene_Specification_EN.md")[number]
    tokens = re.findall(r"\S+", narration.text)
    # Deliberately variable word durations expose accidental whole-track scaling.
    lengths = np.array([0.12 + (i % 5) * 0.035 for i in range(len(tokens))])
    if number == 6:
        # The original recording/timings end before the fixed55s final frame;
        # only the two appended paragraphs occupy the new extension.
        original_count = len(" ".join(narration.paragraphs[:-2]).split())
        first_extension_end = original_count + len(narration.paragraphs[-2].split())
        starts = np.zeros(len(tokens))
        for left, right, onset, span in (
            (0, original_count, 0.15, 52.4),
            (original_count, first_extension_end, 55.1, 6.0),
            (first_extension_end, len(tokens), 61.5, 6.0),
        ):
            lengths[left:right] *= span / lengths[left:right].sum()
            starts[left:right] = onset + np.r_[0, np.cumsum(lengths[left:right])[:-1]]
    else:
        lengths *= (target - (4.5 if number == 12 else 2.5)) / lengths.sum()
        starts = np.r_[0.15, 0.15 + np.cumsum(lengths)[:-1]]
    words = [{"text": token, "start": float(start), "end": float(start + length)}
             for token, start, length in zip(tokens, starts, lengths)]
    track = SceneVoiceover(Path(f"english_scene{number:02d}.wav"), target - (4 if number == 12 else 2),
                           [{"start": 0.15, "end": target - 2, "text": narration.text,
                             "words": words}], [], [], target)
    scene = scene_type.__new__(scene_type)
    scene.scene_id = number
    scene.video_duration = track.duration + 0.5 if number == 6 else target
    scene.sync_events = []
    scene._speech_words = [] if missing else words
    scene.prepare_narration = Mock(return_value=track)
    scene.renderer = SimpleNamespace(time=0)
    def capture(nominal, actual):
        scene.captured = (tuple(nominal), tuple(actual))
        raise TimelineCaptured()
    scene.configure_timeline = capture
    return scene, track


@pytest.mark.parametrize("number", SCENES)
def test_every_scene_resolves_english_words_and_ends_at_video_allocation(number):
    scene, track = scene_with_english_words(number)
    with pytest.raises(TimelineCaptured):
        scene.construct()
    nominal, actual = scene.captured
    assert len(nominal) == len(actual)
    assert all(b > a for a, b in zip(actual, actual[1:]))
    assert actual[-1] == scene.video_duration
    if number == 6:
        assert actual[-1] - actual[-2] == pytest.approx(0.5, abs=0.5 / 15)
    else:
        assert actual[-1] > track.duration
    assert scene.sync_events
    assert all(event["source"] == "final_english_word_alignment" for event in scene.sync_events)


@pytest.mark.parametrize("number", SCENES)
def test_missing_english_alignment_fails_before_animation_is_configured(number):
    scene, _ = scene_with_english_words(number, missing=True)
    with pytest.raises(ValueError, match="English trigger.*not found"):
        scene.construct()
    assert not hasattr(scene, "captured")


@pytest.mark.parametrize("number,nominal,phrase", [
    (6, 4.2, "information from the dog image"), (6, 6.8, "fail to reflect"),
    (6, 15.4, "ten elements"),
    (6, 16, "With lambda set to 0.7"),
    (6, 16.8, "0.7 to the cat class"), (6, 18, "0.3 to the dog class"),
    (6, 52, "randomly sampled"), (6, 56, "By adjusting the hyperparameter alpha"),
    (6, 58, "we can control"),
    (7, 31, "Prediction functions that fluctuate"),
    (8, 17.8, "even predicting a class"),
    (9, 23, "However, if the mixing"),
    (10, 4, "PreAct ResNet-18"), (10, 5, "WideResNet"),
    (10, 9, "5.34"), (10, 10, "4.25"),
    (10, 12, "4.64"), (10, 13, "3.32"),
    (10, 15, "We observed similar improvements"),
    (10, 16, "Across all four experimental settings"),
    (13, 13, "By interpolating both inputs and labels"),
])
def test_key_effect_uses_its_own_spoken_phrase(number, nominal, phrase):
    scene, _ = scene_with_english_words(number)
    onset = scene.phrase_time(phrase)
    with pytest.raises(TimelineCaptured):
        scene.construct()
    nominals, actual = scene.captured
    assert actual[nominals.index(nominal)] == onset


def test_scene06_preserves_original_end_before_appended_speech():
    scene, track = scene_with_english_words(6)
    with pytest.raises(TimelineCaptured):
        scene.construct()
    nominal, actual = scene.captured
    assert actual[nominal.index(50)] == 55
    assert actual[nominal.index(63)] == pytest.approx(track.duration, abs=0.5 / 15)
    assert actual[nominal.index(52)] > 55


@pytest.mark.parametrize("number", SCENES)
def test_silent_storyboard_end_follows_reallocated_video_duration(number):
    scene, track = scene_with_english_words(number)
    muted = SceneVoiceover(None, track.expected_duration, [], [], [], track.expected_duration)
    scene.prepare_narration = Mock(return_value=muted)
    scene.video_duration = track.expected_duration if number == 11 else track.expected_duration + 1
    with pytest.raises(TimelineCaptured):
        scene.construct()
    nominal, actual = scene.captured
    if number == 11:
        assert actual == pytest.approx(scene.SILENT_TIMES)
        assert actual[-2:] == pytest.approx((23.472, 24))
    elif number == 6:
        assert actual[:-2] == nominal[:-2]
        assert actual[-1] - actual[-2] == pytest.approx(0.5, abs=0.5 / 15)
    elif number == 9:
        assert actual[:-2] == nominal[:-2]
        assert actual[-1] - actual[-2] == pytest.approx(scene.FINAL_HOLD_SECONDS)
    elif number == 10:
        speech_end = scene.video_duration - scene.FINAL_HOLD_SECONDS
        assert actual[:-1] == pytest.approx(tuple(value * speech_end / nominal[-2] for value in nominal[:-1]))
        assert actual[-1] - actual[-2] == pytest.approx(scene.FINAL_HOLD_SECONDS)
    elif number == 12:
        speech_end = scene.video_duration - scene.RESULT_HOLD_SECONDS
        assert actual[:-1] == pytest.approx(tuple(value * speech_end / nominal[-2] for value in nominal[:-1]))
        assert actual[-1] - actual[-2] == pytest.approx(0.5)
    else:
        assert actual[:-1] == nominal[:-1]
    assert actual[-1] == scene.video_duration


def test_figure2_uses_explicitly_approximate_paper_vector_data():
    series, metadata = load_figure2_data()
    assert metadata["raw_data"] is False
    assert metadata["team_reproduction"] is False
    assert metadata["total_points"] == 84
    assert all(len(points) == 21 for points in series.values())
