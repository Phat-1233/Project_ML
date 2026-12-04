"""Verify the illustrated predictions and Scene 09's existing voiceover clock."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import ValueTracker, tempconfig

from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.prediction_behavior import (
    CLASS_NAMES, KEY_WEIGHTS, METHODS, PROBABILITY_KEYFRAMES,
    PairedPredictionInputs, PredictionChart, illustrative_probabilities,
)
from mixup_visuals.voiceover import SceneVoiceover, VoiceoverSettings


# Rows follow the visible Cat -> Dog traversal: lambda decreases from 1 to 0.
CAT_DOG_FROG = {
    "erm": np.array([
        [0.95, 0.04, 0.01], [0.85, 0.10, 0.05], [0.15, 0.20, 0.65],
        [0.05, 0.93, 0.02], [0.02, 0.97, 0.01],
    ]),
    "mixup": np.array([
        [0.95, 0.04, 0.01], [0.73, 0.25, 0.02], [0.48, 0.50, 0.02],
        [0.24, 0.74, 0.02], [0.02, 0.97, 0.01],
    ]),
}
PARAGRAPH_STARTS = (0.1, 5.5375, 12.75, 24.7, 33.775, 41.9125)
ACTUAL_TIMES = (0, 5.5375, 12.75, 24.7, 33.775, 41.9125, 50.856)


def test_both_charts_keep_the_standard_ten_class_cifar_order():
    assert tuple(CLASS_NAMES) == (
        "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
    )
    np.testing.assert_array_equal(KEY_WEIGHTS, [0, 0.25, 0.5, 0.75, 1])
    assert not KEY_WEIGHTS.flags.writeable


@pytest.mark.parametrize("method", METHODS)
def test_probability_keyframes_match_the_specification_including_the_unrelated_class(method):
    probabilities = illustrative_probabilities(method, [1, 0.75, 0.5, 0.25, 0])

    assert probabilities.shape == (5, 10)
    np.testing.assert_allclose(probabilities[:, [3, 5, 6]], CAT_DOG_FROG[method])
    np.testing.assert_array_equal(probabilities[:, [0, 1, 2, 4, 7, 8, 9]], 0)
    np.testing.assert_allclose(PROBABILITY_KEYFRAMES[method], probabilities[::-1])
    assert not PROBABILITY_KEYFRAMES[method].flags.writeable


@pytest.mark.parametrize("method", METHODS)
def test_every_interpolated_prediction_is_a_valid_ten_class_distribution(method):
    weights = np.linspace(0, 1, 1001).reshape(7, 143)
    probabilities = illustrative_probabilities(method, weights)

    assert probabilities.shape == (*weights.shape, 10)
    assert np.all(np.isfinite(probabilities))
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-12)


def test_cat_uses_lambda_one_and_dog_lambda_zero_in_both_predictions():
    for method in METHODS:
        assert np.argmax(illustrative_probabilities(method, 1)) == 3
        assert np.argmax(illustrative_probabilities(method, 0)) == 5
    np.testing.assert_array_equal(illustrative_probabilities("erm", [0, 1]),
                                  illustrative_probabilities("mixup", [0, 1]))


def test_erm_can_predict_frog_while_mixup_still_transitions_between_cat_and_dog():
    erm = illustrative_probabilities("erm", 0.5)
    mixup = illustrative_probabilities("mixup", 0.5)

    assert np.argmax(erm) == 6
    assert np.argmax(mixup) in (3, 5)
    assert erm[6] == pytest.approx(0.65)
    assert mixup[6] == pytest.approx(0.02)
    # These are model predictions; they are deliberately not exact soft labels.
    assert mixup[3] != 0.5
    assert mixup[5] != 1 - mixup[3]


@pytest.mark.parametrize("method", METHODS)
def test_the_illustration_is_continuous_at_interpolation_keyframes(method):
    for weight in KEY_WEIGHTS[1:-1]:
        sides = illustrative_probabilities(method, [weight - 1e-7, weight + 1e-7])
        assert np.max(np.abs(sides[1] - sides[0])) < 1e-5


def test_the_same_small_input_step_can_change_the_erm_prediction_more():
    weights = [0.62, 0.57]
    erm = illustrative_probabilities("erm", weights)
    mixup = illustrative_probabilities("mixup", weights)
    erm_change = np.abs(erm[1] - erm[0]).sum() / 2
    mixup_change = np.abs(mixup[1] - mixup[0]).sum() / 2

    assert erm_change > 2 * mixup_change
    assert erm_change == pytest.approx(0.14)
    assert mixup_change == pytest.approx(0.05)
    np.testing.assert_array_equal(erm.argmax(axis=1), [3, 6])
    np.testing.assert_array_equal(mixup.argmax(axis=1), [3, 3])


@pytest.mark.parametrize("weight", [-0.001, 1.001, np.nan, np.inf, -np.inf])
def test_invalid_ratios_are_rejected_instead_of_silently_changing_the_input(weight):
    with pytest.raises(ValueError):
        illustrative_probabilities("erm", weight)


def test_both_panels_show_the_same_actual_pixel_mix_for_every_shared_ratio(tmp_path):
    cat = np.array([[[240, 20, 80], [5, 255, 0]], [[80, 0, 50], [190, 80, 10]]], dtype=np.uint8)
    dog = np.array([[[20, 140, 60], [250, 0, 100]], [[0, 250, 50], [10, 80, 200]]], dtype=np.uint8)
    original_cat, original_dog = cat.copy(), dog.copy()
    weight = ValueTracker(1)
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        paired = PairedPredictionInputs(weight, cat_pixels=cat, dog_pixels=dog)
        paired.scale(0.72).move_to([0.4, 0.25, 0])
        positions = [image.get_center().copy() for image in paired.images]
        for ratio in (1, 0.75, 0.52, 0.5, 0.48, 0.25, 0):
            weight.set_value(ratio)
            paired.images.update(0)
            expected = mixup_pixels(cat, dog, ratio)
            for image, position in zip(paired.images, positions):
                np.testing.assert_array_equal(image.get_pixel_array()[:, :, :3], expected)
                np.testing.assert_allclose(image.get_center(), position)
            np.testing.assert_array_equal(paired.images[0].get_pixel_array(),
                                          paired.images[1].get_pixel_array())
        paired.images[0].set_opacity(0.4)
        first_alpha = paired.images[0].get_pixel_array()[:, :, 3].copy()
        weight.set_value(0.37)
        paired.images.update(0)
        np.testing.assert_array_equal(paired.images[0].get_pixel_array()[:, :, 3], first_alpha)
        np.testing.assert_array_equal(paired.images[0].get_pixel_array()[:, :, :3],
                                      paired.images[1].get_pixel_array()[:, :, :3])

    np.testing.assert_array_equal(cat, original_cat)
    np.testing.assert_array_equal(dog, original_dog)
    np.testing.assert_array_equal(paired.cat_pixels, original_cat)
    np.testing.assert_array_equal(paired.dog_pixels, original_dog)
    assert not paired.cat_pixels.flags.writeable
    assert not paired.dog_pixels.flags.writeable


def test_probability_bars_keep_one_scale_and_fixed_positions_after_layout_changes(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        chart = PredictionChart(center_x=-3.4)
        chart.scale(0.8).move_to([1.2, -0.3, 0])
        baseline = chart.axes.c2p(0, 0)[1]
        x_positions = [chart.axes.c2p(index + 0.5, 0)[0] for index in range(10)]
        for method, weight in (("erm", 1), ("erm", 0.5), ("mixup", 0.25), ("mixup", 0)):
            probabilities = illustrative_probabilities(method, weight)
            chart.set_probabilities(probabilities)
            for index, (bar, probability) in enumerate(zip(chart.bars, probabilities)):
                assert bar.get_x() == pytest.approx(x_positions[index])
                assert bar.get_bottom()[1] == pytest.approx(baseline)
                assert bar.get_top()[1] == pytest.approx(chart.axes.c2p(index + 0.5, probability)[1])
            assert chart.argmax_marker.get_x() == pytest.approx(x_positions[int(np.argmax(probabilities))])
            np.testing.assert_array_equal(chart.probabilities, probabilities)


def voiceover_track(*, cached=True, paragraphs=PARAGRAPH_STARTS):
    return SceneVoiceover(
        Path("scene09.wav") if cached else None, 50.856 if cached else 45,
        [{"start": 0.1, "end": 5.5375, "text": "Hành vi dự đoán."}] if cached else [],
        [{"start": start} for start in paragraphs] if cached else [],
        [{"start": start} for start in PARAGRAPH_STARTS] if cached else [], 45,
    )


def bare_scene(track, *, enabled=True):
    from scene09_prediction_behavior import Scene09PredictionBehavior

    scene = Scene09PredictionBehavior.__new__(Scene09PredictionBehavior)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.voiceover_settings = VoiceoverSettings(enabled=enabled)
    scene.prepare_narration = Mock(return_value=track)
    scene._add_captions = Mock()
    for name in (
        "_add_chrome", "_introduce_comparison", "_show_same_architecture",
        "_show_erm_behavior", "_show_mixup_behavior", "_compare_small_changes",
        "_summarize_and_transition",
    ):
        setattr(scene, name, Mock())
    return scene


@pytest.mark.parametrize("enabled,cached", [(True, True), (False, True), (False, False)])
def test_scene09_keeps_its_existing_audio_timeline_even_when_muted(enabled, cached):
    track = voiceover_track(cached=cached)
    scene = bare_scene(track, enabled=enabled)

    scene.construct()

    scene.prepare_narration.assert_called_once_with(9)
    scene._add_captions.assert_called_once_with(track.cues)
    assert scene._actual_times == (ACTUAL_TIMES if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(9) == (12.75 if cached else 9)
    assert scene.narration_time(22) == (24.7 if cached else 22)
    assert scene.narration_time(39) == (41.9125 if cached else 39)
    assert scene.narration_time(45) == track.duration


@pytest.mark.parametrize("paragraphs", [(), PARAGRAPH_STARTS[:-1]])
def test_scene09_rejects_missing_speech_boundaries_before_drawing(paragraphs):
    scene = bare_scene(voiceover_track(paragraphs=paragraphs))

    with pytest.raises(ValueError, match="timestamp|paragraph"):
        scene.construct()

    scene._add_captions.assert_not_called()
    scene._add_chrome.assert_not_called()


def test_scene09_is_available_through_the_shared_render_command():
    from render import SCENES
    from scene09_prediction_behavior import Scene09PredictionBehavior

    assert SCENES[9] == (Scene09PredictionBehavior, "scene09_prediction_behavior")


