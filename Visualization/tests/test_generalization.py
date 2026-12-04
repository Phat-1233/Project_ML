"""Check the toy errors, visual coordinates and Scene 10's narration clock."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig

from mixup_visuals.erm_models import (
    TRAINING_CLASSES as ERM_TRAINING_CLASSES,
    TRAINING_POINTS as ERM_TRAINING_POINTS,
)
from mixup_visuals.generalization_models import (
    MODEL_KINDS, TEST_CLASSES, TEST_POINTS, TRAINING_CLASSES, TRAINING_POINTS,
    boundary_x, error_mask, error_rate, generalization_gap, predict_classes,
)
from mixup_visuals.voiceover import SceneVoiceover, VoiceoverSettings
from mixup_visuals.generalization_visuals import GeneralizationErrorChart, ToyDecisionPanel


PARAGRAPH_STARTS = (0.1, 5.275, 16.8375, 25.2375, 32.35, 40.5125)
SENTENCE_STARTS = (*PARAGRAPH_STARTS, 44.6)
ACTUAL_TIMES = (0, 5.275, 16.8375, 25.2375, 32.35, 40.5125, 44.6, 48.768)


def test_the_comparison_reuses_one_fixed_training_and_test_dataset():
    assert TRAINING_POINTS is ERM_TRAINING_POINTS
    assert TRAINING_CLASSES is ERM_TRAINING_CLASSES
    assert TRAINING_POINTS.shape == (14, 2)
    assert TEST_POINTS.shape == (12, 2)
    assert TEST_CLASSES.shape == (12,)
    assert set(TEST_CLASSES) == {0, 1}
    for values in (TRAINING_POINTS, TRAINING_CLASSES, TEST_POINTS, TEST_CLASSES):
        assert not values.flags.writeable
        assert np.all(np.isfinite(values))


@pytest.mark.parametrize("kind,test_errors", [("erm", 3), ("mixup", 1)])
def test_toy_error_rates_match_the_classifications_of_the_visible_samples(kind, test_errors):
    training_errors = predict_classes(kind, TRAINING_POINTS) != TRAINING_CLASSES
    held_out_errors = predict_classes(kind, TEST_POINTS) != TEST_CLASSES

    np.testing.assert_array_equal(error_mask(kind, "train"), training_errors)
    np.testing.assert_array_equal(error_mask(kind, "test"), held_out_errors)
    assert training_errors.sum() == 0
    assert held_out_errors.sum() == test_errors
    assert error_rate(kind, "train") == 0
    assert error_rate(kind, "test") == pytest.approx(test_errors / 12)
    assert generalization_gap(kind) == pytest.approx(test_errors / 12)


def test_the_illustrated_smaller_gap_also_has_lower_test_error():
    assert error_rate("mixup", "test") < error_rate("erm", "test")
    assert generalization_gap("mixup") < generalization_gap("erm")
    assert error_rate("mixup", "test") == pytest.approx(1 / 12)
    assert error_rate("erm", "test") == pytest.approx(0.25)


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_the_boundary_and_predictions_share_the_cat_left_dog_right_convention(kind):
    vertical = np.linspace(-1.8, 1.8, 23)
    boundary = boundary_x(kind, vertical)
    cat_side = np.column_stack((boundary - 0.05, vertical))
    dog_side = np.column_stack((boundary + 0.05, vertical))

    np.testing.assert_array_equal(predict_classes(kind, cat_side), np.zeros(23, dtype=int))
    np.testing.assert_array_equal(predict_classes(kind, dog_side), np.ones(23, dtype=int))


def test_the_underfit_boundary_misses_three_of_the_same_training_samples():
    mistakes = predict_classes("underfit", TRAINING_POINTS) != TRAINING_CLASSES

    assert mistakes.sum() == 3
    np.testing.assert_array_equal(error_mask("underfit", "train"), mistakes)
    assert error_rate("underfit", "train") == pytest.approx(3 / 14)


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_plot_samples_and_mistake_crosses_match_the_shared_dataset_and_classifier(kind, tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        panel = ToyDecisionPanel(kind, center_x=-3.45)
        panel.all.scale(0.85).move_to([0.8, -0.1, 0])

        for split, values, markers, crosses in (
            ("train", TRAINING_POINTS, panel.training_points, panel.training_errors),
            ("test", TEST_POINTS, panel.test_points, panel.test_errors),
        ):
            assert len(markers) == len(values)
            for marker, value in zip(markers, values):
                np.testing.assert_allclose(marker.get_center(), panel.axes.c2p(*value), atol=1e-7)
                if split == "train":
                    assert marker.get_fill_opacity() > 0
                else:
                    assert marker.get_fill_opacity() == 0

            expected_errors = np.flatnonzero(error_mask(kind, split))
            assert len(crosses) == len(expected_errors)
            marked_indices = [
                int(np.argmin([np.linalg.norm(cross.get_center() - marker.get_center())
                               for marker in markers]))
                for cross in crosses
            ]
            np.testing.assert_array_equal(sorted(marked_indices), expected_errors)
        assert panel.boundary.get_fill_opacity() == 0


def test_both_plots_keep_the_same_axes_and_data_limits(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        erm = ToyDecisionPanel("erm", center_x=-3.45)
        mixup = ToyDecisionPanel("mixup", center_x=3.45)

        np.testing.assert_array_equal(erm.axes.x_range, mixup.axes.x_range)
        np.testing.assert_array_equal(erm.axes.y_range, mixup.axes.y_range)
        assert erm.axes.x_length == mixup.axes.x_length
        assert erm.axes.y_length == mixup.axes.y_length


def test_error_bar_heights_equal_sample_error_percentages_without_inventing_nonzero_training_error(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        chart = GeneralizationErrorChart()
        chart.all.scale(0.8).move_to([0.4, 0.3, 0])

        baseline = chart.axes.c2p(0, 0)[1]
        for kind in ("erm", "mixup"):
            for split in ("train", "test"):
                bar = chart.bars[kind][split]
                x = chart.bar_positions[kind][split]
                percentage = 100 * error_rate(kind, split)
                assert bar.get_x() == pytest.approx(chart.axes.c2p(x, 0)[0])
                assert bar.get_bottom()[1] == pytest.approx(baseline)
                assert bar.get_top()[1] == pytest.approx(chart.axes.c2p(x, percentage)[1])
                if split == "train":
                    assert bar.height == 0


def voiceover_track(*, cached=True, paragraphs=PARAGRAPH_STARTS, sentences=SENTENCE_STARTS):
    return SceneVoiceover(
        Path("scene10.wav") if cached else None, 48.768 if cached else 35,
        [{"start": 0.1, "end": 5.275, "text": "Từ Regularization đến Generalization."}] if cached else [],
        [{"start": start} for start in paragraphs] if cached else [],
        [{"start": start} for start in sentences] if cached else [], 35,
    )


def bare_scene(track, *, enabled=True):
    from scene10_generalization import Scene10Generalization

    scene = Scene10Generalization.__new__(Scene10Generalization)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.voiceover_settings = VoiceoverSettings(enabled=enabled)
    scene.prepare_narration = Mock(return_value=track)
    scene._add_captions = Mock()
    for name in (
        "_add_chrome", "_show_training_fit", "_compare_generalization", "_contrast_weight_penalty",
        "_show_mixup_objective", "_show_underfitting", "_prepare_experiments", "_transition_to_evidence",
    ):
        setattr(scene, name, Mock())
    return scene


@pytest.mark.parametrize("enabled,cached", [(True, True), (False, True), (False, False)])
def test_scene10_keeps_the_full_existing_audio_timeline_including_when_muted(enabled, cached):
    track = voiceover_track(cached=cached)
    scene = bare_scene(track, enabled=enabled)

    scene.construct()

    scene.prepare_narration.assert_called_once_with(10)
    scene._add_captions.assert_called_once_with(track.cues)
    assert scene._actual_times == (ACTUAL_TIMES if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(13) == (16.8375 if cached else 13)
    assert scene.narration_time(23) == (32.35 if cached else 23)
    assert scene.narration_time(32) == (44.6 if cached else 32)
    assert scene.narration_time(35) == track.duration


@pytest.mark.parametrize("paragraphs,sentences", [
    ((), SENTENCE_STARTS),
    (PARAGRAPH_STARTS[:-1], SENTENCE_STARTS),
    (PARAGRAPH_STARTS, ()),
    (PARAGRAPH_STARTS, SENTENCE_STARTS[:-1]),
])
def test_scene10_rejects_missing_speech_boundaries_before_drawing(paragraphs, sentences):
    scene = bare_scene(voiceover_track(paragraphs=paragraphs, sentences=sentences))

    with pytest.raises(ValueError, match="timestamp|paragraph|sentence"):
        scene.construct()

    scene._add_captions.assert_not_called()
    scene._add_chrome.assert_not_called()


def test_scene10_is_available_through_the_shared_render_command():
    from render import SCENES
    from scene10_generalization import Scene10Generalization

    assert SCENES[10] == (Scene10Generalization, "scene10_generalization")
