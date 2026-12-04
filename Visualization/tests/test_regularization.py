"""Verify the toy probability curves and the soft-target loss comparison."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig

from mixup_visuals.regularization import (
    TARGET_WEIGHTS, InterpolationStrip, RegularizationPlot, mean_target_loss,
    prediction, soft_cross_entropy,
)
from mixup_visuals.voiceover import SceneVoiceover, VoiceoverSettings


KINDS = ("linear", "s_curve", "oscillating")
PARAGRAPH_STARTS = (0.1, 8.425, 18.35, 27.6875, 33.725, 41.25, 48.3875, 58.3625, 65.45)
SENTENCE_STARTS = (0.1, 8.425, 12.45, 18.35, 27.6875, 33.725, 41.25, 48.3875, 58.3625, 65.45)
ACTUAL_TIMES = (0, 8.425, 12.45, 18.35, 27.6875, 33.725, 41.25, 48.3875, 58.3625, 65.45, 70.128)


@pytest.mark.parametrize("kind", KINDS)
def test_every_illustrative_curve_agrees_at_the_observed_endpoints(kind):
    weights = np.linspace(0, 1, 10001)
    values = prediction(kind, weights)

    np.testing.assert_array_equal(values[[0, -1]], [0, 1])
    assert np.all(np.isfinite(values))
    assert np.all((values >= 0) & (values <= 1))
    np.testing.assert_array_equal(soft_cross_entropy([0, 1], values[[0, -1]]), [0, 0])


def test_curves_disagree_between_samples_without_relabeling_the_lambda_axis():
    weights = np.asarray(TARGET_WEIGHTS)
    np.testing.assert_array_equal(weights, [0.25, 0.5, 0.75])
    np.testing.assert_array_equal(prediction("linear", weights), weights)
    np.testing.assert_allclose(prediction("s_curve", weights), [0.15625, 0.5, 0.84375])
    np.testing.assert_allclose(
        prediction("oscillating", weights), [0.34280776503073435, 0.325, 0.8428077650307343],
    )


def test_soft_cross_entropy_has_the_correct_boundary_limits():
    np.testing.assert_array_equal(soft_cross_entropy([0, 1], [0, 1]), [0, 0])
    assert np.isposinf(soft_cross_entropy(0, 1))
    assert np.isposinf(soft_cross_entropy(1, 0))
    assert np.isposinf(soft_cross_entropy(0.25, 0))
    assert np.isposinf(soft_cross_entropy(0.75, 1))


def test_matching_a_soft_target_minimizes_cross_entropy_with_nonzero_loss():
    targets = np.asarray(TARGET_WEIGHTS)
    entropy = -targets * np.log(targets) - (1 - targets) * np.log1p(-targets)
    optimum = soft_cross_entropy(targets, targets)
    candidate_predictions = np.linspace(0.001, 0.999, 2001)

    np.testing.assert_allclose(optimum, entropy)
    assert np.all(optimum > 0)
    assert np.all(soft_cross_entropy(targets[:, None], candidate_predictions) >= optimum[:, None])


def test_mean_loss_cards_use_the_actual_predictions_at_all_three_targets():
    expected = {
        "linear": 0.6059391565991873,
        "s_curve": 0.6253815769786182,
        "oscillating": 0.6439334901780535,
    }
    for kind, value in expected.items():
        assert mean_target_loss(kind) == pytest.approx(value)
        assert mean_target_loss(kind) == pytest.approx(
            np.mean(soft_cross_entropy(TARGET_WEIGHTS, prediction(kind, TARGET_WEIGHTS))),
        )
    assert mean_target_loss("linear") < mean_target_loss("s_curve") < mean_target_loss("oscillating")
    # Ranking the means does not imply the same ranking at every target.
    assert soft_cross_entropy(0.25, prediction("oscillating", 0.25)) < soft_cross_entropy(
        0.25, prediction("s_curve", 0.25),
    )


def test_plot_markers_use_the_same_probability_coordinates_as_the_loss(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        plot = RegularizationPlot()

        for marker, weight in zip(plot.targets, TARGET_WEIGHTS):
            np.testing.assert_allclose(marker.get_center(), plot.axes.c2p(weight, weight))
        for kind in KINDS:
            curve = plot.curves[kind]
            np.testing.assert_allclose(curve.get_start(), plot.axes.c2p(0, 0), atol=1e-7)
            np.testing.assert_allclose(curve.get_end(), plot.axes.c2p(1, 1), atol=1e-7)
            for marker, weight in zip(plot.predictions_for(kind), TARGET_WEIGHTS):
                np.testing.assert_allclose(
                    marker.get_center(), plot.axes.c2p(weight, prediction(kind, weight)), atol=1e-7,
                )


def test_residuals_connect_predictions_to_targets_and_omit_exact_matches(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        plot = RegularizationPlot()

        for kind, expected_count in (("linear", 0), ("s_curve", 2), ("oscillating", 3)):
            residuals = plot.residuals_for(kind)
            assert len(residuals) == expected_count
            expected_weights = [weight for weight in TARGET_WEIGHTS
                                if abs(prediction(kind, weight) - weight) > 1e-12]
            for line, weight in zip(residuals, expected_weights):
                np.testing.assert_allclose(
                    line.get_start(), plot.axes.c2p(weight, prediction(kind, weight)), atol=1e-7,
                )
                np.testing.assert_allclose(line.get_end(), plot.axes.c2p(weight, weight), atol=1e-7)


def test_interpolated_samples_align_with_the_graph_and_preserve_dog_to_cat_order(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        plot = RegularizationPlot()
        strip = InterpolationStrip()

        assert len(strip.samples) == len(TARGET_WEIGHTS)
        assert strip.endpoint_labels[0].text.replace(" ", "") == "B/Dog"
        assert strip.endpoint_labels[1].text.replace(" ", "") == "A/Cat"
        assert strip.endpoints[0].get_x() < strip.endpoints[1].get_x()
        for marker, guide, target, weight in zip(
            strip.markers, plot.guides, plot.targets, TARGET_WEIGHTS,
        ):
            assert marker.get_x() == pytest.approx(plot.axes.c2p(weight, 0)[0])
            np.testing.assert_allclose(guide.get_start(), plot.axes.c2p(weight, 0), atol=1e-7)
            np.testing.assert_allclose(guide.get_end(), target.get_center(), atol=1e-7)


def voiceover_track(*, cached=True, paragraphs=PARAGRAPH_STARTS, sentences=SENTENCE_STARTS):
    return SceneVoiceover(
        Path("scene08.wav") if cached else None, 70.128 if cached else 60,
        [{"start": 0.1, "end": 8.425, "text": "Cơ chế regularization."}] if cached else [],
        [{"start": start} for start in paragraphs] if cached else [],
        [{"start": start} for start in sentences] if cached else [], 60,
    )


def bare_scene(track, *, enabled=True):
    from scene08_regularization import Scene08Regularization

    scene = Scene08Regularization.__new__(Scene08Regularization)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.voiceover_settings = VoiceoverSettings(enabled=enabled)
    scene.prepare_narration = Mock(return_value=track)
    scene._add_captions = Mock()
    for name in (
        "_add_chrome", "_recall_erm", "_build_erm", "_highlight_endpoints",
        "_compare_hypotheses", "_add_targets", "_compare_predictions",
        "_explain_loss", "_encourage_linearity", "_show_unchanged_network", "_finish_regularization",
    ):
        setattr(scene, name, Mock())
    return scene


@pytest.mark.parametrize("enabled,cached", [(True, True), (False, True), (False, False)])
def test_scene08_uses_its_full_existing_audio_timeline_including_when_muted(enabled, cached):
    track = voiceover_track(cached=cached)
    scene = bare_scene(track, enabled=enabled)

    scene.construct()

    scene.prepare_narration.assert_called_once_with(8)
    scene._add_captions.assert_called_once_with(track.cues)
    assert scene._actual_times == (ACTUAL_TIMES if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(7) == (12.45 if cached else 7)
    assert scene.narration_time(31) == (41.25 if cached else 31)
    assert scene.narration_time(55) == (65.45 if cached else 55)
    assert scene.narration_time(60) == track.duration


@pytest.mark.parametrize("paragraphs,sentences", [
    ((), SENTENCE_STARTS),
    (PARAGRAPH_STARTS[:-1], SENTENCE_STARTS),
    (PARAGRAPH_STARTS, ()),
    (PARAGRAPH_STARTS, SENTENCE_STARTS[:-1]),
])
def test_scene08_rejects_incomplete_audio_timing_before_drawing(paragraphs, sentences):
    scene = bare_scene(voiceover_track(paragraphs=paragraphs, sentences=sentences))

    with pytest.raises(ValueError, match="timestamp|paragraph|sentence"):
        scene.construct()

    scene._add_captions.assert_not_called()
    scene._add_chrome.assert_not_called()


def test_scene08_is_registered_with_the_shared_render_command():
    from render import SCENES
    from scene08_regularization import Scene08Regularization

    assert SCENES[8] == (Scene08Regularization, "scene08_regularization")

