"""Verify CIFAR-10 soft targets and Scene 06's existing narration timeline."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import MathTex, VGroup, tempconfig

from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.label_interpolation import (
    CAT_ONE_HOT, DOG_ONE_HOT, LabelVector, LambdaSlider, SoftLabelChart,
    interpolate_labels,
)
from mixup_visuals.mixup_intro import MixupDiagram
from mixup_visuals.theme import label
from mixup_visuals.voiceover import SceneVoiceover, VoiceoverSettings
from scene06_label_interpolation import Scene06LabelInterpolation


PARAGRAPH_STARTS = (
    0.1, 5.275, 10.6375, 15.8625, 20.975,
    29.975, 36.9625, 44.1875, 57.2125,
)


@pytest.fixture(autouse=True)
def isolated_manim_cache(tmp_path):
    # DecimalNumber also writes glyph caches when tracker updates change text.
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        yield


@pytest.mark.parametrize("weight", [0, 0.25, 0.5, 0.7, 1])
def test_soft_target_uses_standard_cifar10_indices_and_cat_weight(weight):
    expected = np.zeros(10)
    expected[3], expected[5] = weight, 1 - weight

    target = interpolate_labels(weight)

    np.testing.assert_allclose(target, expected)
    assert target.sum() == pytest.approx(1)
    assert np.all(target >= 0)
    assert np.count_nonzero(target) == (1 if weight in (0, 1) else 2)


@pytest.mark.parametrize("weight", [-0.01, 1.01, np.nan, np.inf, -np.inf])
def test_soft_target_rejects_nonconvex_or_nonfinite_weights(weight):
    with pytest.raises(ValueError):
        interpolate_labels(weight)


def test_each_soft_target_is_independent_of_previous_outputs():
    previous = interpolate_labels(0.7)
    previous[:] = -100

    np.testing.assert_array_equal(interpolate_labels(1), np.eye(10)[3])
    np.testing.assert_array_equal(interpolate_labels(0), np.eye(10)[5])
    np.testing.assert_allclose(
        interpolate_labels(0.7), [0, 0, 0, 0.7, 0, 0.3, 0, 0, 0, 0],
    )


def test_source_one_hot_labels_are_read_only():
    np.testing.assert_array_equal(CAT_ONE_HOT, np.eye(10)[3])
    np.testing.assert_array_equal(DOG_ONE_HOT, np.eye(10)[5])
    for source in (CAT_ONE_HOT, DOG_ONE_HOT):
        with pytest.raises(ValueError):
            source[0] = 1


def test_one_tracker_keeps_image_soft_target_and_slider_consistent_after_layout_changes(tmp_path):
    with tempconfig({"media_dir": str(tmp_path)}):
        diagram = MixupDiagram(0.7)
        chart = SoftLabelChart(diagram.weight)
        slider = LambdaSlider(diagram.weight)
    original_cat = diagram.cat[1].get_pixel_array().copy()
    original_dog = diagram.dog[1].get_pixel_array().copy()
    diagram.group.scale(0.5).move_to([-3, 1, 0])
    chart.scale(0.72).move_to([3, 0.3, 0])
    slider.scale(0.7).move_to([-3, -1.8, 0])
    chart_axis_bottom = chart.y_axis.get_start().copy()
    chart_axis_top = chart.y_axis.get_end().copy()

    for weight in (1, 0, 0.5, 0.7):
        diagram.weight.set_value(weight)
        diagram.group.update(0)
        chart.update(0)
        slider.update(0)
        target = interpolate_labels(weight)

        np.testing.assert_array_equal(
            diagram.image.get_pixel_array()[:, :, :3],
            mixup_pixels(original_cat[:, :, :3], original_dog[:, :, :3], weight),
        )
        np.testing.assert_allclose(chart.y_axis.get_start(), chart_axis_bottom)
        np.testing.assert_allclose(chart.y_axis.get_end(), chart_axis_top)
        for index, value in enumerate(target):
            assert chart.numbers[index].get_value() == pytest.approx(value)
            if value:
                assert chart.bars[index].height == pytest.approx(chart.plot_height * value)
                assert chart.bars[index].get_bottom()[1] == pytest.approx(chart_axis_bottom[1])
            else:
                assert chart.bars[index].get_fill_opacity() == 0
        np.testing.assert_allclose(
            slider.knob.get_center(),
            slider.track.get_start() + weight * slider.track.get_vector(),
        )
        assert slider.value_label.get_value() == pytest.approx(weight)

    np.testing.assert_array_equal(diagram.cat[1].get_pixel_array(), original_cat)
    np.testing.assert_array_equal(diagram.dog[1].get_pixel_array(), original_dog)


def test_vector_to_chart_animation_completes_and_retains_live_targets():
    scene = Scene06LabelInterpolation()
    scene._add_chrome()
    scene.cat_vector = LabelVector(0.7 * CAT_ONE_HOT)
    scene.dog_vector = LabelVector(0.3 * DOG_ONE_HOT)
    scene.label_names = VGroup(MathTex("y_i"), MathTex("y_j"))
    scene.headline = label("Mix the labels", 28)
    scene.result_vector = LabelVector(interpolate_labels(0.7))
    scene.add(scene.cat_vector, scene.dog_vector, scene.label_names,
              scene.headline, scene.result_vector)
    scene._hold_to = Mock()

    def play_animation_frames(*args, **kwargs):
        """Run Manim's animation lifecycle without encoding video frames."""
        animations = scene.compile_animations(*args, **kwargs)
        for animation in animations:
            animation._setup_scene(scene)
            animation.begin()
        for alpha in np.linspace(0, 1, 9):
            for animation in animations:
                animation.update_mobjects(1 / 15)
                animation.interpolate(alpha)
            scene.update_mobjects(1 / 15)
        for animation in animations:
            animation.finish()
            animation.clean_up_from_scene(scene)
        scene.update_mobjects(0)

    scene.play = play_animation_frames

    # Live DecimalNumber updaters can change glyph point counts after Manim
    # aligns a Transform. Exercise interpolation, not only static chart values.
    scene._show_soft_target()

    assert scene.chart in scene.mobjects
    for weight in (1, 0, 0.7):
        scene.diagram.weight.set_value(weight)
        scene.update_mobjects(0)
        np.testing.assert_allclose(
            [number.get_value() for number in scene.chart.numbers],
            interpolate_labels(weight),
        )


def bare_scene(track, *, enabled=True):
    scene = Scene06LabelInterpolation.__new__(Scene06LabelInterpolation)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.voiceover_settings = VoiceoverSettings(enabled=enabled)
    scene.prepare_narration = Mock(return_value=track)
    scene._add_captions = Mock()
    for method in (
        "_add_chrome", "_question_labels", "_reject_cat", "_reject_dog",
        "_interpolate_labels", "_show_weighted_labels", "_show_soft_target",
        "_synchronize_lambda", "_train_model", "_transition",
    ):
        setattr(scene, method, Mock())
    return scene


@pytest.mark.parametrize("enabled,cached", [(True, True), (False, True), (False, False)])
def test_scene06_follows_its_audio_timeline_even_when_voiceover_is_muted(enabled, cached):
    track = SceneVoiceover(
        Path("scene06.wav") if cached else None, 65.4 if cached else 50,
        [{"start": 0.1, "end": 5.275, "text": "Label interpolation."}] if cached else [],
        [{"start": start} for start in PARAGRAPH_STARTS] if cached else [],
        [], 50,
    )
    scene = bare_scene(track, enabled=enabled)

    scene.construct()

    scene.prepare_narration.assert_called_once_with(6)
    scene._add_captions.assert_called_once_with(track.cues)
    expected = (0, *PARAGRAPH_STARTS[1:], 65.4)
    assert scene._actual_times == (expected if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(15) == (20.975 if cached else 15)
    assert scene.narration_time(30) == (36.9625 if cached else 30)
    assert scene.narration_time(40) == (44.1875 if cached else 40)
    assert scene.narration_time(47) == (57.2125 if cached else 47)
    assert scene.narration_time(50) == track.duration


@pytest.mark.parametrize("paragraph_count", [0, 8, 10])
def test_scene06_rejects_incomplete_speech_boundaries_before_drawing(paragraph_count):
    starts = (*PARAGRAPH_STARTS, 64)
    scene = bare_scene(SceneVoiceover(
        Path("scene06.wav"), 65.4, [],
        [{"start": start} for start in starts[:paragraph_count]], [], 50,
    ))

    with pytest.raises(ValueError, match="nine paragraph"):
        scene.construct()

    scene._add_chrome.assert_not_called()
    scene._add_captions.assert_not_called()


def test_scene06_is_available_through_the_shared_render_command():
    from render import SCENES

    assert SCENES[6] == (Scene06LabelInterpolation, "scene06_label_interpolation")
