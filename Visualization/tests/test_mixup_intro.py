"""Verify pixel/label agreement, immutable sources and Scene 04 audio timing."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig

from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.mixup_intro import INPUT_LAYOUT, MixupDiagram
from mixup_visuals.voiceover import SceneVoiceover
from scene04_mixup_intro import Scene04MixupIntro


def test_blend_uses_corresponding_rgb_values_and_cat_weight_without_mutation():
    cat = np.array([[[200, 100, 50], [5, 255, 0]]], dtype=np.uint8)
    dog = np.array([[[100, 200, 150], [255, 5, 100]]], dtype=np.uint8)
    cat_before, dog_before = cat.copy(), dog.copy()
    np.testing.assert_array_equal(mixup_pixels(cat, dog, 1), cat)
    np.testing.assert_array_equal(mixup_pixels(cat, dog, 0), dog)
    np.testing.assert_array_equal(
        mixup_pixels(cat, dog, 0.7), [[[170, 130, 80], [80, 180, 30]]],
    )
    np.testing.assert_array_equal(cat, cat_before)
    np.testing.assert_array_equal(dog, dog_before)


@pytest.mark.parametrize("weight", [-0.01, 1.01, np.nan, np.inf])
def test_blend_rejects_weights_outside_a_convex_combination(weight):
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Cat weight"):
        mixup_pixels(pixels, pixels, weight)


def test_blend_rejects_different_shapes_channels_or_scales():
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="equally shaped RGB"):
        mixup_pixels(pixels, pixels[:1], 0.5)
    with pytest.raises(ValueError, match="equally shaped RGB"):
        mixup_pixels(pixels[:, :, :1], pixels[:, :, :1], 0.5)
    with pytest.raises(ValueError, match="same uint8"):
        mixup_pixels(pixels, pixels.astype(float) / 255, 0.5)


def test_displayed_pixels_and_label_widths_follow_one_tracker_after_layout_changes(tmp_path):
    with tempconfig({"media_dir": str(tmp_path)}):
        diagram = MixupDiagram()
    cat_before = diagram.cat[1].get_pixel_array().copy()
    dog_before = diagram.dog[1].get_pixel_array().copy()
    diagram.group.scale(0.62).move_to([0, 1.4, 0])
    for weight in (0, 0.25, 0.5, 0.7, 1):
        diagram.weight.set_value(weight)
        diagram.group.update(0)
        np.testing.assert_array_equal(
            diagram.image.get_pixel_array()[:, :, :3],
            mixup_pixels(cat_before[:, :, :3], dog_before[:, :, :3], weight),
        )
        assert diagram.cat_fill.width == pytest.approx(
            max(diagram.bar_outline.width * weight, 1e-6),
        )
        assert diagram.dog_fill.width == pytest.approx(
            max(diagram.bar_outline.width * (1 - weight), 1e-6),
        )
        assert diagram.cat_fill.get_left()[0] == pytest.approx(
            diagram.bar_outline.get_left()[0], abs=1e-6,
        )
        assert diagram.dog_fill.get_right()[0] == pytest.approx(
            diagram.bar_outline.get_right()[0], abs=1e-6,
        )
        assert diagram.cat_fill.get_fill_opacity() == float(weight > 0)
        assert diagram.dog_fill.get_fill_opacity() == float(weight < 1)
    np.testing.assert_array_equal(diagram.cat[1].get_pixel_array(), cat_before)
    np.testing.assert_array_equal(diagram.dog[1].get_pixel_array(), dog_before)


def test_input_handoff_keeps_cat_left_dog_right_and_space_for_notation(tmp_path):
    with tempconfig({"media_dir": str(tmp_path)}):
        diagram = MixupDiagram(0.7, layout=INPUT_LAYOUT)
    for frame, position in zip((diagram.cat[0], diagram.frame, diagram.dog[0]), INPUT_LAYOUT):
        np.testing.assert_allclose(frame.get_center(), position)
    assert diagram.cat[2].original_text == "Cat"
    assert diagram.dog[2].original_text == "Dog"
    assert diagram.frame.get_bottom()[1] > -2.8


@pytest.mark.parametrize("cached", [True, False])
def test_scene04_uses_its_own_paragraphs_sentence_and_complete_audio_duration(cached):
    paragraphs = (0.1, 10.1, 19.8375, 27.2375, 33.3375, 46.9375, 54.3125)
    sentences = (*paragraphs[:5], 43.5, *paragraphs[5:])
    track = SceneVoiceover(
        Path("scene04.wav") if cached else None, 58.224 if cached else 45,
        [{"start": 0.1, "end": 10.1, "text": "Mixup."}] if cached else [],
        [{"start": start} for start in paragraphs] if cached else [],
        [{"start": start} for start in sentences] if cached else [], 45,
    )
    scene = Scene04MixupIntro.__new__(Scene04MixupIntro)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.prepare_narration = Mock(return_value=track)
    scene._add_captions = Mock()
    for method in ("_add_chrome", "_introduce_mixup", "_combine_inputs",
                   "_show_image_example", "_combine_labels", "_show_data_types",
                   "_name_data_agnostic", "_learn_between_samples", "_transition"):
        setattr(scene, method, Mock())
    scene.construct()
    scene.prepare_narration.assert_called_once_with(4)
    scene._add_captions.assert_called_once_with(track.cues)
    expected = (0, 10.1, 19.8375, 27.2375, 33.3375, 43.5, 46.9375, 54.3125, 58.224)
    assert scene._actual_times == (expected if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(34) == (43.5 if cached else 34)
    assert scene.narration_time(45) == track.duration


def test_scene04_rejects_missing_audio_boundaries_before_animating():
    scene = Scene04MixupIntro.__new__(Scene04MixupIntro)
    scene.prepare_narration = Mock(return_value=SceneVoiceover(
        Path("scene04.wav"), 58.224, [], [], [], 45,
    ))
    with pytest.raises(ValueError, match="seven paragraph and eight sentence timestamps"):
        scene.construct()
