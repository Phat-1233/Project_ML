"""Check actual image transforms, canonical samples and speech synchronization."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig

from mixup_visuals.augmentation_visuals import AugmentationRow, flip_image, mixup_handoff
from mixup_visuals.components import image_card
from mixup_visuals.voiceover import SceneVoiceover
from scene03_augmentation import Scene03Augmentation


@pytest.fixture(autouse=True)
def isolated_manim_cache(tmp_path):
    with tempconfig({"media_dir": str(tmp_path)}):
        yield


def test_flip_reflects_pixels_without_rotating_the_frame_or_label():
    original = image_card("cat")
    variant = original.copy()
    source_pixels = original[1].get_pixel_array().copy()
    frame_points = variant[0].points.copy()
    caption_points = [glyph.points.copy() for glyph in variant[2]]
    width = variant[1].width
    animation = flip_image(variant[1])
    animation.begin()
    animation.interpolate(0.5)
    assert variant[1].width < width * 0.03
    animation.interpolate(1)
    animation.finish()

    np.testing.assert_array_equal(variant[1].get_pixel_array(), source_pixels[:, ::-1])
    np.testing.assert_array_equal(original[1].get_pixel_array(), source_pixels)
    np.testing.assert_array_equal(variant[0].points, frame_points)
    for glyph, points in zip(variant[2], caption_points):
        np.testing.assert_array_equal(glyph.points, points)
    assert variant[1].width == pytest.approx(width)


def test_variants_preserve_the_class_and_canonical_scene04_pair():
    row = AugmentationRow(transformed=True)
    original = row.original[1]
    flipped, rotated, scaled = (card[1] for card in row.variants)
    np.testing.assert_array_equal(flipped.get_pixel_array(), original.get_pixel_array()[:, ::-1])
    np.testing.assert_array_equal(rotated.get_pixel_array(), original.get_pixel_array())
    np.testing.assert_array_equal(scaled.get_pixel_array(), original.get_pixel_array())
    direction = rotated.points[1] - rotated.points[0]
    assert np.degrees(np.arctan2(direction[1], direction[0])) == pytest.approx(15)
    assert scaled.width == pytest.approx(original.width * 0.85)
    assert [card[2].original_text for card in row.cards] == ["Cat"] * 4

    handoff = mixup_handoff()
    cat, dog = handoff[0], handoff[2]
    np.testing.assert_array_equal(cat[1].get_pixel_array(), original.get_pixel_array())
    np.testing.assert_array_equal(dog[1].get_pixel_array(), image_card("dog")[1].get_pixel_array())
    assert cat.get_x() < dog.get_x()
    assert [handoff[index].original_text for index in (1, 3, 4)] == ["+", "=", "?"]


@pytest.mark.parametrize("cached", [True, False])
def test_scene03_anchors_domain_rotation_to_its_sentence_and_holds_to_audio_end(cached):
    paragraphs = (0.1, 6.3375, 15.0375, 28.1375, 34.475, 42.5625)
    sentences = (0.1, 6.3375, 15.0375, 19.7625, 28.1375, 34.475, 42.5625)
    track = SceneVoiceover(
        Path("scene03.wav") if cached else None, 50.208 if cached else 45,
        [{"start": 0.1, "end": 6.3375, "text": "Data Augmentation."}] if cached else [],
        [{"start": value} for value in paragraphs] if cached else [],
        [{"start": value} for value in sentences] if cached else [], 45,
    )
    scene = Scene03Augmentation.__new__(Scene03Augmentation)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.prepare_narration = Mock(return_value=track)
    scene._add_captions = Mock()
    for method in ("_add_chrome", "_introduce_augmentation", "_augment_cat",
                   "_compare_domains", "_rotate_examples", "_explain_expertise",
                   "_same_class", "_transition"):
        setattr(scene, method, Mock())

    scene.construct()

    scene.prepare_narration.assert_called_once_with(3)
    scene._add_captions.assert_called_once_with(track.cues)
    expected = (0, 6.3375, 15.0375, 19.7625, 28.1375, 34.475, 42.5625, 50.208)
    assert scene._actual_times == (expected if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(17) == (19.7625 if cached else 17)
    assert scene.narration_time(45) == track.duration


def test_scene03_rejects_missing_speech_boundaries_before_animating():
    scene = Scene03Augmentation.__new__(Scene03Augmentation)
    scene.prepare_narration = Mock(return_value=SceneVoiceover(
        Path("scene03.wav"), 50.208, [], [], [], 45,
    ))
    with pytest.raises(ValueError, match="six paragraph and seven sentence timestamps"):
        scene.construct()
