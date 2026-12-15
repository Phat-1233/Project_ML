"""Check actual image transforms, canonical samples and speech synchronization."""

import csv
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import PI, Rotate, linear, tempconfig

from mixup_visuals.augmentation_visuals import (
    AugmentationRow, XRAY_IMAGE_PATH, flip_image, mixup_handoff, xray_card,
)
from mixup_visuals.components import image_card
from mixup_visuals.theme import HIGHLIGHT_COLOR
from mixup_visuals.voiceover import SceneVoiceover
from scene03_augmentation import Scene03Augmentation
from english_scene_fixture import english_track, bind_english_track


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


def xray_reference_box():
    with XRAY_IMAGE_PATH.with_name("BBox_List_2017.csv").open(encoding="utf-8") as source:
        row = next(row for row in csv.reader(source) if row[0] == XRAY_IMAGE_PATH.name)
    return np.array(row[2:6], dtype=float)


def displayed_pixel_box(image, box):
    height, width = image.get_pixel_array().shape[:2]
    return np.array([
        (box.get_left()[0] - image.get_left()[0]) / image.width * width,
        (image.get_top()[1] - box.get_top()[1]) / image.height * height,
        box.width / image.width * width,
        box.height / image.height * height,
    ])


def test_xray_box_matches_nih_annotation_without_changing_downloaded_pixels():
    source_bytes = XRAY_IMAGE_PATH.read_bytes()
    manifest = json.loads(XRAY_IMAGE_PATH.with_name("manifest.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(source_bytes).hexdigest() == manifest["image"]["downloaded_source_sha256"]
    with Image.open(XRAY_IMAGE_PATH) as source:
        expected_pixels = np.array(source.convert("RGBA"))

    card = xray_card().scale(0.64).shift([2.1, -0.45, 0])
    image, box = card[1]
    np.testing.assert_array_equal(image.get_pixel_array(), expected_pixels)
    # The displayed annotation is rounded to four decimal places in source pixels.
    np.testing.assert_allclose(displayed_pixel_box(image, box), xray_reference_box(),
                               atol=5e-5, rtol=0)
    assert box.get_stroke_color().to_hex() == HIGHLIGHT_COLOR
    assert box.get_fill_opacity() == 0
    assert XRAY_IMAGE_PATH.read_bytes() == source_bytes


def test_xray_outline_rotates_with_image_while_frame_and_caption_stay_upright():
    source_bytes = XRAY_IMAGE_PATH.read_bytes()
    card = xray_card().scale(0.64).shift([2.1, -0.45, 0])
    frame, artwork, caption = card
    image, box = artwork
    pixels = image.get_pixel_array().copy()
    frame_points, caption_points = frame.get_all_points().copy(), caption.get_all_points().copy()
    image_points, box_points = image.points.copy(), box.points.copy()
    pivot = image.get_center().copy()
    animation = Rotate(artwork, angle=PI, rate_func=linear)
    animation.begin()
    animation.interpolate(0.25)

    angle = PI / 4
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    np.testing.assert_allclose(image.points, (image_points - pivot) @ rotation.T + pivot)
    np.testing.assert_allclose(box.points, (box_points - pivot) @ rotation.T + pivot)
    assert artwork.get_left()[0] >= frame.get_left()[0]
    assert artwork.get_right()[0] <= frame.get_right()[0]
    assert artwork.get_bottom()[1] >= frame.get_bottom()[1]
    assert artwork.get_top()[1] <= frame.get_top()[1]

    animation.interpolate(1)
    animation.finish()
    height, width = pixels.shape[:2]
    x, y, box_width, box_height = xray_reference_box()
    np.testing.assert_allclose(displayed_pixel_box(image, box),
                               [width - x - box_width, height - y - box_height,
                                box_width, box_height], atol=1e-4, rtol=0)
    np.testing.assert_array_equal(image.get_pixel_array(), pixels)
    np.testing.assert_array_equal(frame.get_all_points(), frame_points)
    np.testing.assert_array_equal(caption.get_all_points(), caption_points)
    assert XRAY_IMAGE_PATH.read_bytes() == source_bytes


@pytest.mark.parametrize("cached", [True, False])
def test_scene03_anchors_rotation_to_english_phrase_and_holds_to_video_end(cached):
    onsets = (5.4, 13.7, 17.9, 25.6, 31.2, 38.1)
    track = english_track(3, zip(("For example", "But not every transformation", "Rotating a cat image",
                                  "Traditional data augmentation", "It also typically", "So instead"), onsets),
                          cached=cached)
    scene = Scene03Augmentation.__new__(Scene03Augmentation)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.prepare_narration = Mock(return_value=track)
    bind_english_track(scene, track)
    scene._add_captions = Mock()
    for method in ("_add_chrome", "_introduce_augmentation", "_augment_cat",
                   "_compare_domains", "_rotate_examples", "_explain_expertise",
                   "_same_class", "_transition"):
        setattr(scene, method, Mock())

    scene.construct()

    scene.prepare_narration.assert_called_once_with(3)
    scene._add_captions.assert_called_once_with(track.cues)
    expected = (0, *onsets, 45)
    assert scene._actual_times == (expected if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(17) == (17.9 if cached else 17)
    assert scene.narration_time(45) == scene.video_duration


def test_scene03_rejects_missing_speech_boundaries_before_animating():
    scene = Scene03Augmentation.__new__(Scene03Augmentation)
    scene.prepare_narration = Mock(return_value=SceneVoiceover(
        Path("scene03.wav"), 50.208, [], [], [], 45,
    ))
    bind_english_track(scene, scene.prepare_narration.return_value)
    with pytest.raises(ValueError, match="English trigger.*not found"):
        scene.construct()
