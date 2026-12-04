"""Verify that pixel zooms identify the same real RGB samples as the full image."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import ImageMobject, tempconfig

from mixup_visuals.components import image_card
from mixup_visuals.input_interpolation import PixelInterpolation
from mixup_visuals.interpolation import mixup_pixels


@pytest.fixture(autouse=True)
def isolated_manim_cache(tmp_path):
    with tempconfig({"media_dir": str(tmp_path)}):
        yield


def test_pixel_zoom_reads_the_actual_pair_and_does_not_edit_inputs():
    cat = image_card("cat")[1].get_pixel_array()[:, :, :3].copy()
    dog = image_card("dog")[1].get_pixel_array()[:, :, :3].copy()
    original_cat, original_dog = cat.copy(), dog.copy()
    panel = PixelInterpolation(cat, dog)

    assert panel.cat_rgb == (17, 19, 14)
    assert panel.dog_rgb == (22, 22, 42)
    np.testing.assert_allclose(panel.exact_rgb, (18.5, 19.9, 22.4))
    assert panel.mixed_rgb == tuple(mixup_pixels(cat, dog, 0.7)[16, 16])
    assert panel.crop_bounds == (14, 19, 14, 19)
    np.testing.assert_array_equal(panel.zooms[0][0].get_pixel_array()[:, :, :3], cat[14:19, 14:19])
    np.testing.assert_array_equal(panel.zooms[1][0].get_pixel_array()[:, :, :3], dog[14:19, 14:19])
    assert not panel.cat_pixels.flags.writeable
    assert not panel.dog_pixels.flags.writeable
    np.testing.assert_array_equal(cat, original_cat)
    np.testing.assert_array_equal(dog, original_dog)


def test_marker_uses_top_down_image_rows_after_move_and_scale():
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    panel = PixelInterpolation(pixels, pixels, pixel=(0, 31))
    image = ImageMobject(pixels).set_height(3.2).move_to([2, 1, 0])
    marker = panel.pixel_marker(image)
    np.testing.assert_allclose(marker.get_center(), [3.55, 2.55, 0])
    assert marker.width == pytest.approx(0.1)
    assert marker.height == pytest.approx(0.1)
    assert panel.crop_bounds == (0, 5, 27, 32)
    assert panel.group.get_bottom()[1] > -2.6
    assert panel.group.get_top()[1] < 0.2


@pytest.mark.parametrize("pixel", [(-1, 2), (32, 1), (2, 32), (1.5, 3)])
def test_invalid_coordinates_are_rejected(pixel):
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="valid integer"):
        PixelInterpolation(pixels, pixels, pixel=pixel)
