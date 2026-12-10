"""A pixel-level view of the same RGB interpolation used by the scene images."""

import numpy as np
from manim import (
    Group, ImageMobject, Line, MathTex, Rectangle, RESAMPLING_ALGORITHMS, Text, VGroup,
)

from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.theme import ACCENT, CAT, DOG, FONT, FOREGROUND, GRID_COLOR, MUTED, label


class PixelInterpolation:
    """Show corresponding source pixels, their RGB arithmetic, and the result.

    The two ``zooms`` contain nearest-neighbor 5-by-5 crops. ``rows`` contains
    R, G, and B arithmetic in that order; ``result`` shows the rounded RGB used
    by Manim. ``group`` includes all three sections for an entrance or exit.
    Source arrays are copied and made read-only, so no animation edits them.
    """

    CHANNEL_COLORS = ("#FF6467", "#75D975", "#629BFF")
    CROP_SIZE = 5

    def __init__(self, cat_pixels, dog_pixels, cat_weight=0.7, pixel=(16, 16)):
        mixed = mixup_pixels(cat_pixels, dog_pixels, cat_weight)
        height, width = cat_pixels.shape[:2]
        if min(height, width) < self.CROP_SIZE:
            raise ValueError("Pixel zoom needs RGB images at least 5 by 5 pixels")
        if (len(pixel) != 2 or any(not isinstance(value, (int, np.integer)) for value in pixel)
                or not 0 <= pixel[0] < height or not 0 <= pixel[1] < width):
            raise ValueError("Selected pixel must be a valid integer (row, column)")

        self.cat_pixels = cat_pixels.copy()
        self.dog_pixels = dog_pixels.copy()
        self.cat_pixels.setflags(write=False)
        self.dog_pixels.setflags(write=False)
        self.pixel = tuple(pixel)
        self.cat_weight = cat_weight
        self.cat_rgb = tuple(int(value) for value in self.cat_pixels[self.pixel])
        self.dog_rgb = tuple(int(value) for value in self.dog_pixels[self.pixel])
        self.mixed_rgb = tuple(int(value) for value in mixed[self.pixel])
        self.exact_rgb = tuple(cat_weight * cat + (1 - cat_weight) * dog
                               for cat, dog in zip(self.cat_rgb, self.dog_rgb))
        row, column = self.pixel
        row_start = min(max(row - 2, 0), height - self.CROP_SIZE)
        column_start = min(max(column - 2, 0), width - self.CROP_SIZE)
        self.crop_bounds = (row_start, row_start + self.CROP_SIZE,
                            column_start, column_start + self.CROP_SIZE)

        self.zooms = Group(
            self._zoom(self.cat_pixels, "x_i", CAT, -4.8),
            self._zoom(self.dog_pixels, "x_j", DOG, 4.8),
        )
        self.rows = VGroup(*[
            self._channel_row(channel, index, color)
            for index, (channel, color) in enumerate(zip("RGB", self.CHANNEL_COLORS))
        ])
        swatch = Rectangle(width=0.33, height=0.33, stroke_color=FOREGROUND,
                           stroke_width=1.3, fill_opacity=1,
                           fill_color=self._rgb_hex(self.mixed_rgb))
        caption = label(f"Displayed RGB: {self.mixed_rgb}", 18, MUTED)
        caption.next_to(swatch, np.array([1, 0, 0]), buff=0.16)
        self.result = Group(swatch, caption).move_to([0, -2.25, 0])
        self.group = Group(self.zooms, self.rows, self.result)

    @staticmethod
    def _rgb_hex(values):
        return "#" + "".join(f"{value:02x}" for value in values)

    def _channel_row(self, channel, index, color):
        value = f"{self.exact_rgb[index]:.3f}".rstrip("0").rstrip(".")
        prefix = f"{channel}:  "
        cat_term = f"{self.cat_weight:g} × {self.cat_rgb[index]}"
        dog_term = f"{1 - self.cat_weight:.6g} × {self.dog_rgb[index]}"
        dog_start = len(prefix) + len(cat_term) + len(" + ")
        text = f"{prefix}{cat_term} + {dog_term} = {value}"
        # Index ranges keep source terms distinct even when their RGB values match.
        row = Text(text, font=FONT, font_size=22, color=FOREGROUND, t2c={
            "[0:1]": color,
            f"[{len(prefix)}:{len(prefix) + len(cat_term)}]": CAT,
            f"[{dog_start}:{dog_start + len(dog_term)}]": DOG,
        })
        if row.width > 6.3:
            row.scale_to_fit_width(6.3)
        return row.move_to([0, -0.5 - 0.55 * index, 0])

    def _zoom(self, pixels, name, color, x):
        row_start, row_end, column_start, column_end = self.crop_bounds
        patch = ImageMobject(pixels[row_start:row_end, column_start:column_end].copy())
        patch.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        patch.set_height(1.1).move_to([x, -0.85, 0])
        border = Rectangle(width=patch.width, height=patch.height,
                           stroke_color=color, stroke_width=1.5).move_to(patch)
        grid = VGroup(*[
            Line([x - 0.55 + offset * 0.22, -1.4, 0],
                 [x - 0.55 + offset * 0.22, -0.3, 0],
                 stroke_color=GRID_COLOR, stroke_width=0.5, stroke_opacity=0.7)
            for offset in range(1, self.CROP_SIZE)
        ], *[
            Line([x - 0.55, -1.4 + offset * 0.22, 0],
                 [x + 0.55, -1.4 + offset * 0.22, 0],
                 stroke_color=GRID_COLOR, stroke_width=0.5, stroke_opacity=0.7)
            for offset in range(1, self.CROP_SIZE)
        ])
        selected = Rectangle(width=0.22, height=0.22, stroke_color=ACCENT,
                             stroke_width=2.5).move_to([
            x - 0.55 + (self.pixel[1] - column_start + 0.5) * 0.22,
            -0.3 - (self.pixel[0] - row_start + 0.5) * 0.22, 0,
        ])
        title = MathTex(name, font_size=30, color=color).move_to([x, 0.025, 0])
        coordinate = label(f"(r, c) = {self.pixel}", 16, MUTED).move_to([x, -1.65, 0])
        rgb = label(str(tuple(int(value) for value in pixels[self.pixel])),
                    18, color).move_to([x, -2.0, 0])
        return Group(patch, border, grid, selected, title, coordinate, rgb)

    def pixel_marker(self, image, color=ACCENT):
        """Locate the selected pixel on a moved/scaled, axis-aligned source image."""
        height, width = self.cat_pixels.shape[:2]
        pixel_width, pixel_height = image.width / width, image.height / height
        row, column = self.pixel
        marker = Rectangle(width=pixel_width, height=pixel_height,
                           stroke_color=color, stroke_width=2.0)
        return marker.move_to([
            image.get_left()[0] + (column + 0.5) * pixel_width,
            image.get_top()[1] - (row + 0.5) * pixel_height,
            image.get_center()[2],
        ])
