"""Reusable Mixup image/label diagram and self-drawn data-type icons."""

import numpy as np
from manim import (
    Arrow, Circle, DOWN, Group, ImageMobject, LEFT, Line, Polygon, Rectangle,
    RESAMPLING_ALGORITHMS, RIGHT, RoundedRectangle, UpdateFromAlphaFunc, ValueTracker,
    VGroup, VMobject, there_and_back,
)

from mixup_visuals.augmentation_visuals import outcome_mark
from mixup_visuals.components import image_card
from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.theme import ACCENT, CAT, DOG, GRID_COLOR, MIXUP, MUTED, PANEL, label

MIXED = MIXUP
INTRO_LAYOUT = ((-4.25, 0.55, 0), (0, 0.55, 0), (4.25, 0.55, 0))
# Frame centers shared with the future Input Interpolation scene; Cat stays left.
INPUT_LAYOUT = ((-3.8, 1.05, 0), (0, -0.15, 0), (3.8, 1.05, 0))


def pulse_card(card, *, run_time=0.4):
    """Dim and restore the complete card without changing colors or geometry."""
    vectors = [
        (part, {name: getattr(part, name)[:, 3].copy() for name in
                ("fill_rgbas", "stroke_rgbas", "background_stroke_rgbas")})
        for part in card.get_family() if isinstance(part, VMobject)
    ]
    rasters = [(part, part.get_pixel_array()[:, :, 3].copy())
               for part in card.get_family() if isinstance(part, ImageMobject)]

    def update_opacity(_, alpha):
        factor = 1 - 0.65 * alpha
        # Touch alpha channels only: even fractional interpolation leaves RGB exact.
        for part, channels in vectors:
            for name, original in channels.items():
                getattr(part, name)[:, 3] = original * factor
        for part, original in rasters:
            part.get_pixel_array()[:, :, 3] = np.rint(original * factor).astype(
                part.pixel_array_dtype)

    return UpdateFromAlphaFunc(card, update_opacity, run_time=run_time,
                               rate_func=there_and_back)


def image_mix_arrows(cat_frame, mixed_frame, dog_frame):
    return VGroup(*[
        Arrow(start, end, buff=0.18, color=MUTED, stroke_width=2.5,
              max_tip_length_to_length_ratio=0.16)
        for start, end in (
            (cat_frame.get_right(), mixed_frame.get_left()),
            (dog_frame.get_left(), mixed_frame.get_right()),
        )
    ])


class MixupDiagram:
    """Immutable source cards and one tracker driving pixels and label widths.

    ``inputs`` and ``labels`` can appear separately. The raster updater changes
    RGB only, preserving the alpha channel used by Manim's fade animations.
    """

    def __init__(self, cat_weight=0.75, *, layout=INTRO_LAYOUT):
        cat_position, mixed_position, dog_position = map(np.asarray, layout)
        self.cat = image_card("cat").scale(1.8)
        self.dog = image_card("dog").scale(1.8)
        for card, position in ((self.cat, cat_position), (self.dog, dog_position)):
            card.shift(position - card[0].get_center())
        self.cat_pixels = self.cat[1].get_pixel_array()[:, :, :3].copy()
        self.dog_pixels = self.dog[1].get_pixel_array()[:, :, :3].copy()
        self.cat_pixels.setflags(write=False)
        self.dog_pixels.setflags(write=False)
        self.weight = ValueTracker(cat_weight)
        self.frame = self.cat[0].copy().set_stroke(MIXED).move_to(mixed_position)
        self.image = ImageMobject(mixup_pixels(self.cat_pixels, self.dog_pixels, cat_weight))
        self.image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.image.set_height(self.cat[1].height).move_to(self.frame)
        self.image.add_updater(self._update_image)
        self.result = Group(self.frame, self.image)
        self.input_arrows = image_mix_arrows(self.cat[0], self.frame, self.dog[0])
        self.inputs = Group(self.cat, self.result, self.dog, self.input_arrows)

        self.mix_caption = label("Mix", 28, MIXED)
        self.mix_caption.move_to([0, self.cat[2].get_y(), 0])
        self.bar_outline = Rectangle(width=self.frame.width, height=0.24,
                                     stroke_color=GRID_COLOR, stroke_width=1.2)
        self.bar_outline.move_to([0, -1.5, 0])
        self.cat_fill = Rectangle(width=1, height=0.24, stroke_width=0,
                                  fill_color=CAT, fill_opacity=1)
        self.dog_fill = Rectangle(width=1, height=0.24, stroke_width=0,
                                  fill_color=DOG, fill_opacity=1)
        self.bar = VGroup(self.cat_fill, self.dog_fill, self.bar_outline)
        self.bar.add_updater(self._update_bar)
        self._update_bar(self.bar)
        self.label_arrows = VGroup(*[
            Arrow(caption.get_bottom() + DOWN * 0.10, end, buff=0.10,
                  color=color, stroke_width=2, max_tip_length_to_length_ratio=0.12)
            for caption, end, color in (
                (self.cat[2], self.bar_outline.get_left() + LEFT * 0.10, CAT),
                (self.dog[2], self.bar_outline.get_right() + RIGHT * 0.10, DOG),
            )
        ])
        self.labels = VGroup(self.mix_caption, self.bar, self.label_arrows)
        self.group = Group(self.inputs, self.labels)

    def _update_image(self, image):
        image.pixel_array[:, :, :3] = mixup_pixels(
            self.cat_pixels, self.dog_pixels, self.weight.get_value(),
        )

    def _update_bar(self, bar):
        # Measure the outline after any layout transform, so scaling the whole
        # diagram preserves the same proportions and bar anchor points.
        cat_fill, dog_fill, outline = bar
        weight = self.weight.get_value()
        width, height = outline.width, outline.height
        left, right = outline.get_left(), outline.get_right()
        for segment, fraction, anchor, direction in (
            (cat_fill, weight, left, RIGHT),
            (dog_fill, 1 - weight, right, LEFT),
        ):
            segment.stretch_to_fit_width(max(width * fraction, 1e-6))
            segment.stretch_to_fit_height(height)
            segment.move_to(anchor + direction * width * fraction / 2)
            segment.set_opacity(float(fraction > 0))


def _image_icon():
    sun = Circle(radius=0.10, color=ACCENT, fill_opacity=1, stroke_width=0)
    sun.move_to([0.43, 0.22, 0])
    mountains = Polygon(
        [-0.66, -0.34, 0], [-0.24, 0.19, 0], [0.04, -0.10, 0],
        [0.26, 0.10, 0], [0.66, -0.34, 0],
        fill_color=MIXUP, fill_opacity=0.6, stroke_color=MIXUP, stroke_width=1.3,
    )
    return VGroup(sun, mountains)


def _audio_icon():
    x = np.linspace(-0.68, 0.68, 101)
    y = 0.32 * np.sin(23 * x) * np.exp(-3 * x**2)
    wave = VMobject(stroke_color=MIXED, stroke_width=2.2)
    wave.set_points_as_corners(np.column_stack((x, y, np.zeros_like(x))))
    return VGroup(Line([-0.68, 0, 0], [0.68, 0, 0], color=GRID_COLOR,
                       stroke_opacity=0.3, stroke_width=1), wave)


def _table_icon():
    return VGroup(
        Rectangle(width=1.30, height=0.19, stroke_width=0,
                  fill_color=MIXUP, fill_opacity=0.25).move_to([0, 0.29, 0]),
        *[Line([x, -0.38, 0], [x, 0.38, 0], color=GRID_COLOR, stroke_width=1.2)
          for x in (-0.65, -0.22, 0.22, 0.65)],
        *[Line([-0.65, y, 0], [0.65, y, 0], color=GRID_COLOR, stroke_width=1.2)
          for y in (-0.38, -0.13, 0.13, 0.38)],
    )


class DataModalities:
    """Three data-type symbols; checkmarks identify the shared mixing principle."""

    def __init__(self):
        self.keyword = label("One linear mixing principle", 29, MIXUP)
        self.keyword.move_to([0, -0.20, 0])
        self.icons, self.captions, self.checks, self.arrows = (VGroup() for _ in range(4))
        for x, name, artwork in zip(
            (-3.6, 0, 3.6), ("Images", "Audio", "Tabular"),
            (_image_icon(), _audio_icon(), _table_icon()),
        ):
            frame = RoundedRectangle(width=1.65, height=1.08, corner_radius=0.12,
                                     stroke_color=GRID_COLOR, stroke_width=1.3,
                                     fill_color=PANEL, fill_opacity=1)
            icon = VGroup(frame, artwork).move_to([x, -1.63, 0])
            self.icons.add(icon)
            self.captions.add(label(name, 22).move_to([x, -2.40, 0]))
            self.checks.add(outcome_mark(accepted=True).scale(0.7)
                            .move_to([x + 1.04, -1.30, 0]))
            self.arrows.add(Arrow([0, -0.53, 0], [x, -1.00, 0], buff=0.08,
                                  color=MUTED, stroke_width=1.6,
                                  max_tip_length_to_length_ratio=0.18))
        self.group = VGroup(self.keyword, self.icons, self.captions, self.checks, self.arrows)
