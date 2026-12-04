"""Shared inputs and illustrative probability sequences for Scene 09.

The sequences are specified examples, not outputs of trained models. Both
panels always display the same pixel interpolation, driven by one Cat weight.
"""

from types import MappingProxyType

import numpy as np
from manim import (
    Axes, Circle, DecimalNumber, Dot, Group, ImageMobject, Line, Rectangle,
    RESAMPLING_ALGORITHMS, RIGHT, RoundedRectangle, Text, VGroup,
)

from mixup_visuals.components import image_card
from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.label_interpolation import CIFAR10_CLASSES
from mixup_visuals.theme import ACCENT, CAT, DOG, FOREGROUND, MUTED, PANEL, label


METHODS = ("erm", "mixup")
KEY_WEIGHTS = np.array([0, 0.25, 0.5, 0.75, 1], dtype=float)
KEY_WEIGHTS.setflags(write=False)
CLASS_NAMES = CIFAR10_CLASSES
CLASS_SHORT_NAMES = ("Air", "Auto", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck")
FROG_INDEX = CLASS_NAMES.index("frog")
FROG_COLOR = "#B8A2EE"
CLASS_COLORS = tuple(CAT if i == 3 else DOG if i == 5 else FROG_COLOR if i == FROG_INDEX else MUTED
                     for i in range(10))


def _keyframes(cat_dog_frog):
    values = np.zeros((len(KEY_WEIGHTS), len(CLASS_NAMES)))
    values[:, [3, 5, 6]] = cat_dog_frog
    values.setflags(write=False)
    return values


# Rows ascend in lambda; columns keep the canonical CIFAR-10 class order.
PROBABILITY_KEYFRAMES = MappingProxyType({
    "erm": _keyframes([
        [0.02, 0.97, 0.01], [0.05, 0.93, 0.02], [0.15, 0.20, 0.65],
        [0.85, 0.10, 0.05], [0.95, 0.04, 0.01],
    ]),
    "mixup": _keyframes([
        [0.02, 0.97, 0.01], [0.24, 0.74, 0.02], [0.48, 0.50, 0.02],
        [0.73, 0.25, 0.02], [0.95, 0.04, 0.01],
    ]),
})


def illustrative_probabilities(method: str, weight):
    """Continuously interpolate the specified predictions, never soft targets.

    A scalar Cat weight gives ten probabilities; an array gives an additional
    final class dimension. Linear interpolation preserves every keyframe and
    the probability simplex. ERM's steeper middle intervals already illustrate
    larger output changes for the same small input change.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown illustrative method: {method!r}")
    weight = np.asarray(weight, dtype=float)
    if not np.all(np.isfinite(weight)) or np.any((weight < 0) | (weight > 1)):
        raise ValueError("Cat weight must be finite and between 0 and 1")
    interval = np.clip(np.searchsorted(KEY_WEIGHTS, weight, side="right") - 1, 0, 3)
    progress = ((weight - KEY_WEIGHTS[interval]) / 0.25)[..., None]
    values = PROBABILITY_KEYFRAMES[method]
    return (1 - progress) * values[interval] + progress * values[interval + 1]


class PredictionChart(VGroup):
    """Ten fixed class positions with a common 0–1 probability axis.

    Bar centers use class index + 0.5. Geometry is recomputed through the current
    axes, so changing probabilities also works after scaling or moving a chart.
    """

    def __init__(self, center_x: float = 0):
        super().__init__()
        self.axes = Axes(
            x_range=(0, 10, 1), y_range=(0, 1, 0.5),
            x_length=5.65, y_length=2.1, tips=False,
            axis_config={"include_ticks": False, "stroke_color": MUTED,
                         "stroke_width": 1.2},
        )
        self.axes.shift(np.array([center_x - 2.825, -1.85, 0]) - self.axes.c2p(0, 0))
        self.axes.set_z_index(2)
        grid = VGroup(*[
            Line(self.axes.c2p(0, p), self.axes.c2p(10, p), color=MUTED,
                 stroke_width=0.7, stroke_opacity=0.22)
            for p in (0.5, 1)
        ]).set_z_index(0)
        ticks = VGroup(*[
            label(f"{p:g}", 14, MUTED).move_to(self.axes.c2p(0, p) + [-0.18, 0, 0])
            for p in (0, 0.5, 1)
        ])
        self.class_labels = VGroup(*[
            label(name, 13, CLASS_COLORS[index])
            .move_to(self.axes.c2p(index + 0.5, 0) + [0, -0.24, 0])
            for index, name in enumerate(CLASS_SHORT_NAMES)
        ])
        self.prediction_label = label("Model prediction (illustrative)", 17, MUTED)
        self.prediction_label.move_to([center_x, -2.65, 0])
        self.base = VGroup(grid, self.axes, ticks, self.class_labels, self.prediction_label)
        self.bars = VGroup(*[
            Rectangle(width=0.38, height=1, stroke_width=0,
                      fill_color=color, fill_opacity=0.95).set_z_index(3)
            for color in CLASS_COLORS
        ])
        # Cairo snapshots glyph families at a play's start. Keep every possible
        # label in that family, switching visibility instead of replacing Text.
        self.argmax_labels = {
            index: label(f"argmax: {name.title()}", 18, CLASS_COLORS[index])
            .move_to([center_x, 0.53, 0]).set_opacity(0)
            for index, name in enumerate(CLASS_NAMES)
        }
        self.argmax_label = VGroup(*self.argmax_labels.values())
        self.argmax_marker = Circle(radius=0.075, color=FOREGROUND, stroke_width=1.6)
        self.argmax_marker.set_z_index(5)
        self._argmax = None
        self.add(self.base, self.bars, self.argmax_label, self.argmax_marker)
        self.set_probabilities(illustrative_probabilities("erm", 1))

    def set_probabilities(self, values):
        values = np.asarray(values, dtype=float)
        if (values.shape != (10,) or not np.all(np.isfinite(values))
                or np.any((values < 0) | (values > 1))
                or not np.isclose(values.sum(), 1, atol=1e-10, rtol=0)):
            raise ValueError("A prediction chart needs ten probabilities summing to one")
        self.probabilities = values.copy()
        self.probabilities.setflags(write=False)
        for index, (bar, probability) in enumerate(zip(self.bars, values)):
            # Rebuild corners, including exactly flat zero-height bars, without
            # changing fill alpha controlled by entrance/exit animations.
            bar.set_points_as_corners([
                self.axes.c2p(index + 0.16, 0), self.axes.c2p(index + 0.84, 0),
                self.axes.c2p(index + 0.84, probability),
                self.axes.c2p(index + 0.16, probability), self.axes.c2p(index + 0.16, 0),
            ])
        winner = int(np.argmax(values))
        if winner != self._argmax:
            if self._argmax is not None:
                self.argmax_labels[self._argmax].set_opacity(0)
            self.argmax_labels[winner].set_opacity(1)
            self._argmax = winner
        self.argmax_marker.move_to(self.axes.c2p(winner + 0.5, values[winner]))
        return self


class PairedPredictionInputs(Group):
    """One immutable Cat/Dog pair and one tracker supply both model inputs.

    Per-image updaters share cached RGB interpolation, so displaying either
    ``outputs`` or the full view keeps the two panels synchronized. Updating
    pixels preserves their alpha and transformed geometry during Manim fades.
    """

    def __init__(self, weight, cat_pixels=None, dog_pixels=None):
        super().__init__()
        self.weight = weight
        if (cat_pixels is None) != (dog_pixels is None):
            raise ValueError("Supply both Cat and Dog arrays, or neither")
        if cat_pixels is None:
            self.source_cat = image_card("cat")
            self.source_dog = image_card("dog")
            cat_pixels = self.source_cat[1].get_pixel_array()[:, :, :3]
            dog_pixels = self.source_dog[1].get_pixel_array()[:, :, :3]
        else:
            mixup_pixels(cat_pixels, dog_pixels, weight.get_value())
            self.source_cat = self._source_card(cat_pixels, "Cat", CAT)
            self.source_dog = self._source_card(dog_pixels, "Dog", DOG)
        self.cat_pixels, self.dog_pixels = cat_pixels.copy(), dog_pixels.copy()
        self.cat_pixels.setflags(write=False)
        self.dog_pixels.setflags(write=False)
        for card, x in ((self.source_cat, -2.8), (self.source_dog, 2.8)):
            card.scale(0.55)
            card.shift(np.array([x, 2.72, 0]) - card[0].get_center())
            card[0].set_z_index(1)
            card[1].set_z_index(2)
            card[2].set_z_index(3)
        self.sources = Group(self.source_cat, self.source_dog)
        self.track = Line([-2.1, 2.65, 0], [2.1, 2.65, 0], color=MUTED, stroke_width=2)
        self.knob = Dot(radius=0.075, color=ACCENT).set_z_index(5)
        self.knob.add_updater(lambda marker: marker.move_to(
            self.track.point_from_proportion(1 - self.weight.get_value())))
        self.knob.update(0)
        self.value = DecimalNumber(weight.get_value(), num_decimal_places=2,
                                   mob_class=Text, font_size=23, color=ACCENT)
        prefix = label("λ =", 22, ACCENT)
        self.value_readout = VGroup(prefix, self.value).arrange(RIGHT, buff=0.12)
        self.value_readout.move_to([0, 3.04, 0])
        self.value.add_updater(lambda number: number.set_value(self.weight.get_value()))
        self.control = VGroup(self.track, self.knob, self.value_readout)
        self.input_note = label("Same input x(λ)", 18, MUTED).move_to([0, 2.1, 0])
        self._cached_weight = None
        self._cached_pixels = None
        self.frames = VGroup()
        self.images = Group()
        self.outputs = Group()
        pixels = self._current_pixels()
        for x in (-4.25, 2.65):
            frame = RoundedRectangle(width=1.02, height=1.02, corner_radius=0.08,
                                     stroke_color=MUTED, stroke_width=1.2,
                                     fill_color=PANEL, fill_opacity=1)
            frame.move_to([x, 1.25, 0]).set_z_index(1)
            image = ImageMobject(pixels.copy())
            image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            image.height = 0.9
            image.move_to(frame).set_z_index(2)
            image.add_updater(self._update_image)
            self.frames.add(frame)
            self.images.add(image)
            self.outputs.add(Group(frame, image))
        self.add(self.sources, self.control, self.input_note, self.outputs)

    @staticmethod
    def _source_card(pixels, name, color):
        frame = RoundedRectangle(width=1.05, height=1.06, corner_radius=0.1,
                                 stroke_color=color, stroke_width=1.5,
                                 fill_color=PANEL, fill_opacity=1)
        image = ImageMobject(pixels.copy())
        image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        image.height = 0.86
        caption = label(name, 17, color).move_to([0, -0.74, 0])
        return Group(frame, image, caption)

    def _current_pixels(self):
        value = self.weight.get_value()
        if self._cached_weight != value:
            self._cached_pixels = mixup_pixels(self.cat_pixels, self.dog_pixels, value)
            self._cached_weight = value
        return self._cached_pixels

    def _update_image(self, image):
        image.pixel_array[:, :, :3] = self._current_pixels()
