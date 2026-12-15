"""CIFAR-10 targets and graphics sharing the input image's Cat weight."""

import numpy as np
from manim import DecimalNumber, Dot, Line, Rectangle, ValueTracker, VGroup

from mixup_visuals.theme import CAT, DOG, FOREGROUND, GRID_COLOR, MUTED, PANEL, label


CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse",
    "ship", "truck",
)
CAT_INDEX = CIFAR10_CLASSES.index("cat")
DOG_INDEX = CIFAR10_CLASSES.index("dog")
CAT_ONE_HOT = np.eye(len(CIFAR10_CLASSES))[CAT_INDEX]
DOG_ONE_HOT = np.eye(len(CIFAR10_CLASSES))[DOG_INDEX]
CAT_ONE_HOT.setflags(write=False)
DOG_ONE_HOT.setflags(write=False)

_SHORT_CLASSES = ("Air", "Auto", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck")


def interpolate_labels(cat_weight: float) -> np.ndarray:
    """Return the ten-class training target; lambda always weights Cat."""
    if not np.isscalar(cat_weight) or not np.isfinite(cat_weight) or not 0 <= cat_weight <= 1:
        raise ValueError("Cat weight must be finite and between 0 and 1")
    return cat_weight * CAT_ONE_HOT + (1 - cat_weight) * DOG_ONE_HOT


def _class_color(index):
    return CAT if index == CAT_INDEX else DOG if index == DOG_INDEX else MUTED


def _validated_vector(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (len(CIFAR10_CLASSES),) or not np.all(np.isfinite(values)):
        raise ValueError("A CIFAR-10 label needs ten finite values")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("Label values must be between 0 and 1")
    return values.copy()


class LabelVector(VGroup):
    """Ten equal cells, including every zero; weighted one-hots are allowed.

    ``data`` stores a copy of the numeric values. ``cells``, ``numbers`` and
    ``class_labels`` keep the same standard CIFAR-10 class order.
    """

    def __init__(self, values, *, width=5.4, font_size=20, show_classes=True):
        super().__init__()
        self.data = _validated_vector(values)
        self.font_size = font_size
        self.cells, self.numbers, self.class_labels = (VGroup() for _ in range(3))
        cell_width = width / len(CIFAR10_CLASSES)
        self._cell_height = 0.48
        for index, value in enumerate(self.data):
            x = (index - 4.5) * cell_width
            color = _class_color(index)
            self.cells.add(Rectangle(
                width=cell_width, height=self._cell_height,
                stroke_color=color if index in (CAT_INDEX, DOG_INDEX) else GRID_COLOR,
                stroke_width=1.2,
                fill_color=PANEL, fill_opacity=1,
            ).move_to([x, 0, 0]))
            self.numbers.add(label(f"{value:g}", font_size, color if value else MUTED)
                             .move_to([x, 0, 0]))
            if show_classes:
                self.class_labels.add(label(_SHORT_CLASSES[index], 11, color)
                                      .move_to([x, 0.42, 0]))
        self.add(self.cells, self.numbers, self.class_labels)
        self.move_to([0, 0, 0])

    def set_values(self, values):
        """Change values while retaining the current layout and scale."""
        self.data = _validated_vector(values)
        for index, (cell, number, value) in enumerate(zip(self.cells, self.numbers, self.data)):
            replacement = label(f"{value:g}", self.font_size,
                                _class_color(index) if value else MUTED)
            replacement.scale(cell.height / self._cell_height).move_to(cell)
            number.become(replacement)
        return self


class SoftLabelChart(VGroup):
    """Ten-class target chart with a fixed 0–1 scale, driven by one tracker.

    Width and height describe the plot, excluding labels. Updates measure the
    transformed axes, so moving or scaling the whole chart preserves its data.
    This chart displays a training target, never a model prediction.
    """

    def __init__(self, weight: ValueTracker, *, width=5.4, height=2.25):
        super().__init__()
        self.weight = weight
        self.baseline = Line([0, 0, 0], [width, 0, 0], color=GRID_COLOR, stroke_width=1.4)
        self.y_axis = Line([0, 0, 0], [0, height, 0], color=GRID_COLOR, stroke_width=1.4)
        ticks, tick_labels, grid = (VGroup() for _ in range(3))
        for value in (0, 0.5, 1):
            y = height * value
            ticks.add(Line([-0.06, y, 0], [0.02, y, 0], color=GRID_COLOR, stroke_width=1))
            tick_labels.add(label(f"{value:g}", 13, MUTED).move_to([-0.23, y, 0]))
            if value:
                grid.add(Line([0, y, 0], [width, y, 0], color=GRID_COLOR,
                              stroke_width=0.7, stroke_opacity=0.7))
        self.axes = VGroup(grid, self.baseline, self.y_axis, ticks, tick_labels)
        self.title = label("Soft label (target)", 24, FOREGROUND).move_to([width / 2, height + 0.57, 0])
        self.class_labels, self.bars, self.numbers = (VGroup() for _ in range(3))
        cell_width = width / len(CIFAR10_CLASSES)
        for index in range(len(CIFAR10_CLASSES)):
            x = (index + 0.5) * cell_width
            color = _class_color(index)
            self.class_labels.add(label(_SHORT_CLASSES[index], 13, color)
                                  .move_to([x, -0.25, 0]))
            self.bars.add(Rectangle(width=cell_width * 0.66, height=1,
                                    stroke_width=0, fill_color=color, fill_opacity=1))
            self.numbers.add(DecimalNumber(
                0, num_decimal_places=1, font_size=17, color=color,
            ))
        self.add(self.axes, self.title, self.class_labels, self.bars, self.numbers)
        self._update_values(self)
        self.move_to([0, 0, 0])
        self.add_updater(self._update_values)

    @property
    def plot_height(self):
        return self.y_axis.height

    def _update_values(self, _chart):
        values = interpolate_labels(self.weight.get_value())
        width = self.baseline.width
        height = self.plot_height
        origin = self.baseline.get_start()
        cell_width = width / len(CIFAR10_CLASSES)
        for index, (bar, number, value) in enumerate(zip(self.bars, self.numbers, values)):
            x = origin[0] + (index + 0.5) * cell_width
            bar.stretch_to_fit_width(cell_width * 0.66)
            bar.stretch_to_fit_height(max(height * value, 1e-6))
            bar.move_to([x, origin[1] + height * value / 2, 0])
            bar.set_fill(opacity=float(value > 0))
            number.set_value(value)
            number.move_to([x, origin[1] + height * value + height * 0.08, 0])


class LambdaSlider(VGroup):
    """A lambda control whose left endpoint is Dog and right endpoint is Cat."""

    def __init__(self, weight: ValueTracker, *, width=4.0):
        super().__init__()
        self.weight = weight
        self.track = Line([-width / 2, 0, 0], [width / 2, 0, 0], color=GRID_COLOR, stroke_width=3)
        self.knob = Dot(radius=0.095, color=CAT)
        self.value_label = DecimalNumber(0, num_decimal_places=2, font_size=25, color=CAT)
        self.value_label.move_to([0.32, 0.52, 0])
        self.value_prefix = label("λ =", 24, CAT).move_to([-0.42, 0.52, 0])
        endpoints = VGroup(
            label("0 · Dog", 16, DOG).move_to([-width / 2, -0.35, 0]),
            label("1 · Cat", 16, CAT).move_to([width / 2, -0.35, 0]),
        )
        self.add(self.track, self.knob, self.value_prefix, self.value_label, endpoints)
        self._update_value(self)
        self.move_to([0, 0, 0])
        self.add_updater(self._update_value)

    def _update_value(self, _slider):
        value = self.weight.get_value()
        # Validate before point_from_proportion, which would otherwise allow an
        # inconsistent control to wander beyond the probability interval.
        interpolate_labels(value)
        self.knob.move_to(self.track.point_from_proportion(value))
        self.value_label.set_value(value)
