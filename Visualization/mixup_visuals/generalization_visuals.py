"""Plot geometry for the toy generalization example, separate from scene timing."""

import numpy as np
from manim import (
    Axes, Circle, Line, Rectangle, Triangle, VGroup, VMobject,
)

from mixup_visuals.components import class_point
from mixup_visuals.generalization_models import (
    TEST_CLASSES, TEST_POINTS, TRAINING_CLASSES, TRAINING_POINTS,
    boundary_x, error_mask, error_rate, generalization_gap,
)
from mixup_visuals.theme import (
    ACCENT, CAT, DOG, ERM, ERROR_COLOR, FOREGROUND, GRID_COLOR, MIXUP, MUTED, PANEL, label,
)


ERROR_OFFSET = np.array([0.14, -0.13, 0])
ERROR_OFFSET.setflags(write=False)
METHOD_COLORS = {"erm": ERM, "mixup": MIXUP, "underfit": ACCENT}


def _hollow_point(kind: int, position):
    if kind == 0:
        marker = Circle(radius=0.105, stroke_color=CAT, stroke_width=1.9, fill_opacity=0)
    else:
        marker = Triangle(stroke_color=DOG, stroke_width=1.9, fill_opacity=0).scale(0.13)
    return marker.move_to(position)


def _error_cross(position):
    center = np.asarray(position) + ERROR_OFFSET
    return VGroup(*[
        Line(center + [-0.045, direction * 0.045, 0],
             center + [0.045, -direction * 0.045, 0],
             color=ERROR_COLOR, stroke_width=2.1)
        for direction in (-1, 1)
    ]).set_z_index(8)


def observation_legend():
    """Explain observation fill and class shapes; method colors stay separate."""
    return VGroup(
        class_point(0, [-5.65, 2.6, 0], size=0.075),
        label("Train (filled)", 17, MUTED).move_to([-4.55, 2.6, 0]),
        _hollow_point(0, [-1.8, 2.6, 0]),
        label("Test (hollow)", 17, MUTED).move_to([-0.65, 2.6, 0]),
        class_point(0, [2.05, 2.6, 0], size=0.075),
        label("A / Cat", 17, CAT).move_to([2.85, 2.6, 0]),
        class_point(1, [4.45, 2.6, 0], size=0.085),
        label("B / Dog", 17, DOG).move_to([5.25, 2.6, 0]),
    )


class ToyDecisionPanel:
    """The same training/test truth plotted against one analytic boundary.

    Groups are exposed separately for narration-driven entrances. ``all`` owns
    each object once; ``training_group``/``test_group`` are convenient aliases.
    """

    def __init__(self, kind: str, center_x: float = 0, width: float = 5.65,
                 height: float = 3.25):
        # Validate the method before creating any graphics or text caches.
        boundary_x(kind, 0)
        self.kind = kind
        self.axes = Axes(
            x_range=(-3, 3, 1), y_range=(-2, 2, 1),
            x_length=width, y_length=height, tips=False,
            axis_config={"include_ticks": False, "stroke_color": GRID_COLOR,
                         "stroke_width": 1, "stroke_opacity": 1},
        ).move_to([center_x, 0, 0]).set_z_index(1)
        frame = Rectangle(width=width, height=height, stroke_color=GRID_COLOR,
                          stroke_opacity=1, stroke_width=1,
                          fill_color=PANEL, fill_opacity=0.65)
        frame.move_to([center_x, 0, 0]).set_z_index(0)
        axis_labels = VGroup(
            label("x1", 13, MUTED).move_to(self.axes.c2p(2.72, -1.78)),
            label("x2", 13, MUTED).move_to(self.axes.c2p(-2.72, 1.78)),
        ).set_z_index(2)
        self.illustration = label("Toy example", 13, MUTED)
        self.illustration.move_to(self.axes.c2p(-1.8, 1.82)).set_z_index(2)
        self.base = VGroup(frame, self.axes, axis_labels, self.illustration)
        y_values = np.linspace(-2, 2, 401)
        self.boundary = VMobject(stroke_color=METHOD_COLORS[kind], stroke_width=2.5,
                                 fill_opacity=0).set_points_as_corners([
            self.axes.c2p(x, y) for x, y in zip(boundary_x(kind, y_values), y_values)
        ]).set_z_index(3)
        self.training_points = VGroup(*[
            class_point(int(class_id), self.axes.c2p(*position), size=0.075)
            .set_stroke(FOREGROUND, width=0.8)
            for position, class_id in zip(TRAINING_POINTS, TRAINING_CLASSES)
        ]).set_z_index(5)
        self.test_points = VGroup(*[
            _hollow_point(int(class_id), self.axes.c2p(*position))
            for position, class_id in zip(TEST_POINTS, TEST_CLASSES)
        ]).set_z_index(6)
        self.training_errors = VGroup(*[
            _error_cross(marker.get_center())
            for marker, wrong in zip(self.training_points, error_mask(kind, "train")) if wrong
        ])
        self.test_errors = VGroup(*[
            _error_cross(marker.get_center())
            for marker, wrong in zip(self.test_points, error_mask(kind, "test")) if wrong
        ])
        self.train_count = label(
            f"Train: {np.count_nonzero(error_mask(kind, 'train'))}/{len(TRAINING_POINTS)} errors",
            20, MUTED,
        ).move_to([center_x, -2.05, 0])
        self.test_count = label(
            f"Test: {np.count_nonzero(error_mask(kind, 'test'))}/{len(TEST_POINTS)} errors",
            20, METHOD_COLORS[kind],
        ).move_to([center_x, -2.43, 0])
        self.training_group = VGroup(self.training_points, self.training_errors, self.train_count)
        self.test_group = VGroup(self.test_points, self.test_errors, self.test_count)
        self.all = VGroup(self.base, self.boundary, self.training_group, self.test_group)


class GeneralizationErrorChart:
    """Four error bars on one percentage scale, derived from displayed points.

    Zero training errors use exactly flat outlined bars. Every value, count and
    gap is calculated from ``generalization_models`` instead of a second table.
    """

    def __init__(self, *, height: float = 2.75):
        self.axes = Axes(
            x_range=(0, 12, 1), y_range=(0, 30, 10),
            x_length=12, y_length=height, tips=False,
            axis_config={"include_ticks": False, "stroke_color": GRID_COLOR, "stroke_width": 1.2},
        )
        self.axes.shift(np.array([-6, -1.35, 0]) - self.axes.c2p(0, 0))
        self.axes.set_z_index(1)
        grid = VGroup(*[
            Line(self.axes.c2p(0, value), self.axes.c2p(12, value), color=GRID_COLOR,
                 stroke_width=0.7, stroke_opacity=0.7)
            for value in (10, 20, 30)
        ])
        ticks = VGroup(*[
            label(f"{value}%", 15, MUTED).move_to(self.axes.c2p(0, value) + [-0.32, 0, 0])
            for value in (0, 10, 20, 30)
        ])
        self.illustration = label("Toy example / Minh họa", 15, MUTED).move_to([0, 1.77, 0])
        self.split_labels = VGroup()
        self.bars = {kind: {} for kind in ("erm", "mixup")}
        self.bar_positions = {"erm": {"train": 1.85, "test": 3.25},
                              "mixup": {"train": 8.75, "test": 10.15}}
        self.bar_width = 0.7
        self.values, self.counts, self.gaps = (VGroup() for _ in range(3))
        bar_group = VGroup()
        for kind, positions in self.bar_positions.items():
            for split, x in positions.items():
                probability = error_rate(kind, split)
                percentage = 100 * probability
                bar = VMobject(
                    stroke_color=METHOD_COLORS[kind],
                    stroke_width=2 if split == "train" else 0,
                    fill_color=METHOD_COLORS[kind],
                    fill_opacity=0.12 if split == "train" else 0.92,
                ).set_points_as_corners([
                    self.axes.c2p(x - 0.35, 0), self.axes.c2p(x + 0.35, 0),
                    self.axes.c2p(x + 0.35, percentage),
                    self.axes.c2p(x - 0.35, percentage), self.axes.c2p(x - 0.35, 0),
                ]).set_z_index(3)
                self.bars[kind][split] = bar
                bar_group.add(bar)
                value = label(f"{percentage:.1f}%", 22, METHOD_COLORS[kind])
                value.move_to(self.axes.c2p(x, percentage) + [0, 0.22, 0])
                self.values.add(value)
                self.split_labels.add(label(split.title(), 19, MUTED)
                                      .move_to([x - 6, -1.64, 0]))
                total = len(TRAINING_POINTS) if split == "train" else len(TEST_POINTS)
                count = np.count_nonzero(error_mask(kind, split))
                self.counts.add(label(f"{count}/{total} errors", 16, MUTED)
                                .move_to([x - 6, -1.98, 0]))
            bracket_x = positions["test"] + 0.8
            train_y = 100 * error_rate(kind, "train")
            test_y = 100 * error_rate(kind, "test")
            bracket = VGroup(
                Line(self.axes.c2p(bracket_x, train_y), self.axes.c2p(bracket_x, test_y),
                     color=ACCENT, stroke_width=1.5),
                *[Line(self.axes.c2p(bracket_x - 0.13, value),
                       self.axes.c2p(bracket_x + 0.13, value), color=ACCENT, stroke_width=1.5)
                  for value in (train_y, test_y)],
            )
            center_x = -3.45 if kind == "erm" else 3.45
            gap_text = label(f"Generalization gap: {100 * generalization_gap(kind):.1f} pp",
                             18, ACCENT).move_to([center_x, -2.43, 0])
            self.gaps.add(VGroup(bracket, gap_text))
        self.base = VGroup(grid, self.axes, ticks, self.split_labels, self.illustration)
        self.all = VGroup(self.base, bar_group, self.values, self.counts, self.gaps)
