"""Toy prediction functions and graphics for the Mixup regularization scene.

These are analytic illustrations, not trained classifiers or measured results.
Lambda always weights class A / Cat; both observed endpoints fit every curve.
"""

import numpy as np
from manim import (
    Axes, Circle, DashedLine, Dot, Line, Rectangle, RoundedRectangle,
    Square, VGroup, VMobject,
)

from mixup_visuals.components import class_point
from mixup_visuals.theme import (
    CAT, DOG, ERM, ERROR_COLOR, FOREGROUND, GRID_COLOR, MIXUP, MUTED, PANEL, label,
)


S_CURVE = "#EF9B47"
OSCILLATING = "#9AF366"
TARGET_WEIGHTS = (0.25, 0.5, 0.75)
CURVE_COLORS = {"linear": MIXUP, "s_curve": S_CURVE, "oscillating": OSCILLATING}


def regularization_handoff():
    """The same two observed samples at the Scene 06 → 07 cut."""
    points = VGroup(
        class_point(0, [-2.4, 0.25, 0], size=0.11),
        class_point(1, [2.4, 0.25, 0], size=0.11),
    )
    names = VGroup(
        label("A · Cat", 22, CAT).move_to([-2.4, -0.35, 0]),
        label("B · Dog", 22, DOG).move_to([2.4, -0.35, 0]),
    )
    return points, names


def _probabilities(values, name):
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError(f"{name} must contain finite probabilities in [0, 1]")
    return values


def prediction(kind: str, weights):
    """Evaluate one endpoint-matching toy curve on the interpolation segment."""
    weights = _probabilities(weights, "Lambda")
    if kind == "linear":
        values = weights.copy()
    elif kind == "s_curve":
        values = 3 * weights ** 2 - 2 * weights ** 3
    elif kind == "oscillating":
        values = weights + 0.7 * weights * (1 - weights) * np.sin(3 * np.pi * weights)
    else:
        raise ValueError(f"Unknown illustrative prediction curve: {kind!r}")
    return float(values) if values.ndim == 0 else values


def soft_cross_entropy(target, predicted):
    """Binary soft CE, including exact endpoint limits and broadcast arrays.

    Matching a soft target minimizes cross-entropy but does not make it zero.
    Zero-weight terms contribute zero even when their logarithm is undefined;
    an impossible event with positive target weight has infinite loss.
    """
    target = _probabilities(target, "Target")
    predicted = _probabilities(predicted, "Prediction")
    target, predicted = np.broadcast_arrays(target, predicted)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = -(np.where(target == 0, 0, target * np.log(predicted))
                   + np.where(target == 1, 0, (1 - target) * np.log1p(-predicted)))
    return float(values) if values.ndim == 0 else values


def mean_target_loss(kind: str) -> float:
    """Average soft CE at the three displayed intermediate training targets."""
    weights = np.asarray(TARGET_WEIGHTS)
    return float(np.mean(soft_cross_entropy(weights, prediction(kind, weights))))


class RegularizationPlot:
    """Shared lambda/probability axes; graphics stay separate for choreography.

    The plot occupies x=-5.25..1.55 and y=-1.65..1.10. All data graphics use
    those same coordinates, leaving room on the right for loss comparisons.
    Construct this helper once and transform its groups together if needed.
    """

    def __init__(self):
        self.axes = Axes(
            x_range=(0, 1, 0.25), y_range=(0, 1, 0.25),
            x_length=6.8, y_length=2.75, tips=False,
            axis_config={"stroke_color": GRID_COLOR, "stroke_width": 1.3,
                         "include_ticks": True, "tick_size": 0.045},
        )
        self.axes.shift(np.array([-5.25, -1.65, 0]) - self.axes.c2p(0, 0))
        self.axes.set_z_index(2)
        self.frame = Rectangle(
            width=6.8, height=2.75, stroke_width=0,
            fill_color=PANEL, fill_opacity=0.6,
        ).move_to(self.axes.c2p(0.5, 0.5)).set_z_index(0)
        self.grid = VGroup(*[
            Line(self.axes.c2p(0, value), self.axes.c2p(1, value),
                 color=GRID_COLOR, stroke_width=0.7, stroke_opacity=0.7)
            for value in (0.25, 0.5, 0.75, 1)
        ]).set_z_index(1)
        self.tick_labels = VGroup(
            *[label(f"{value:g}", 15, MUTED)
              .move_to(self.axes.c2p(value, 0) + [0, -0.23, 0])
              for value in (0, 0.25, 0.5, 0.75, 1)],
            *[label(f"{value:g}", 15, MUTED)
              .move_to(self.axes.c2p(0, value) + [-0.29, 0, 0])
              for value in (0.25, 0.5, 0.75, 1)],
        ).set_z_index(3)
        self.axis_titles = VGroup(
            label("p(A | x(λ))", 18, FOREGROUND)
            .rotate(np.pi / 2).move_to([-6.1, -0.275, 0]),
            label("λ", 22, CAT).move_to([1.92, -1.65, 0]),
        ).set_z_index(3)
        self.illustration = label("Illustration", 14, MUTED)
        self.illustration.move_to([self.axes.c2p(0.5, 0)[0], -2.34, 0]).set_z_index(3)
        self.base = VGroup(self.frame, self.grid, self.axes, self.tick_labels,
                           self.axis_titles, self.illustration)
        self.endpoints = VGroup(
            class_point(1, self.axes.c2p(0, 0), size=0.12),
            class_point(0, self.axes.c2p(1, 1), size=0.10),
        ).set_stroke(FOREGROUND, width=1.1).set_z_index(7)
        self.curves = {kind: self._curve_for(kind) for kind in CURVE_COLORS}
        self.targets = VGroup(*[
            Square(side_length=0.12, color=FOREGROUND, stroke_width=1.1,
                   fill_color=MIXUP, fill_opacity=1)
            .rotate(np.pi / 4).move_to(self.axes.c2p(weight, weight))
            for weight in TARGET_WEIGHTS
        ]).set_z_index(8)
        self.guides = VGroup(*[
            DashedLine(self.axes.c2p(weight, 0), self.axes.c2p(weight, weight),
                       color=GRID_COLOR, stroke_width=1.1, dash_length=0.065,
                       stroke_opacity=1)
            for weight in TARGET_WEIGHTS
        ]).set_z_index(3)

    def _curve_for(self, kind):
        weights = np.linspace(0, 1, 401)
        points = [self.axes.c2p(weight, value)
                  for weight, value in zip(weights, prediction(kind, weights))]
        return (VMobject(stroke_color=CURVE_COLORS[kind], stroke_width=3.2)
                .set_points_as_corners(points).set_z_index(4))

    def residuals_for(self, kind: str) -> VGroup:
        """Vertical prediction-to-target distances; exact matches need no line."""
        values = prediction(kind, TARGET_WEIGHTS)
        return VGroup(*[
            Line(self.axes.c2p(weight, value), self.axes.c2p(weight, weight),
                 color=ERROR_COLOR, stroke_width=3.0)
            for weight, value in zip(TARGET_WEIGHTS, values)
            if not np.isclose(weight, value, atol=1e-12, rtol=0)
        ]).set_z_index(6)

    def predictions_for(self, kind: str) -> VGroup:
        """Hollow circles distinguish predictions from diamond soft targets."""
        return VGroup(*[
            Circle(radius=0.075, color=CURVE_COLORS[kind], stroke_width=2.0)
            .move_to(self.axes.c2p(weight, value))
            for weight, value in zip(TARGET_WEIGHTS, prediction(kind, TARGET_WEIGHTS))
        ]).set_z_index(9)


class InterpolationStrip:
    """B/Dog to A/Cat segment, aligned with the probability plot's lambda axis."""

    def __init__(self):
        self.line = Line([-5.25, 2.05, 0], [1.55, 2.05, 0],
                         color=GRID_COLOR, stroke_width=2.2).set_z_index(2)
        self.endpoints = VGroup(
            class_point(1, self.line.get_start(), size=0.14),
            class_point(0, self.line.get_end(), size=0.12),
        ).set_z_index(5)
        self.endpoint_labels = VGroup(
            label("B / Dog", 19, DOG).move_to([-5.25, 2.43, 0]),
            label("A / Cat", 19, CAT).move_to([1.55, 2.43, 0]),
        )
        self.formula = label("x(λ) = λ xᵢ + (1 − λ) xⱼ", 21, FOREGROUND,
                             t2c={"[2:3]": CAT, "λ xᵢ": CAT, "(1 − λ) xⱼ": DOG})
        self.formula.move_to([-1.85, 2.88, 0])
        self.base = VGroup(self.line, self.endpoints, self.endpoint_labels, self.formula)
        self.markers, self.cards, self.samples = (VGroup() for _ in range(3))
        for weight in TARGET_WEIGHTS:
            x = self.line.point_from_proportion(weight)[0]
            marker = Dot([x, 2.05, 0], radius=0.065, color=MIXUP).set_z_index(5)
            card = RoundedRectangle(
                width=1.52, height=0.49, corner_radius=0.06,
                stroke_color=MIXUP, stroke_width=0.9,
                fill_color=PANEL, fill_opacity=1,
            ).move_to([x, 1.58, 0])
            values = label(f"[{weight:g}, {1 - weight:g}]", 17, FOREGROUND)
            values.move_to(card)
            card_group = VGroup(card, values).set_z_index(5)
            self.markers.add(marker)
            self.cards.add(card_group)
            self.samples.add(VGroup(marker, card_group))
        self.label_key = label("[p_A, p_B] · soft target", 15, MUTED)
        self.label_key.move_to([3.76, 2.03, 0])
