"""Probability panels with a shared coordinate system and color scale."""

import numpy as np
from manim import (
    Axes, Circle, DashedVMobject, DecimalNumber, Group, ImageMobject,
    LEFT, Line, ManimColor, Rectangle, RESAMPLING_ALGORITHMS, RIGHT, Text, UP, VGroup,
    VMobject,
)

from mixup_visuals.components import class_point
from mixup_visuals.erm_models import (
    EMPTY_HALF_WIDTH, ProbabilityModel, TRAINING_CLASSES, TRAINING_POINTS,
    X_RANGE, Y_RANGE, probe_position,
)
from mixup_visuals.theme import ACCENT, CAT, DOG, ERM, FOREGROUND, GRID_COLOR, MUTED, PANEL, label


PLOT_WIDTH = 5.65
PLOT_HEIGHT = 3.50


def probability_rgb(probability):
    """Dog/lavender at 0, a dark neutral midpoint, Cat/mint at 1."""
    probability = np.asarray(probability)[..., None]
    # Keep the field darker than class markers so samples remain legible even
    # where the background and marker encode the same class.
    neutral = 255 * ManimColor(PANEL).to_rgb()
    cat = 0.5 * (neutral + 255 * ManimColor(CAT).to_rgb())
    dog = 0.5 * (neutral + 255 * ManimColor(DOG).to_rgb())
    weight = np.abs(2 * probability - 1)
    endpoint = np.where(probability >= 0.5, cat, dog)
    return np.round(neutral + weight * (endpoint - neutral)).astype(np.uint8)


def probability_legend(*, text_scale: float = 1.0):
    """One scale for both fields; raster pixels are computed from probabilities."""
    ramp = probability_rgb(np.linspace(0, 1, 256)[None, :])
    bar = ImageMobject(np.repeat(ramp, 12, axis=0)).stretch_to_fit_width(2.65)
    bar.stretch_to_fit_height(0.12).move_to([0, 2.34, 0])
    return Group(
        bar,
        label("0", 15 * text_scale, DOG).next_to(bar, LEFT, buff=0.12),
        label("1", 15 * text_scale, CAT).next_to(bar, RIGHT, buff=0.12),
        label("p(A | x)", 17 * text_scale, MUTED).next_to(bar, UP, buff=0.10),
    )


class DecisionPanel:
    """Keep plot geometry separate from scene choreography and speech timing."""

    def __init__(self, model: ProbabilityModel, center, title: str, *,
                 width: float = PLOT_WIDTH, height: float = PLOT_HEIGHT,
                 text_scale: float = 1.0):
        self.model = model
        self.text_scale = text_scale
        self.axes = Axes(
            x_range=(*X_RANGE, 1), y_range=(*Y_RANGE, 1),
            x_length=width, y_length=height, tips=False,
            axis_config={"include_ticks": False, "stroke_color": GRID_COLOR,
                         "stroke_width": 1, "stroke_opacity": 1},
        ).move_to(center).set_z_index(2)
        self.frame = Rectangle(
            width=width, height=height,
            stroke_color=GRID_COLOR, stroke_width=1, stroke_opacity=1,
            fill_color=PANEL, fill_opacity=1,
        ).move_to(center)
        self.axis_labels = VGroup(
            label("x1", 16 * text_scale, MUTED).move_to(self.axes.c2p(2.72, -1.78)),
            label("x2", 16 * text_scale, MUTED).move_to(self.axes.c2p(-2.72, 1.78)),
        ).set_z_index(3)
        self.base = VGroup(self.frame, self.axes, self.axis_labels)
        self.title = label(title, 26 * text_scale).move_to(
            [self.frame.get_x(), self.frame.get_top()[1] + 0.4, 0])
        self.points = VGroup(*[
            class_point(int(kind), self.axes.c2p(*point), size=0.075)
            .set_stroke(FOREGROUND, width=1.0).set_z_index(6)
            for point, kind in zip(TRAINING_POINTS, TRAINING_CLASSES)
        ])

    def probability_field(self):
        # Sample y from top to bottom, matching ImageMobject's row order.
        x, y = np.meshgrid(np.linspace(*X_RANGE, 480),
                           np.linspace(Y_RANGE[1], Y_RANGE[0], 300))
        image = ImageMobject(probability_rgb(self.model.probability(x, y)))
        image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
        return (image.stretch_to_fit_width(self.frame.width)
                .stretch_to_fit_height(self.frame.height)
                .move_to(self.frame).set_z_index(1))

    def decision_boundary(self):
        y = np.linspace(*Y_RANGE, 250)
        points = [self.axes.c2p(xi, yi) for xi, yi in zip(self.model.boundary_x(y), y)]
        return VMobject(stroke_color=ERM, stroke_width=2.2).set_points_as_corners(
            points,
        ).set_z_index(3)

    def sample_rings(self):
        return VGroup(*[
            Circle(radius=0.135, color=ACCENT, stroke_width=1.5)
            .move_to(point).set_z_index(7) for point in self.points
        ])

    def empty_region(self):
        left = self.axes.c2p(-EMPTY_HALF_WIDTH, 0)
        right = self.axes.c2p(EMPTY_HALF_WIDTH, 0)
        fill = Rectangle(width=right[0] - left[0], height=self.frame.height,
                         stroke_width=0, fill_color=ACCENT, fill_opacity=0.065)
        fill.move_to(self.frame).set_z_index(4)
        edges = VGroup(*[
            DashedVMobject(Line(self.axes.c2p(x, Y_RANGE[0]),
                               self.axes.c2p(x, Y_RANGE[1]),
                               color=ACCENT, stroke_width=1.2), num_dashes=24)
            for x in (-EMPTY_HALF_WIDTH, EMPTY_HALF_WIDTH)
        ]).set_z_index(4)
        return VGroup(fill, edges)

    def probe_path(self):
        return DashedVMobject(
            Line(self.axes.c2p(*probe_position(0)), self.axes.c2p(*probe_position(1)),
                 color=ACCENT, stroke_width=2), num_dashes=23,
        ).set_z_index(5)

    def probe(self, progress):
        marker = Circle(radius=0.115, stroke_color=FOREGROUND, stroke_width=2.5,
                        fill_opacity=1).set_z_index(9)

        def update_probe(mobject):
            x, y = probe_position(progress.get_value())
            p = float(self.model.probability(x, y))
            mobject.move_to(self.axes.c2p(x, y))
            mobject.set_fill(CAT if p >= 0.5 else DOG)

        marker.add_updater(update_probe)
        marker.update(0)
        return marker

    def probability_readout(self, progress):
        prefix = label("p(A | x) =", 22 * self.text_scale, MUTED)
        value = DecimalNumber(0, num_decimal_places=2, mob_class=Text,
                              font_size=23 * self.text_scale, color=FOREGROUND)
        readout = VGroup(prefix, value).arrange(RIGHT, buff=0.14)
        readout.move_to([self.frame.get_x(), self.frame.get_bottom()[1] - 0.65, 0])

        def update_value(mobject):
            x, y = probe_position(progress.get_value())
            mobject.set_value(float(self.model.probability(x, y)))

        value.add_updater(update_value)
        value.update(0)
        return readout
