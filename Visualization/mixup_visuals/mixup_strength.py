"""Symmetric Beta densities and shared axes for the Mixup strength scene.

Alpha selects a distribution; each lambda is an actual, reproducible draw from
that distribution. Lambda always remains the weight of the Cat image.
"""

from math import exp, lgamma, log, sqrt

import numpy as np
from manim import (
    Arrow, Axes, Dot, Group, ImageMobject, Line, ManimColor, RESAMPLING_ALGORITHMS,
    RoundedRectangle, VGroup, VMobject, interpolate_color,
)

from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.theme import CAT, DOG, FOREGROUND, MUTED, PANEL, label


BETA_ALPHAS = (0.2, 1.0, 8.0)
SAMPLE_SEED = 11
DENSITY_COLOR = "#B69CFF"
DENSITY_MAX = 4.0


def _positive_alpha(alpha: float) -> float:
    if not np.isscalar(alpha) or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Beta alpha must be finite and strictly positive")
    return float(alpha)


def beta_density(x, alpha: float):
    """Evaluate the true Beta(alpha, alpha) density, including its endpoints.

    For alpha below one the endpoint values are infinite, rather than arbitrary
    finite plotting values. The uniform alpha=1 case is defined separately to
    avoid multiplying zero by log(0).
    """
    alpha = _positive_alpha(alpha)
    values = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("Lambda values must be finite and between 0 and 1")
    if alpha == 1:
        density = np.ones_like(values)
    else:
        log_normalizer = lgamma(2 * alpha) - 2 * lgamma(alpha)
        with np.errstate(divide="ignore", over="ignore"):
            density = np.exp(log_normalizer + (alpha - 1) * (
                np.log(values) + np.log1p(-values)
            ))
    return float(density) if values.ndim == 0 else density


def sample_lambdas(alpha: float, count: int = 7, seed: int = SAMPLE_SEED) -> np.ndarray:
    """Return sorted true Beta draws from a local RNG, leaving global RNG alone."""
    alpha = _positive_alpha(alpha)
    if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 1:
        raise ValueError("The number of lambda samples must be a positive integer")
    return np.sort(np.random.default_rng(seed).beta(alpha, alpha, size=count))


def _sample_caption(weight: float) -> str:
    if 0 < weight < 0.01:
        return "λ < 0.01"
    if 0.99 < weight < 1:
        return "λ > 0.99"
    return f"λ = {weight:.2f}"


class MixedSampleStrip(Group):
    """A fixed row of real pixel mixtures, with immutable source RGB arrays.

    ``set_weights`` can run during an animation: it preserves card geometry and
    raster alpha channels. Only changed caption strings need new text glyphs.
    """

    def __init__(self, cat_pixels, dog_pixels, weights, *, width=8.8, card_size=0.88):
        super().__init__()
        values = self._validated_weights(weights)
        if not np.isfinite(width) or not np.isfinite(card_size) or width <= 0 or card_size <= 0:
            raise ValueError("Sample strip dimensions must be finite and positive")
        # Reuse the RGB validation and rounding contract from earlier scenes.
        mixup_pixels(cat_pixels, dog_pixels, float(values[0]))
        self.cat_pixels = cat_pixels.copy()
        self.dog_pixels = dog_pixels.copy()
        self.cat_pixels.setflags(write=False)
        self.dog_pixels.setflags(write=False)
        self.weights = values.copy()
        self._card_size = card_size
        self._caption_strings = []
        self.cards, self.images = Group(), Group()
        self.frames, self.captions = VGroup(), VGroup()
        positions = (np.linspace(-width / 2 + card_size / 2,
                                 width / 2 - card_size / 2, len(values))
                     if len(values) > 1 else [0.0])
        for x, weight in zip(positions, values):
            frame = RoundedRectangle(
                width=card_size, height=card_size, corner_radius=0.07,
                stroke_color=DENSITY_COLOR, stroke_width=1.3,
                fill_color=PANEL, fill_opacity=1,
            ).move_to([x, 0, 0])
            image = ImageMobject(mixup_pixels(self.cat_pixels, self.dog_pixels, weight))
            image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            image.height = card_size * 0.84
            image.move_to(frame)
            text = _sample_caption(float(weight))
            caption = label(text, 15, MUTED).move_to([x, -card_size / 2 - 0.22, 0])
            self._caption_strings.append(text)
            self.frames.add(frame)
            self.images.add(image)
            self.captions.add(caption)
            self.cards.add(Group(frame, image, caption))
        self.add(self.cards)
        # Indicating frames lifts them out of their card groups in Cairo.
        # Keep the raster above the opaque panel even after that reordering.
        self.images.set_z_index(1)
        self.captions.set_z_index(2)

    @staticmethod
    def _validated_weights(weights) -> np.ndarray:
        values = np.asarray(weights, dtype=float)
        if (values.ndim != 1 or len(values) < 1 or not np.all(np.isfinite(values))
                or np.any((values < 0) | (values > 1))):
            raise ValueError("A sample strip needs a nonempty vector of lambda values in [0, 1]")
        return values

    def set_weights(self, weights):
        values = self._validated_weights(weights)
        if len(values) != len(self.weights):
            raise ValueError("Changing lambda must retain the number of sample cards")
        self.weights = values.copy()
        for index, (frame, image, caption, weight) in enumerate(zip(
                self.frames, self.images, self.captions, values)):
            image.pixel_array[:, :, :3] = mixup_pixels(self.cat_pixels, self.dog_pixels, weight)
            text = _sample_caption(float(weight))
            if text != self._caption_strings[index]:
                replacement = label(text, 15, MUTED)
                replacement.scale(frame.width / self._card_size).move_to(caption)
                replacement.set_opacity(caption.get_fill_opacity())
                caption.become(replacement)
                self._caption_strings[index] = text
        return self


class BetaDensityPlot(VGroup):
    """Fixed 0–1 / 0–4 axes; create matching curves and sample markers on demand.

    Curves and warnings are separate objects so the scene can transform the
    density while retaining the axes. Generate them after moving the base plot.
    For alpha < 1 the curve stops at its intersections with the top of the
    viewport; it never pretends the density is finite at zero or one.
    """

    def __init__(self, *, width: float = 8.6, height: float = 1.8):
        super().__init__()
        self.axes = Axes(
            x_range=(0, 1, 0.5), y_range=(0, DENSITY_MAX, 1),
            x_length=width, y_length=height, tips=False,
            axis_config={"stroke_color": MUTED, "stroke_width": 1.4,
                         "include_ticks": True, "tick_size": 0.045},
        )
        self.grid = VGroup(*[
            Line(self.axes.c2p(0, y), self.axes.c2p(1, y),
                 stroke_color=MUTED, stroke_width=0.7, stroke_opacity=0.18)
            for y in (1, 2, 3, 4)
        ])
        self.tick_labels = VGroup(
            *[label(f"{x:g}", 16, MUTED).move_to(self.axes.c2p(x, 0) + [0, -0.17, 0])
              for x in (0, 0.5, 1)],
            *[label(f"{y:g}", 14, MUTED).move_to(self.axes.c2p(0, y) + [-0.24, 0, 0])
              for y in (1, 2, 3, 4)],
        )
        self.axis_titles = VGroup(
            label("Density", 17, MUTED).move_to(self.axes.c2p(0, 4) + [0.25, 0.32, 0]),
            label("λ", 23, DENSITY_COLOR).move_to(self.axes.c2p(1, 0) + [0.35, 0, 0]),
        )
        self.add(self.grid, self.axes, self.tick_labels, self.axis_titles)

    def curve_for(self, alpha: float) -> VMobject:
        """Return a polyline in the current coordinate system, clipped honestly."""
        alpha = _positive_alpha(alpha)
        left = 0.0
        if alpha < 1:
            # C * [x(1-x)]**(alpha-1) = DENSITY_MAX has an exact quadratic
            # solution. Its stable form retains tiny clipping intersections as
            # alpha approaches one, where fixed-iteration bisection loses them.
            log_normalizer = lgamma(2 * alpha) - 2 * lgamma(alpha)
            product = exp((log(DENSITY_MAX) - log_normalizer) / (alpha - 1))
            left = max(2 * product / (1 + sqrt(1 - 4 * product)),
                       np.nextafter(0.0, 1.0))
        half_x = np.linspace(left, 0.5, 301)
        half_y = np.minimum(beta_density(half_x, alpha), DENSITY_MAX)
        # Evaluate one half then reflect. Very small 1-x values otherwise lose
        # precision and make an exactly symmetric Beta curve look asymmetric.
        right_x = 1 - half_x[-2::-1]
        if alpha < 1:
            right_x = np.minimum(right_x, np.nextafter(1.0, 0.0))
        x = np.concatenate((half_x, right_x))
        y = np.concatenate((half_y, half_y[-2::-1]))
        points = [self.axes.c2p(x_value, y_value) for x_value, y_value in zip(x, y)]
        return VMobject(stroke_color=DENSITY_COLOR, stroke_width=3.2).set_points_as_corners(points)

    @property
    def endpoint_warnings(self) -> VGroup:
        """Explain clipping; constructed in the plot's current position."""
        arrows = VGroup(*[
            Arrow(self.axes.c2p(x, 3.0), self.axes.c2p(x, 4.04),
                  buff=0, color=DENSITY_COLOR, stroke_width=1.8,
                  max_tip_length_to_length_ratio=0.22)
            for x in (0.008, 0.992)
        ])
        note = label("density diverges near endpoints", 14, MUTED)
        note.move_to(self.axes.c2p(0.5, 3.65))
        return VGroup(arrows, note)

    def markers_for(self, weights) -> VGroup:
        """Place each sampled lambda on the shared horizontal axis."""
        values = np.asarray(weights, dtype=float)
        if values.ndim != 1 or not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
            raise ValueError("Sample markers need a vector of lambda values in [0, 1]")
        return VGroup(*[
            Dot(self.axes.c2p(float(value), 0), radius=0.055,
                color=interpolate_color(ManimColor(DOG), ManimColor(CAT), float(value)))
            .set_stroke(FOREGROUND, width=0.7).set_z_index(5)
            for value in values
        ])
