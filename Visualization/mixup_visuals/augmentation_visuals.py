"""Reusable augmentation illustrations; scene timing lives in scene03_augmentation."""

from manim import (
    Arc, Arrow, Circle, DEGREES, DOWN, DoubleArrow, Group, Line, PI, Polygon,
    RIGHT, RoundedRectangle, UP, UpdateFromAlphaFunc, VGroup, VMobject,
)

from mixup_visuals.components import image_card
from mixup_visuals.theme import ACCENT, FOREGROUND, MUTED, PANEL, label

SUCCESS = "#83D4AA"
CAUTION = "#EF8D91"


def flip_image(image):
    """Animate a horizontal flip using reflected pixels, including with Cairo.

    Cairo does not account for reflection of an ImageMobject's corners. Narrow
    the displayed image, swap a copy of its pixels at the midpoint, then reopen
    it. Neither the source file nor the frame and Cat label is transformed.
    """
    pixels = image.get_pixel_array().copy()
    reflected = pixels[:, ::-1].copy()
    original_alpha = image.orig_alpha_pixel_array.copy()
    corners = image.points.copy()
    center_x = image.get_x()

    def update(mobject, alpha):
        mobject.points = corners.copy()
        mobject.points[:, 0] = center_x + (
            corners[:, 0] - center_x
        ) * max(0.02, abs(1 - 2 * alpha))
        mobject.pixel_array = (reflected if alpha >= 0.5 else pixels).copy()
        mobject.orig_alpha_pixel_array = (
            original_alpha[:, ::-1] if alpha >= 0.5 else original_alpha
        ).copy()

    return UpdateFromAlphaFunc(image, update)


class AugmentationRow:
    """One canonical Cat and three independent, consistently labelled copies."""

    def __init__(self, *, transformed=False):
        positions = (-4.7, -1.5, 1.45, 4.4)
        self.cards = Group(*[
            image_card("cat").scale(1.8).move_to([x, 0.25, 0])
            for x in positions
        ])
        self.original = self.cards[0]
        self.variants = Group(*self.cards[1:])
        self.operations = VGroup(*[
            label(text, 21, MUTED).move_to([x, -1.50, 0])
            for x, text in zip(positions, ("Original", "Horizontal flip", "Rotate 15°", "Scale 85%"))
        ])
        bus_y = 2.0
        self.links = VGroup(
            Line(self.original[0].get_top() + UP * 0.08, [positions[0], bus_y, 0],
                 color=MUTED, stroke_width=1.5),
            Line([positions[0], bus_y, 0], [positions[-1], bus_y, 0],
                 color=MUTED, stroke_width=1.5),
            *[Arrow([x, bus_y, 0], card[0].get_top() + UP * 0.08,
                    buff=0, color=MUTED, stroke_width=1.5, max_tip_length_to_length_ratio=0.18)
              for x, card in zip(positions[1:], self.variants)],
        )
        self.group = Group(self.cards, self.operations, self.links)
        if transformed:
            flipped = self.variants[0][1]
            flipped.pixel_array = flipped.get_pixel_array()[:, ::-1].copy()
            self.variants[1][1].rotate(15 * DEGREES)
            self.variants[2][1].scale(0.85)


def schematic_xray():
    """A self-drawn chest schematic with a visible orientation marker."""
    lungs = VGroup(*[
        RoundedRectangle(width=0.57, height=1.0, corner_radius=0.23,
                         stroke_color=MUTED, stroke_width=1.0,
                         fill_color=FOREGROUND, fill_opacity=0.07)
        .move_to([side * 0.34, 0.08, 0])
        for side in (-1, 1)
    ])
    spine = Line([0, 0.62, 0], [0, -0.62, 0], color=FOREGROUND, stroke_width=3)
    ribs = VGroup(*[
        VMobject(stroke_color=FOREGROUND, stroke_width=1.6, stroke_opacity=0.7)
        .set_points_smoothly([
            [side * 0.05, y + 0.10, 0], [side * 0.35, y, 0],
            [side * 0.62, y + 0.08, 0],
        ])
        for y in (0.42, 0.20, -0.02, -0.24, -0.46) for side in (-1, 1)
    ])
    marker = VGroup(
        Arrow([0.66, 0.46, 0], [0.66, 0.78, 0], buff=0,
              color=ACCENT, stroke_width=1.5, max_tip_length_to_length_ratio=0.25),
        label("UP", 10, ACCENT).move_to([0.66, 0.34, 0]),
    )
    return VGroup(lungs, spine, ribs, marker)


def xray_card():
    frame = RoundedRectangle(width=1.89, height=1.908, corner_radius=0.18,
                             stroke_color=MUTED, stroke_width=1.5,
                             fill_color=PANEL, fill_opacity=1)
    artwork = schematic_xray()
    caption = label("X-ray", 25, MUTED).next_to(frame, DOWN, buff=0.16)
    return VGroup(frame, artwork, caption)


def rotation_indicator(frame):
    center = frame.get_center() + RIGHT * 1.5
    arrow = Arc(radius=0.43, start_angle=PI / 2, angle=-PI,
                arc_center=center, color=ACCENT, stroke_width=2).add_tip(tip_length=0.12)
    return VGroup(arrow, label("180°", 19, ACCENT).move_to(center + DOWN * 0.78))


def outcome_mark(*, accepted):
    """Geometric marks avoid dependence on check/cross font glyphs."""
    if accepted:
        return VMobject(color=SUCCESS, stroke_width=4).set_points_as_corners([
            [-0.14, 0, 0], [-0.02, -0.12, 0], [0.23, 0.18, 0],
        ])
    return VGroup(
        Line([-0.14, -0.14, 0], [0.14, 0.14, 0], color=CAUTION, stroke_width=4),
        Line([-0.14, 0.14, 0], [0.14, -0.14, 0], color=CAUTION, stroke_width=4),
    )


def expert_icon():
    head = Circle(radius=0.23, color=MUTED, fill_color=PANEL, fill_opacity=1)
    head.move_to([0, 0.53, 0])
    coat = Polygon([-0.23, 0.20, 0], [-0.47, -0.05, 0], [-0.47, -0.63, 0],
                   [0.47, -0.63, 0], [0.47, -0.05, 0], [0.23, 0.20, 0],
                   stroke_color=MUTED, stroke_width=1.8,
                   fill_color=FOREGROUND, fill_opacity=0.08)
    lapels = VGroup(Line([-0.19, 0.17, 0], [0, -0.17, 0], color=MUTED),
                    Line([0.19, 0.17, 0], [0, -0.17, 0], color=MUTED))
    cross = VGroup(Line([0.17, -0.29, 0], [0.17, -0.49, 0], color=ACCENT),
                   Line([0.07, -0.39, 0], [0.27, -0.39, 0], color=ACCENT))
    return VGroup(head, coat, lapels, cross)


def transform_choices():
    """Compact operation tiles used beside the expert illustration."""
    tiles = VGroup()
    for index, name in enumerate(("Flip", "Rotate", "Scale")):
        frame = RoundedRectangle(width=0.88, height=0.88, corner_radius=0.12,
                                 stroke_color=MUTED, stroke_width=1.0,
                                 fill_color=PANEL, fill_opacity=1)
        if name == "Flip":
            symbol = DoubleArrow([-0.28, 0, 0], [0.28, 0, 0], buff=0,
                                 color=MUTED, stroke_width=1.5, tip_length=0.1)
        elif name == "Rotate":
            symbol = Arc(radius=0.23, start_angle=PI / 2, angle=-1.6 * PI,
                         color=MUTED, stroke_width=1.5).add_tip(tip_length=0.1)
        else:
            symbol = VGroup(*[
                RoundedRectangle(width=size, height=size, corner_radius=0.03,
                                 color=MUTED, stroke_width=1.0)
                for size in (0.25, 0.55)
            ])
        question = label("?", 17, ACCENT).move_to([0.27, 0.29, 0])
        caption = label(name, 16, MUTED).next_to(frame, DOWN, buff=0.14)
        tiles.add(VGroup(frame, symbol, question, caption).shift(RIGHT * index * 1.15))
    return tiles.center()


def mixup_handoff():
    """Canonical Cat + Dog = ? layout, reusable at the opening of Scene 04."""
    return Group(
        image_card("cat").scale(1.8).move_to([-3.8, 0.25, 0]),
        label("+", 46, MUTED).move_to([-1.8, 0.45, 0]),
        image_card("dog").scale(1.8).move_to([0.2, 0.25, 0]),
        label("=", 46, MUTED).move_to([2.2, 0.45, 0]),
        label("?", 64, ACCENT).move_to([4.25, 0.45, 0]),
    )
