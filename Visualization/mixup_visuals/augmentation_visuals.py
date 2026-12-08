"""Reusable augmentation illustrations; scene timing lives in scene03_augmentation."""

from math import hypot
from pathlib import Path

from manim import (
    Arc, Arrow, Circle, DEGREES, DOWN, DoubleArrow, Group, LEFT, Line, PI, Polygon,
    ImageMobject, Rectangle, RESAMPLING_ALGORITHMS, RIGHT, RoundedRectangle, UP,
    UpdateFromAlphaFunc, VGroup, VMobject,
)

from mixup_visuals.components import image_card
from mixup_visuals.theme import ACCENT, ERROR_COLOR, FOREGROUND, HIGHLIGHT_COLOR, MUTED, PANEL, label

SUCCESS = FOREGROUND
CAUTION = ERROR_COLOR
XRAY_COLOR = "#C4A1F2"
XRAY_IMAGE_PATH = Path(__file__).resolve().parents[1] / "assets/xray/00022899_000.png"
# NIH's Effusion annotation for this exact image, in top-left (x, y, w, h) pixels.
XRAY_BOUNDING_BOX = (716.2582, 481.1175, 222.1376, 316.4106)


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

    def __init__(self, *, transformed=False, card_scale=1.55, text_scale=0.9):
        positions = (-4.5, -1.5, 1.5, 4.5)
        self.cards = Group(*[
            image_card("cat").scale(card_scale) for _ in positions
        ])
        for card, x in zip(self.cards, positions):
            # Leave room inside the fixed frame throughout the 15-degree turn.
            card[1].scale(0.90)
            card[2].scale(text_scale).next_to(card[0], DOWN, buff=0.14)
            card.shift([x - card[0].get_x(), 0.15 - card[0].get_y(), 0])
        self.original = self.cards[0]
        self.variants = Group(*self.cards[1:])
        self.operations = VGroup(*[
            label(text, 21 * text_scale, MUTED).next_to(card[2], DOWN, buff=0.24)
            for card, text in zip(self.cards, ("Original", "Horizontal flip", "Rotate 15°", "Scale 85%"))
        ])
        bus_y = 1.8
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


def xray_card(image_path=None, *, text_scale=1.0):
    """The requested NIH radiograph and its annotation share every transform."""
    frame = RoundedRectangle(width=1.89, height=1.89, corner_radius=0.18,
                             stroke_color=XRAY_COLOR, stroke_width=1.5,
                             fill_color=PANEL, fill_opacity=1)
    artwork = ImageMobject(str(image_path or XRAY_IMAGE_PATH))
    artwork.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
    artwork.scale((frame.width - 0.24) / hypot(artwork.width, artwork.height))
    artwork.move_to(frame)
    pixel_height, pixel_width = artwork.get_pixel_array().shape[:2]
    x, y, width, height = XRAY_BOUNDING_BOX
    highlight = Rectangle(
        width=width / pixel_width * artwork.width,
        height=height / pixel_height * artwork.height,
        stroke_color=HIGHLIGHT_COLOR, stroke_width=2, fill_opacity=0,
    ).set_z_index(1)
    highlight.move_to(
        artwork.get_corner(UP + LEFT)
        + RIGHT * ((x + width / 2) / pixel_width * artwork.width)
        + DOWN * ((y + height / 2) / pixel_height * artwork.height)
    )
    # Index 1 remains the rotating artwork: the raster and outline move together.
    annotated_artwork = Group(artwork, highlight)
    caption = label("X-ray", 25 * text_scale, XRAY_COLOR).next_to(frame, DOWN, buff=0.16)
    return Group(frame, annotated_artwork, caption)


def rotation_indicator(frame, *, side=RIGHT, buff=0.12, text_scale=1.0):
    center = frame.get_edge_center(side) + side * (0.43 + buff)
    arrow = Arc(radius=0.43, start_angle=PI / 2, angle=-PI,
                arc_center=center, color=HIGHLIGHT_COLOR, stroke_width=2).add_tip(tip_length=0.12)
    return VGroup(arrow, label("180°", 19 * text_scale, HIGHLIGHT_COLOR)
                  .move_to(center + DOWN * 0.78))


def outcome_mark(*, accepted, color=None):
    """Geometric marks avoid dependence on check/cross font glyphs."""
    color = color or (SUCCESS if accepted else CAUTION)
    if accepted:
        return VMobject(color=color, stroke_width=4).set_points_as_corners([
            [-0.14, 0, 0], [-0.02, -0.12, 0], [0.23, 0.18, 0],
        ])
    return VGroup(
        Line([-0.14, -0.14, 0], [0.14, 0.14, 0], color=color, stroke_width=4),
        Line([-0.14, 0.14, 0], [0.14, -0.14, 0], color=color, stroke_width=4),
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
                         color=HIGHLIGHT_COLOR, stroke_width=1.5).add_tip(tip_length=0.1)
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
        label("?", 64, FOREGROUND).move_to([4.25, 0.45, 0]),
    ).set_y(-0.25)
