"""Small reusable Manim objects; no scene timing or global config changes."""

import numpy as np
from manim import (
    Circle, DashedVMobject, Dot, Group, ImageMobject, Line,
    RESAMPLING_ALGORITHMS, RoundedRectangle, Triangle, VGroup,
)

from mixup_visuals.theme import CAT, DOG, GRID_COLOR, MUTED, PANEL, label
from mixup_visuals.canonical_pair import ASSETS, canonical_image_path


def image_card(kind: str, index: int = 0, *, unseen: bool = False) -> Group:
    color = CAT if kind == "cat" else DOG
    path = (canonical_image_path(kind) if index == 0 and not unseen else
            ASSETS / f"{'unseen' if unseen else 'train'}_{kind}_{index}.png")
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run tools/prepare_cifar_assets.py first.")
    image = ImageMobject(path).set_height(0.86)
    image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    border = RoundedRectangle(width=1.05, height=1.06, corner_radius=0.10,
                              stroke_color=color, stroke_width=1.5,
                              fill_color=PANEL, fill_opacity=1)
    if unseen:
        border = DashedVMobject(border, num_dashes=24)
    image.move_to(border)
    caption = label("Unseen" if unseen else kind.title(), 17, MUTED if unseen else color)
    caption.next_to(border, np.array([0, -1, 0]), buff=0.09)
    return Group(border, image, caption)


def neural_network() -> tuple[VGroup, VGroup, VGroup]:
    layers = VGroup(*[
        VGroup(*[Circle(radius=0.115, stroke_color=MUTED, stroke_width=1.4,
                       fill_color=PANEL, fill_opacity=1).move_to([x, (j - (n - 1) / 2) * 0.5, 0])
                 for j in range(n)])
        for x, n in [(-0.8, 3), (0, 4), (0.8, 2)]
    ])
    edges = VGroup(*[
        Line(a.get_center(), b.get_center(), stroke_color=GRID_COLOR,
             stroke_width=1, stroke_opacity=1)
        for left, right in zip(layers, layers[1:]) for a in left for b in right
    ])
    return VGroup(edges, layers), layers, edges


def class_point(kind: int, position, size: float = 0.065):
    """Cat = mint circle, Dog = lavender triangle, distinguishable by shape too."""
    if kind == 0:
        return Dot(position, radius=size, color=CAT)
    return Triangle(fill_color=DOG, fill_opacity=1, stroke_width=0).scale(size * 1.2).move_to(position)


def erm_handoff_points() -> VGroup:
    """The identical class order and positions at the Scene 01 → 02 cut."""
    return VGroup(*[
        class_point(i % 2, [-1.8 + (i // 2) * 0.62 + (i % 2) * 2.7,
                            0.15 + ((i // 2) % 2) * 0.65, 0], size=0.10)
        for i in range(6)
    ])


def distribution(seed: int = 11, count: int = 64) -> VGroup:
    rng = np.random.default_rng(seed)
    points = VGroup()
    for i in range(count):
        radius = np.sqrt(rng.uniform(0.04, 0.9))
        angle = rng.uniform(0, 2 * np.pi)
        position = [-3.6 + 2.3 * radius * np.cos(angle),
                    0.65 + 1.35 * radius * np.sin(angle), 0]
        points.add(class_point(i % 2, position))
    return points
