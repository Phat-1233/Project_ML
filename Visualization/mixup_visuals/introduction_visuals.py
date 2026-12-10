"""Two compact/expanded layouts built from independently movable image cards."""

from pathlib import Path

import numpy as np
from manim import (DOWN, Group, ImageMobject, RESAMPLING_ALGORITHMS,
                   RoundedRectangle, Text, VGroup, VMobject)

from mixup_visuals.introduction_data import ASSETS
from mixup_visuals.theme import ACCENT, BACKGROUND, FONT, FOREGROUND, GRID_COLOR, MUTED, label

# The common theme has pre-existing overrides. Scope the specified warning
# color to this new scene so existing scenes keep their approved visuals.
INTRO_CORRECT = "#75D88B"
INTRO_WARNING = "#F08080"
LABEL_FONT_SIZE, CONFIDENCE_FONT_SIZE = 16, 14
# Lower the entire scene together, including captions, without changing spacing.
SCENE_Y_OFFSET = -.15
CONTENT_TOP, CONTENT_BOTTOM = 2.90 + SCENE_Y_OFFSET, -2.46 + SCENE_Y_OFFSET
QUESTION_Y, SOURCE_Y, CAPTION_Y = (y + SCENE_Y_OFFSET for y in (-2.83, -3.18, -3.66))


def intro_erm_handoff(*, highlight_model: bool = True) -> Text:
    """Identical question geometry at the independent Scene 00/01 boundary.

    The word handles alias disjoint glyphs of one Text, preserving its original
    kerning and spacing instead of rebuilding the question from separate words.
    """
    heading = label("Predictions on Training Samples", 30)
    heading_bottom = 3.45 + SCENE_Y_OFFSET - heading.height / 2
    message = Text(
        "What do we want a model to learn?", font=FONT, font_size=30,
        weight="BOLD", color=FOREGROUND,
    ).move_to([0, (heading_bottom + CAPTION_Y + .25) / 2, 0])
    # Manim Text.text and its glyph sequence both omit whitespace here.
    start = message.text.index("model")
    stop = start + len("model")
    message.model_word = message[start:stop]
    message.other_words = VGroup(*message[:start], *message[stop:])
    if highlight_model:
        message.model_word.set_color(ACCENT)
    return message


class PredictionCard(Group):
    def __init__(self, record, *, directory=ASSETS, intermediate=False):
        color = INTRO_WARNING if intermediate else INTRO_CORRECT
        self.border = RoundedRectangle(
            width=1.66, height=1.66, corner_radius=.04,
            stroke_color=INTRO_WARNING if intermediate else GRID_COLOR,
            stroke_width=1.3, fill_color=BACKGROUND, fill_opacity=1,
        )
        self.image = ImageMobject(Path(directory) / record["file"])
        self.image.height = 1.60
        self.image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.image.move_to(self.border)
        self.predicted_class = label(record["predicted_class"], LABEL_FONT_SIZE, color)
        self.predicted_class.next_to(self.border, DOWN, buff=.07)
        self.confidence = label(record["confidence_text"], CONFIDENCE_FONT_SIZE, color)
        self.confidence.next_to(self.predicted_class, DOWN, buff=.06)
        self.checkmark = VGroup()
        if not intermediate:
            check = VMobject(stroke_color=INTRO_CORRECT, stroke_width=1.8)
            check.set_points_as_corners([[0, .04, 0], [.045, 0, 0], [.13, .11, 0]])
            self.checkmark.add(check)
        line = (VGroup(self.confidence, self.checkmark) if not intermediate
                else VGroup(self.confidence)).arrange(buff=.09)
        line.next_to(self.predicted_class, DOWN, buff=.06)
        self.prediction = VGroup(self.predicted_class, line)
        super().__init__(self.border, self.image, self.prediction)

    @property
    def picture(self):
        return Group(self.border, self.image)


class IntroductionLayout:
    def __init__(self, manifest, *, directory=ASSETS):
        self.rows = [tuple(PredictionCard(row[side], directory=directory,
                                         intermediate=(side == "middle"))
                           for side in ("left", "middle", "right"))
                     for row in manifest["pairs"]]
        cards = [card for row in self.rows for card in row]
        if len(self.rows) != 4:
            raise ValueError("Scene00 requires four pairs in two columns with two pairs each")
        card_width = max(card.width for card in cards)
        self.row_height = max(card.height for card in cards)
        self.row_gap = .60
        grid_height = 2 * self.row_height + self.row_gap
        if grid_height > CONTENT_TOP - CONTENT_BOTTOM:
            raise ValueError("Scene00 image cards exceed the available content height")
        self.compact_x = (card_width + .50) / 2
        self.expanded_x = card_width + .42
        self.column_gap = .90
        self.column_width = (2 * 6.55 - self.column_gap) / 2
        if 2 * self.expanded_x + card_width > self.column_width:
            raise ValueError("Scene00 expanded triples exceed their half-screen columns")
        column_centers = (-(self.column_width + self.column_gap) / 2,
                          (self.column_width + self.column_gap) / 2)
        grid_top = (CONTENT_TOP + CONTENT_BOTTOM + grid_height) / 2
        self.pair_centers = []
        for index, (left, middle, right) in enumerate(self.rows):
            # Anchor on image borders: all image centers share the same row y,
            # even when font metrics differ across class names.
            column, row = divmod(index, 2)
            center_x = column_centers[column]
            y = grid_top - left.border.height / 2 - row * (self.row_height + self.row_gap)
            self.pair_centers.append(np.array([center_x, y, 0]))
            for card, x in ((left, center_x - self.compact_x), (middle, center_x),
                            (right, center_x + self.compact_x)):
                card.shift(np.array([x, y, 0]) - card.border.get_center())
        self.originals = Group(*(card for row in self.rows for card in (row[0], row[2])))
        self.middles = Group(*(row[1] for row in self.rows))
        self.source = label(
            "CIFAR-100 · PreAct ResNet-18 · Our experimental results", 14, MUTED,
        ).move_to([0, SOURCE_Y, 0])
        self.headline = label("Predictions on Training Samples", 30).move_to([0, 3.45 + SCENE_Y_OFFSET, 0])
        self.expanded_headline = label("Predictions Between Training Samples", 30).move_to(self.headline)
        self.question = Text("Why does this happen?", font=FONT, font_size=26,
                             weight="BOLD", color=FOREGROUND).move_to([0, QUESTION_Y, 0])
        # Center in the available body between the headline and subtitle band.
        # This text is visual only; narration/alignment never reads this label.
        self.transition_message = intro_erm_handoff(highlight_model=False)

    def expansion_animations(self):
        return [card.animate.shift([sign * (self.expanded_x - self.compact_x), 0, 0])
                for row in self.rows for card, sign in ((row[0], -1), (row[2], 1))]
