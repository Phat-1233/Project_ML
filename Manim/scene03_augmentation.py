"""Scene 03 / 2.1 — From Data Augmentation to Mixup, with English narration."""

import json
from pathlib import Path

from manim import (
    BOLD, Create, DEGREES, DOWN, FadeIn, FadeOut, Group, Indicate, LEFT, NORMAL, PI,
    ReplacementTransform, RIGHT, Rotate, Succession, SurroundingRectangle, Text, Transform,
    TransformFromCopy, UP, VGroup, Write,
)

from mixup_visuals.augmentation_visuals import (
    AugmentationRow, XRAY_COLOR, expert_icon, flip_image, mixup_handoff,
    outcome_mark, rotation_indicator, transform_choices, xray_card,
)
from mixup_visuals.components import image_card
from mixup_visuals.english_sync import configure_english_timeline, hold_phrase, phrase_run_time
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import ACCENT, BACKGROUND, CAT, FONT, MUTED, TEXT

ROOT = Path(__file__).resolve().parent


class Scene03Augmentation(NarratedScene):
    """Label-preserving transforms motivate a question about different classes."""

    NOMINAL_TIMES = (0, 5, 13, 17, 25, 31, 38, 45)
    TEXT_SCALE = 0.90
    CAPTION_FONT_SIZE = 18
    CONTENT_CENTER_Y = -0.45
    CONTENT_MAX_HEIGHT = 3.85

    def _label(self, value, size=24, color=TEXT, *, bold=False):
        return Text(value, font=FONT, font_size=size * self.TEXT_SCALE, color=color,
                    weight=BOLD if bold else NORMAL)

    def _center_content(self, *mobjects):
        content = Group(*mobjects)
        if content.height > self.CONTENT_MAX_HEIGHT:
            content.scale(self.CONTENT_MAX_HEIGHT / content.height)
        content.set_y(self.CONTENT_CENTER_Y)
        return content

    def construct(self):
        narration = self.prepare_narration(3)
        configure_english_timeline(self, self.NOMINAL_TIMES, (
            "For example", "But not every transformation", "Rotating a cat image",
            "Traditional data augmentation", "It also typically", "So instead",
        ))
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self._add_chrome()
        self._introduce_augmentation()
        self._augment_cat()
        self._compare_domains()
        self._rotate_examples()
        self._explain_expertise()
        self._same_class()
        self._transition()

    def _add_chrome(self):
        header = self._label("2.1   FROM DATA AUGMENTATION TO MIXUP", 20)
        header.to_corner(UP + LEFT, buff=0.45)
        self.headline = self._label("Data Augmentation", 34).move_to([0, 1.94, 0])
        self.source = self._label("CIFAR-10 · Krizhevsky, 2009", 13, MUTED)
        self.source.move_to([0, -2.80, 0])
        metadata = json.loads((ROOT / "assets/xray/manifest.json").read_text(encoding="utf-8"))
        self.xray_source = self._label(metadata["display_credit"], 12, MUTED)
        if self.xray_source.width > 12.7:
            self.xray_source.scale_to_fit_width(12.7)
        self.xray_source.move_to([0, -3.05, 0])
        # Introduce the canonical Cat after Scene 02's question about sample gaps.
        self.opening_cat = image_card("cat").scale(1.15).move_to([0, self.CONTENT_CENTER_Y, 0])
        self.add(header, self.source, self.opening_cat)

    def _introduce_augmentation(self):
        self.row = AugmentationRow()
        self.preserved = self._label("New images · Same Cat label", 25, CAT)
        self.preserved.next_to(self.row.operations, DOWN, buff=0.32)
        self._center_content(self.row.group, self.preserved)
        self.original_target = self.row.original.copy()
        self.operation_target = self.row.operations[0].copy()

        # Center the single-image introduction before opening the full row.
        self.row.original.move_to([0, 0, 0])
        self.row.operations[0].next_to(self.row.original, DOWN, buff=0.24)
        self.intro_note = self._label("Improve generalization", 25, bold=True)
        self.intro_note.next_to(self.row.operations[0], DOWN, buff=0.34)
        self._center_content(self.row.original, self.row.operations[0], self.intro_note)
        self.play(FadeIn(self.headline), run_time=0.6)
        self.play(ReplacementTransform(self.opening_cat, self.row.original),
                  FadeIn(self.row.operations[0]), FadeIn(self.intro_note), run_time=1.1)
        self._highlight_augmentation_name()
        self._hold_to(5)

    def _highlight_augmentation_name(self):
        """Pulse the headline's color and size at the first spoken name."""
        hold_phrase(self, "data augmentation", 2.2, occurrence=1)
        duration = phrase_run_time(self, "data augmentation", 1.0, occurrence=1)
        self.play(Indicate(self.headline, color=ACCENT, scale_factor=1.08), run_time=duration)

    def _augment_cat(self):
        self.play(FadeOut(self.intro_note), Create(self.row.links),
                  Transform(self.row.original, self.original_target),
                  Transform(self.row.operations[0], self.operation_target), run_time=0.4)
        for index, card in enumerate(self.row.variants):
            hold_phrase(self, ("flipping", "slightly rotating", "resizing")[index], 6 + index)
            self.play(TransformFromCopy(self.row.original, card),
                      FadeIn(self.row.operations[index + 1]), run_time=0.2)
            image = card[1]
            animation = (
                flip_image(image) if index == 0 else
                Rotate(image, angle=15 * DEGREES) if index == 1 else
                image.animate.scale(0.85)
            )
            self.play(animation, run_time=0.3)
        hold_phrase(self, "keep the same label", 11)
        self.play(Write(self.preserved), run_time=0.4)
        self._hold_to(13)

    def _compare_domains(self):
        cat_target = self.row.original.copy()
        # Fit the image diagonal, so the full 180-degree turn stays in the card.
        cat_target[1].scale(0.85)
        cat_target.shift([-3.25 - cat_target[0].get_x(), 0.20 - cat_target[0].get_y(), 0])
        self.xray = xray_card(text_scale=self.TEXT_SCALE)
        self.xray.scale(cat_target[0].width / self.xray[0].width)
        self.xray.shift([3.25 - self.xray[0].get_x(), 0.20 - self.xray[0].get_y(), 0])
        self.task_labels = VGroup(
            self._label("Cat classification", 23, CAT).next_to(cat_target[0], UP, buff=0.32),
            self._label("Orientation-sensitive task", 23, XRAY_COLOR)
            .next_to(self.xray[0], UP, buff=0.32),
        )
        self._center_content(cat_target, self.xray, self.task_labels)
        self.play(FadeOut(self.row.variants), FadeOut(self.row.operations),
                  FadeOut(self.row.links), FadeOut(self.preserved),
                  Transform(self.row.original, cat_target),
                  Transform(self.headline,
                            self._label("Does every transform preserve the target?", 30)
                            .move_to(self.headline).set_x(0)), run_time=0.8)
        self.cat = self.row.original
        self.play(FadeIn(self.xray), FadeIn(self.task_labels), FadeIn(self.xray_source), run_time=0.7)
        self._hold_to(17)

    def _rotate_examples(self):
        self.rotations = VGroup(rotation_indicator(self.cat[0], text_scale=self.TEXT_SCALE),
                                rotation_indicator(self.xray[0], text_scale=self.TEXT_SCALE))
        self.outcomes = VGroup(
            VGroup(outcome_mark(accepted=True), self._label("Still Cat", 22, CAT))
            .arrange(RIGHT, buff=0.18).next_to(self.cat, DOWN, buff=0.36),
            VGroup(outcome_mark(accepted=False, color=XRAY_COLOR),
                   self._label("Orientation target changes", 22, XRAY_COLOR))
            .arrange(RIGHT, buff=0.18).next_to(self.xray, DOWN, buff=0.36),
        )
        self.domain_note = self._label("The valid transform depends on the task", 24, bold=True)
        self.domain_note.next_to(self.outcomes, DOWN, buff=0.32).set_x(0)
        # Move the cards together to reserve a separate line for each result.
        complete = Group(self.cat, self.xray, self.task_labels, self.rotations,
                         self.outcomes, self.domain_note)
        offset = self.CONTENT_CENTER_Y - complete.get_y()
        self.rotations.shift(UP * offset)
        self.outcomes.shift(UP * offset)
        self.domain_note.shift(UP * offset)
        current = Group(self.cat, self.xray, self.task_labels)
        self.play(Succession(current.animate.shift(UP * offset), Create(self.rotations)), run_time=0.4)
        # The X-ray and annotation rotate together; the finding label is unchanged.
        # Frames, task titles and captions stay upright.
        self.play(Rotate(self.cat[1], angle=PI), Rotate(self.xray[1], angle=PI), run_time=2.0)
        hold_phrase(self, "preserve its label", 21)
        self.play(Create(self.outcomes[0][0]), FadeIn(self.outcomes[0][1]), run_time=0.35)
        hold_phrase(self, "inappropriate for an X-ray image", 22)
        self.play(Create(self.outcomes[1][0]), FadeIn(self.outcomes[1][1]),
                  FadeIn(self.domain_note), run_time=0.6)
        self._hold_to(25)

    def _explain_expertise(self):
        cat_target = self.cat.copy().scale(0.64).move_to([-4.35, 0, 0])
        xray_target = self.xray.copy().scale(0.64).move_to([-2.55, 0, 0])
        self.principles = VGroup(
            self._label("Dataset-dependent", 27, ACCENT).move_to([-3.45, 1.55, 0]),
            self._label("Requires expert knowledge", 27, XRAY_COLOR).move_to([3.15, 1.55, 0]),
        )
        self.expert = expert_icon().move_to([1.35, 0, 0])
        self.choices = transform_choices().move_to([4.0, 0, 0])
        for tile in self.choices:
            tile[-1].set_color(XRAY_COLOR)
        self.expert_note = self._label("Which transforms preserve the target?", 20, XRAY_COLOR)
        self.expert_note.next_to(Group(self.expert, self.choices), DOWN, buff=0.34)
        self._center_content(cat_target, xray_target, self.principles,
                             self.expert, self.choices, self.expert_note)
        self.play(FadeOut(self.task_labels), FadeOut(self.rotations),
                  FadeOut(self.outcomes), FadeOut(self.domain_note),
                  Transform(self.cat, cat_target), Transform(self.xray, xray_target),
                  Transform(self.headline, self._label("Choose transforms for the task", 30)
                            .move_to(self.headline)), run_time=0.8)
        hold_phrase(self, "dataset-dependent", 26.2)
        self.play(Write(self.principles[0]), run_time=0.5)
        hold_phrase(self, "requires domain expertise", 27.8)
        self.play(FadeIn(self.expert), FadeIn(self.choices),
                  Write(self.principles[1]), FadeIn(self.expert_note), run_time=0.8)
        self._hold_to(31)

    def _same_class(self):
        self.play(FadeOut(self.cat), FadeOut(self.xray), FadeOut(self.principles),
                  FadeOut(self.expert), FadeOut(self.choices), FadeOut(self.expert_note),
                  FadeOut(self.xray_source),
                  Transform(self.headline, self._label("Variants of one sample", 30)
                            .move_to(self.headline)), run_time=0.7)
        self.row = AugmentationRow(transformed=True)
        self.same_class_frame = SurroundingRectangle(
            self.row.group, buff=0.22, corner_radius=0.20,
            stroke_color=CAT, stroke_width=1.5, stroke_opacity=0.7,
        )
        self.same_class_note = self._label("Same class", 27, CAT)
        self.same_class_note.next_to(self.same_class_frame, DOWN, buff=0.28)
        self._center_content(self.row.group, self.same_class_frame, self.same_class_note)
        self.play(FadeIn(self.row.group), Create(self.same_class_frame),
                  Write(self.same_class_note), run_time=0.9)
        hold_phrase(self, "individual samples", 33)
        self.play(*[Indicate(card[2], color=CAT, scale_factor=1.15)
                    for card in self.row.cards], run_time=0.9)
        self._hold_to(38)

    def _transition(self):
        self.handoff = mixup_handoff()
        self.play(FadeOut(self.row.variants), FadeOut(self.row.operations),
                  FadeOut(self.row.links), FadeOut(self.same_class_frame),
                  FadeOut(self.same_class_note),
                  ReplacementTransform(self.row.original, self.handoff[0]),
                  Transform(self.headline,
                            self._label("Combine samples from different classes?", 30)
                            .move_to(self.headline)), run_time=1.0)
        hold_phrase(self, "combine two samples directly", 41)
        self.play(FadeIn(self.handoff[2], shift=RIGHT * 3),
                  FadeIn(self.handoff[1]), run_time=1.1)
        self.play(Write(self.handoff[3]), Write(self.handoff[4]), run_time=0.7)
        self._hold_to(45)
