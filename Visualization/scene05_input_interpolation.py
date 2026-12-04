"""Scene 05 / 3.1 — Interpolate real CIFAR-10 inputs, down to each RGB channel."""

import numpy as np
from manim import (
    Create, FadeIn, FadeOut, Indicate, LEFT, Line, MathTex, Rectangle,
    RIGHT, Transform, UP, VGroup, Write, linear,
)

from mixup_visuals.input_interpolation import PixelInterpolation
from mixup_visuals.mixup_intro import (
    INPUT_LAYOUT, MIXED, MixupDiagram, image_mix_arrows,
)
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import ACCENT, BACKGROUND, CAT, DOG, MUTED, label


class Scene05InputInterpolation(NarratedScene):
    """Keep Cat = x_i and its weight lambda throughout the pixel calculation."""

    NOMINAL_TIMES = (0, 4, 7, 11, 15, 20, 22, 30, 42, 45)
    PIXEL = (20, 20)
    COMPACT_SCALE = 0.58

    def construct(self):
        narration = self.prepare_narration(5)
        if narration.audio_path:
            if len(narration.paragraphs) != 8 or len(narration.sentences) != 9:
                raise ValueError(
                    "Scene 05 needs eight paragraph and nine sentence timestamps "
                    "from its existing voiceover"
                )
            paragraphs = narration.paragraphs
            actual_times = (
                0, narration.sentences[1]["start"],
                *(paragraph["start"] for paragraph in paragraphs[1:]),
                narration.duration,
            )
        else:
            actual_times = self.NOMINAL_TIMES
        self.configure_timeline(self.NOMINAL_TIMES, actual_times)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self._add_chrome()
        self._introduce_inputs()
        self._name_inputs()
        self._combine_inputs()
        self._introduce_lambda()
        self._write_formula()
        self._set_weight()
        self._show_contributions()
        self._explain_pixels()
        self._transition()

    def _add_chrome(self):
        header = label("05 / 3.1   INPUT INTERPOLATION", 20, MUTED)
        header.to_corner(UP + LEFT, buff=0.45)
        dataset = label("CIFAR-10 · 10 classes", 18, MUTED)
        dataset.to_corner(UP + RIGHT, buff=0.45)
        self.headline = label("Two training inputs", 30).move_to([0, 2.65, 0])
        source = label("CIFAR-10 · Krizhevsky, 2009", 14, MUTED)
        source.move_to([0, -2.72, 0])
        self.diagram = MixupDiagram(0.7, layout=INPUT_LAYOUT)
        self.full_cards = tuple(card.copy() for card in (
            self.diagram.cat, self.diagram.result, self.diagram.dog,
        ))
        self.input_names = VGroup(
            MathTex("x_i", font_size=30, color=CAT).move_to([-3.8, -0.78, 0]),
            MathTex("x_j", font_size=30, color=DOG).move_to([3.8, -0.78, 0]),
        )
        self.output_name = MathTex(r"\tilde{x}", font_size=32, color=MIXED)
        self.output_name.move_to([0, -1.44, 0])
        self.add(header, dataset, self.headline, source, self.diagram.inputs)

    def _introduce_inputs(self):
        self.play(Indicate(self.diagram.cat[0], color=CAT, scale_factor=1.05),
                  Indicate(self.diagram.dog[0], color=DOG, scale_factor=1.05),
                  run_time=1.2)
        self._hold_to(4)

    def _name_inputs(self):
        # The second sentence of paragraph one introduces the two symbols.
        self._hold_to(4.9)
        self.play(Write(self.input_names[0]), run_time=0.6)
        self._hold_to(5.9)
        self.play(Write(self.input_names[1]), run_time=0.5)
        self._hold_to(7)

    def _combine_inputs(self):
        self.play(Transform(self.headline,
                            label("One interpolated input", 30).move_to(self.headline)),
                  Write(self.output_name),
                  Indicate(self.diagram.input_arrows, color=ACCENT), run_time=0.8)
        self.play(self.diagram.weight.animate.set_value(0.5), run_time=1.6)
        self._hold_to(11)

    def _introduce_lambda(self):
        self.lambda_note = MathTex(r"0 \leq \lambda \leq 1", font_size=30, color=ACCENT)
        self.lambda_note.move_to([0, 1.65, 0])
        self._hold_to(12.6)
        self.play(Write(self.lambda_note), run_time=1.0)
        self._hold_to(15)

    @staticmethod
    def _formula(cat_coefficient, dog_coefficient):
        formula = MathTex(
            r"\tilde{x}", "=", cat_coefficient, "x_i", "+", dog_coefficient, "x_j",
            font_size=40,
        ).move_to([0, 2.65, 0])
        formula[0].set_color(MIXED)
        formula[2:4].set_color(CAT)
        formula[5:7].set_color(DOG)
        return formula

    def _write_formula(self):
        self.formula = self._formula(r"\lambda", r"(1-\lambda)")
        self.play(FadeOut(self.headline), Write(self.formula[:2]), run_time=0.6)
        self._hold_to(16)
        self.play(Write(self.formula[2:4]), run_time=0.6)
        self._hold_to(17.1)
        self.play(Write(self.formula[5:7]), run_time=0.7)
        self._hold_to(18.6)
        self.play(Write(self.formula[4]), run_time=0.35)
        self._hold_to(20)
        # Consolidate the individually written terms before transforming them.
        self.add(self.formula)

    def _set_weight(self):
        self._hold_to(20.7)
        self.play(Transform(self.lambda_note, MathTex(
            r"\lambda = 0.7", font_size=30, color=ACCENT,
        ).move_to(self.lambda_note)),
            Transform(self.formula, self._formula("0.7", "0.3")),
            self.diagram.weight.animate.set_value(0.7), run_time=0.9)
        self._hold_to(22)

    def _show_contributions(self):
        self.contributions = VGroup(
            label("70% pixel values", 20, CAT).move_to([-2.05, 1.0, 0]),
            label("30% pixel values", 20, DOG).move_to([2.05, 1.0, 0]),
        )
        self._hold_to(24.1)
        self.play(FadeIn(self.contributions[0]),
                  Indicate(self.formula[2:4], color=CAT), run_time=0.55)
        self._hold_to(26.65)
        self.play(FadeIn(self.contributions[1]),
                  Indicate(self.formula[5:7], color=DOG), run_time=0.55)
        self._hold_to(28)
        self._compact_inputs()
        self._hold_to(30)

    def _compact_inputs(self):
        targets = []
        for card, x in zip(self.full_cards, (-4.8, 0, 4.8)):
            target = card.copy().scale(self.COMPACT_SCALE)
            target.shift(np.array([x, 1.2, 0]) - target[0].get_center())
            targets.append(target)
        arrows = image_mix_arrows(*(target[0] for target in targets))
        self.add(self.input_names, self.contributions)
        self.play(FadeOut(self.input_names), FadeOut(self.contributions),
                  self.diagram.cat.animate.scale(self.COMPACT_SCALE).move_to(targets[0]),
                  self.diagram.result.animate.scale(self.COMPACT_SCALE).move_to(targets[1]),
                  self.diagram.dog.animate.scale(self.COMPACT_SCALE).move_to(targets[2]),
                  self.output_name.animate.scale(0.65).move_to([0, 0.37, 0]),
                  self.lambda_note.animate.scale(0.8).move_to([5.0, 2.65, 0]),
                  Transform(self.diagram.input_arrows, arrows), run_time=1.2)

    def _explain_pixels(self):
        self.pixel_panel = PixelInterpolation(
            self.diagram.cat_pixels, self.diagram.dog_pixels, pixel=self.PIXEL,
        )
        self.markers = VGroup(*[
            self.pixel_panel.pixel_marker(image, color)
            for image, color in (
                (self.diagram.cat[1], CAT), (self.diagram.dog[1], DOG),
                (self.diagram.image, MIXED),
            )
        ])
        self.pixel_heading = label("Each corresponding RGB channel", 20, ACCENT)
        self.pixel_heading.move_to([0, 0.025, 0])
        self.play(Create(self.markers), FadeIn(self.pixel_panel.zooms),
                  FadeIn(self.pixel_heading), run_time=2.0)
        self.play(FadeIn(self.pixel_panel.rows), run_time=1.2)
        self._hold_to(36.2)
        for row, color in zip(self.pixel_panel.rows, self.pixel_panel.CHANNEL_COLORS):
            self.play(Indicate(row, color=color, scale_factor=1.05), run_time=0.75)
        self.play(FadeIn(self.pixel_panel.result), run_time=0.7)
        self._hold_to(42)

    def _transition(self):
        self.add(self.pixel_panel.group)
        arrows = image_mix_arrows(*(card[0] for card in self.full_cards))
        self.play(FadeOut(self.pixel_panel.group), FadeOut(self.markers),
                  FadeOut(self.pixel_heading),
                  self.diagram.cat.animate.scale(1 / self.COMPACT_SCALE).move_to(self.full_cards[0]),
                  self.diagram.result.animate.scale(1 / self.COMPACT_SCALE).move_to(self.full_cards[1]),
                  self.diagram.dog.animate.scale(1 / self.COMPACT_SCALE).move_to(self.full_cards[2]),
                  Transform(self.diagram.input_arrows, arrows),
                  self.output_name.animate.scale(1 / 0.65).move_to([0, -1.44, 0]),
                  self.lambda_note.animate.scale(1 / 0.8).move_to([0, 1.65, 0]),
                  FadeIn(self.input_names), run_time=0.65)
        grid, scan = self._pixel_grid()
        self.play(Create(grid), FadeIn(scan), run_time=0.3)
        self.play(scan.animate.move_to(self.diagram.image.get_bottom()),
                  run_time=0.8, rate_func=linear)
        self.play(FadeOut(scan), FadeOut(grid),
                  self.formula.animate.move_to([0, 2.82, 0]), run_time=0.35)
        # Keep the input formula and all three images; leave room for Scene 06's labels.
        self._hold_to(45)

    def _pixel_grid(self):
        image = self.diagram.image
        left, right = image.get_left()[0], image.get_right()[0]
        bottom, top = image.get_bottom()[1], image.get_top()[1]
        height, width = self.diagram.cat_pixels.shape[:2]
        grid = VGroup(*[
            Line([x, bottom, 0], [x, top, 0], stroke_color=MIXED,
                 stroke_width=0.45, stroke_opacity=0.4)
            for x in np.linspace(left, right, width + 1)[1:-1]
        ], *[
            Line([left, y, 0], [right, y, 0], stroke_color=MIXED,
                 stroke_width=0.45, stroke_opacity=0.4)
            for y in np.linspace(bottom, top, height + 1)[1:-1]
        ])
        scan = Rectangle(width=image.width, height=image.height / 10,
                         fill_color=ACCENT, fill_opacity=0.3, stroke_width=0)
        scan.move_to(image.get_top())
        return grid, scan
