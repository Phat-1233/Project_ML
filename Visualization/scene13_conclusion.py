"""Scene 13 / 5.5 — Original Mixup summary and cited end card."""

import numpy as np
from manim import (
    Create, Dot, FadeIn, FadeOut, Group, ImageMobject, Indicate, LEFT, Line,
    MathTex, RESAMPLING_ALGORITHMS, RIGHT, Transform, UP, VGroup, Write,
)

from mixup_visuals.components import image_card, neural_network
from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import ACCENT, BACKGROUND, CAT, DOG, GRID_COLOR, MIXUP, MUTED, label


class Scene13Conclusion(NarratedScene):
    NOMINAL_TIMES = (0, 3, 7, 13, 17, 20, 26, 30)

    def construct(self):
        narration = self.prepare_narration(13)
        if narration.audio_path:
            actual_times = (
                0, self.phrase_time("Instead of learning"),
                self.phrase_time("combinations of them"),
                self.phrase_time("By interpolating both inputs and labels"),
                self.phrase_time("It can act as an effective regularizer"),
                self.phrase_time("And sometimes"),
                self.phrase_time("but the way it sees the data"),
                self.video_duration,
            )
        else:
            actual_times = (*self.NOMINAL_TIMES[:-1], self.video_duration)
        self.configure_timeline(self.NOMINAL_TIMES, actual_times)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        header = label("5.5   CONCLUSION", 20).to_corner(UP + LEFT, buff=0.45)
        self.cat, self.dog = image_card("cat"), image_card("dog")
        for card, x in ((self.cat, -4.05), (self.dog, 4.05)):
            card.shift([x - card[0].get_x(), 0.7 - card[0].get_y(), 0])
        self.add(header, self.cat, self.dog)
        source = label("CIFAR-10 · Krizhevsky, 2009", 15, MUTED).move_to([0, -2.8, 0])
        headline = label("Learn from combinations of examples", 30).move_to([0, 2.8, 0])
        self.play(FadeIn(headline), FadeIn(source), run_time=0.7)
        self._hold_to(3)
        cat_pixels = self.cat[1].get_pixel_array()[:, :, :3]
        dog_pixels = self.dog[1].get_pixel_array()[:, :, :3]
        self.mixed_cards = Group()
        for x, weight in zip((-2.025, 0, 2.025), (0.75, 0.5, 0.25)):
            frame = self.cat[0].copy().set_stroke(MIXUP).move_to([x, 0.7, 0])
            image = ImageMobject(mixup_pixels(cat_pixels, dog_pixels, weight))
            image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            image.set_height(self.cat[1].height).move_to(frame)
            note = MathTex(rf"\lambda={weight:g}", font_size=22, color=MIXUP)
            note.move_to([x, -0.1, 0])
            self.mixed_cards.add(Group(frame, image, note))
        self.play(*[FadeIn(card) for card in self.mixed_cards], run_time=1.0)
        self._hold_to(7)
        self.line = Line([-4.05, 1.25, 0], [4.05, 1.25, 0], color=GRID_COLOR)
        self.points = VGroup(*[
            Dot([x, 1.25, 0], radius=0.10, color=CAT if i == 0 else DOG if i == 4 else MIXUP)
            for i, x in enumerate((-4.05, -2.025, 0, 2.025, 4.05))
        ])
        self.play(FadeOut(self.mixed_cards, scale=0.15),
                  self.cat.animate.scale(0.7).shift(UP * 0.55),
                  self.dog.animate.scale(0.7).shift(UP * 0.55),
                  Create(self.line), FadeIn(self.points), run_time=1.0)
        self.play(Indicate(self.points[1:4], color=MIXUP), run_time=0.6)
        self._hold_to(13)
        self.formulas = VGroup(*[
            MathTex(rf"\tilde{{{v}}}", "=", rf"\lambda {v}_i", "+",
                    rf"(1-\lambda){v}_j", font_size=38)
            for v in ("x", "y")
        ]).arrange(np.array([0, -1, 0]), buff=0.45).move_to([0, -0.45, 0])
        for formula in self.formulas:
            formula[0].set_color(MIXUP)
            formula[2].set_color(CAT)
            formula[4].set_color(DOG)
        self.play(Write(self.formulas), run_time=0.9)
        self.play(Indicate(VGroup(*[formula[2] for formula in self.formulas]), color=CAT),
                  Indicate(VGroup(*[formula[4] for formula in self.formulas]), color=DOG), run_time=0.6)
        self._hold_to(17)
        network, _, _ = neural_network()
        network.scale(0.5).move_to([4.6, -1.4, 0])
        architecture = label("Same architecture", 20, ACCENT).move_to([4.6, -2.1, 0])
        self.play(FadeIn(network), FadeIn(architecture), run_time=0.6)
        self._hold_to(20)
        self.play(FadeOut(network), FadeOut(architecture), FadeOut(self.formulas),
                  FadeOut(self.cat), FadeOut(self.dog), FadeOut(self.line),
                  FadeOut(self.points), FadeOut(headline),
                  FadeIn(label("MIXUP", 64, MIXUP).move_to([0, 1.15, 0])), run_time=0.9)
        self._hold_to(26)
        subtitle = label("Beyond Empirical Risk Minimization", 31).move_to([0, 0.05, 0])
        paper = VGroup(
            label("Hongyi Zhang · Moustapha Cisse · Yann N. Dauphin · David Lopez-Paz", 19, MUTED),
            label("ICLR 2018 · arXiv:1710.09412", 21, MUTED),
        ).arrange(np.array([0, -1, 0]), buff=0.2).move_to([0, -1.15, 0])
        self.play(FadeIn(subtitle), FadeIn(paper), run_time=0.7)
        self._hold_to(30)
