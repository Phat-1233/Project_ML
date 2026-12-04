"""Scene 07 / 4 — Alpha controls the distribution of sampled Mixup ratios."""

import numpy as np
from manim import (
    Create, DecimalNumber, Dot, FadeIn, FadeOut, Group, Indicate, LEFT,
    MathTex, RIGHT, Transform, UP, UpdateFromAlphaFunc, VGroup, Write, linear,
)

from mixup_visuals.components import class_point
from mixup_visuals.label_interpolation import LambdaSlider
from mixup_visuals.mixup_intro import MIXED, MixupDiagram
from mixup_visuals.mixup_strength import (
    BETA_ALPHAS, SAMPLE_SEED, BetaDensityPlot, MixedSampleStrip, sample_lambdas,
)
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import ACCENT, BACKGROUND, CAT, DOG, MUTED, label


class Scene07MixupStrength(NarratedScene):
    """Compare three Beta distributions using the same axes and image positions."""

    NOMINAL_TIMES = (0, 3, 7, 15, 19, 27, 36, 39, 41, 45)

    def construct(self):
        narration = self.prepare_narration(7)
        if narration.audio_path:
            if len(narration.paragraphs) != 7:
                raise ValueError(
                    "Scene 07 needs seven paragraph timestamps from its existing voiceover"
                )
            if len(narration.sentences) != 9:
                raise ValueError(
                    "Scene 07 needs nine sentence timestamps from its existing voiceover"
                )
            paragraphs, sentences = narration.paragraphs, narration.sentences
            actual_times = (
                0, paragraphs[1]["start"], paragraphs[2]["start"],
                sentences[3]["start"], paragraphs[3]["start"],
                paragraphs[4]["start"], paragraphs[5]["start"],
                paragraphs[6]["start"], sentences[-1]["start"], narration.duration,
            )
        else:
            actual_times = self.NOMINAL_TIMES
        self.configure_timeline(self.NOMINAL_TIMES, actual_times)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self._add_chrome()
        self._remove_fixed_ratio()
        self._introduce_beta()
        self._show_small_alpha()
        self._recover_erm()
        self._show_uniform()
        self._show_large_alpha()
        self._summarize()
        self._transition()

    def _add_chrome(self):
        header = label("07 / 4   CONTROLLING MIXUP STRENGTH", 20, MUTED)
        header.to_corner(UP + LEFT, buff=0.45)
        dataset = label("CIFAR-10", 18, MUTED)
        dataset.to_corner(UP + RIGHT, buff=0.45)
        source = label("CIFAR-10 · Krizhevsky, 2009", 14, MUTED)
        source.move_to([0, -2.78, 0])
        # Reconstruct the previous scene's final question for independent renders.
        self.diagram = MixupDiagram(0.7, layout=(
            (-4.05, 0.7, 0), (0, 0.7, 0), (4.05, 0.7, 0),
        ))
        for card, scale, x in (
            (self.diagram.cat, 0.65, -4.05),
            (self.diagram.dog, 0.65, 4.05),
            (self.diagram.result, 0.65 * 1.45 * 0.78, 0),
        ):
            card.scale(scale)
            card.shift(np.array([x, 0.7, 0]) - card[0].get_center())
        input_formula = MathTex(
            r"\tilde{y}", "=", r"\lambda y_i", "+", r"(1-\lambda)y_j",
            font_size=31,
        ).move_to([0, 2.82, 0])
        input_formula[0].set_color(MIXED)
        input_formula[2].set_color(CAT)
        input_formula[4].set_color(DOG)
        slider = LambdaSlider(self.diagram.weight, width=4.1).move_to([0, -1.8, 0])
        question = label("Why lambda = 0.7?", 28, ACCENT).move_to([0, -0.75, 0])
        question_mark = label("?", 28, ACCENT).next_to(slider.value_label, RIGHT, buff=0.18)
        output_name = MathTex(r"\tilde{x}", font_size=32, color=MIXED)
        output_name.move_to([0, -0.21, 0])
        self.initial_question = Group(
            input_formula, self.diagram.result, slider, question, question_mark, output_name,
        )
        self.add(header, dataset, source, self.diagram.cat, self.diagram.dog,
                 self.initial_question)

    def _remove_fixed_ratio(self):
        self.headline = label("A new lambda for each pair", 30).move_to([0, 2.82, 0])
        targets = []
        for card, x in ((self.diagram.cat, -5.85), (self.diagram.dog, 5.85)):
            target = card.copy().scale(0.85)
            target.shift(np.array([x, -1.35, 0]) - target[0].get_center())
            targets.append(target)
        self.play(FadeOut(self.initial_question), FadeIn(self.headline),
                  Transform(self.diagram.cat, targets[0]),
                  Transform(self.diagram.dog, targets[1]), run_time=0.9)
        self._hold_to(3)

    def _introduce_beta(self):
        self.beta_formula = MathTex(
            r"\lambda", r"\sim\mathrm{Beta}(", r"\alpha", ",", r"\alpha",
            r"),\quad", r"\alpha>0", font_size=37,
        ).move_to([0, 2.82, 0])
        self.beta_formula[0].set_color(MIXED)
        for index in (2, 4, 6):
            self.beta_formula[index].set_color(ACCENT)
        self.parameter_roles = VGroup(
            label("λ · sampled mixing ratio", 20, MIXED).move_to([-2.55, 2.2, 0]),
            label("α · distribution parameter", 20, ACCENT).move_to([2.55, 2.2, 0]),
        )
        self.plot = BetaDensityPlot().move_to([-0.45, 0.65, 0])
        self.play(FadeOut(self.headline), Write(self.beta_formula),
                  FadeIn(self.parameter_roles), run_time=1.0)
        self.play(Create(self.plot), run_time=0.8)
        self._hold_to(7)

    def _show_small_alpha(self):
        self.current_alpha = BETA_ALPHAS[0]
        weights = sample_lambdas(self.current_alpha)
        self.curve = self.plot.curve_for(self.current_alpha)
        self.warnings = self.plot.endpoint_warnings
        self.markers = self.plot.markers_for(weights)
        self.strip = MixedSampleStrip(self.diagram.cat_pixels, self.diagram.dog_pixels, weights)
        self.strip.shift(np.array([0, -1.35, 0]) - self.strip.frames.get_center())
        self.alpha_value = DecimalNumber(
            self.current_alpha, num_decimal_places=1, font_size=32, color=ACCENT,
        ).move_to([5.9, 1.42, 0])
        prefix = label("α =", 28, ACCENT).next_to(self.alpha_value, LEFT, buff=0.12)
        self.alpha_badge = VGroup(prefix, self.alpha_value)
        self.behavior = label("Near endpoints", 20, MIXED).move_to([5.45, 0.85, 0])
        self.sample_note = label(f"Seeded Beta samples · seed = {SAMPLE_SEED}", 17, MUTED)
        self.sample_note.move_to([0, -2.4, 0])
        self.weight_note = label("λ weights Cat; 1 − λ weights Dog", 17, MUTED)
        self.weight_note.move_to([0, -0.74, 0])
        self.play(FadeIn(self.alpha_badge), FadeIn(self.behavior),
                  Create(self.curve), FadeIn(self.warnings), run_time=1.1)
        self.play(FadeIn(self.markers), FadeIn(self.strip),
                  FadeIn(self.sample_note), FadeIn(self.weight_note), run_time=1.0)
        self._hold_to(11)
        self.play(Indicate(self.strip.frames[0], color=DOG),
                  Indicate(self.strip.frames[-1], color=CAT), run_time=0.8)
        self._hold_to(15)

    def _recover_erm(self):
        # Zero is only a limit of valid positive alpha, never a Beta parameter.
        self.erm_limit = VGroup(
            MathTex(r"\alpha\to0", font_size=28, color=ACCENT)
            .move_to([5.45, 0.15, 0]),
            label("Recovers ERM", 19, ACCENT).move_to([5.45, -0.28, 0]),
        )
        self.play(Write(self.erm_limit), run_time=0.8)
        self._hold_to(19)

    def _change_distribution(self, alpha, behavior, *extra_animations):
        start_alpha = self.current_alpha
        start_weights = self.strip.weights.copy()
        end_weights = sample_lambdas(alpha)

        def weights_at(progress):
            return (1 - progress) * start_weights + progress * end_weights

        def update_curve(curve, progress):
            value = (1 - progress) * start_alpha + progress * alpha
            curve.become(self.plot.curve_for(value))

        # The same interpolated ratios drive pixels, captions and x markers.
        self.play(
            UpdateFromAlphaFunc(self.curve, update_curve),
            UpdateFromAlphaFunc(self.strip, lambda strip, t: strip.set_weights(weights_at(t))),
            UpdateFromAlphaFunc(self.markers, lambda markers, t: markers.become(
                self.plot.markers_for(weights_at(t)))),
            UpdateFromAlphaFunc(self.alpha_value, lambda number, t: number.set_value(
                (1 - t) * start_alpha + t * alpha)),
            Transform(self.behavior, label(behavior, 20, MIXED).move_to(self.behavior)),
            *extra_animations, run_time=1.8, rate_func=linear,
        )
        self.current_alpha = alpha

    def _show_uniform(self):
        self._change_distribution(BETA_ALPHAS[1], "Uniform",
                                  FadeOut(self.warnings), FadeOut(self.erm_limit))
        self._hold_to(27)

    def _show_large_alpha(self):
        self._change_distribution(BETA_ALPHAS[2], "Near 0.5")
        self.play(Indicate(self.strip.frames, color=MIXED, scale_factor=1.04), run_time=0.6)
        self._hold_to(36)

    def _summarize(self):
        self.play(Indicate(self.alpha_badge, color=ACCENT),
                  Indicate(self.strip.frames, color=MIXED, scale_factor=1.04), run_time=0.8)
        self._hold_to(39)

    def _transition(self):
        chart = VGroup(self.plot, self.curve, self.markers)
        self.play(chart.animate.scale(0.72).shift(UP * 0.25),
                  FadeOut(self.parameter_roles), FadeOut(self.alpha_badge),
                  FadeOut(self.behavior), FadeOut(self.sample_note),
                  FadeOut(self.weight_note), run_time=0.7)
        self._hold_to(41)
        self.generalization_question = label(
            "Why does Mixup improve generalization?", 30, ACCENT,
        ).move_to([0, 2.0, 0])
        self.play(FadeOut(chart), FadeOut(self.beta_formula),
                  Write(self.generalization_question), run_time=0.65)
        self._hold_to(42.4)
        mixed_points = VGroup(*[
            Dot(frame.get_center(), radius=0.065, color=MIXED).set_opacity(0.3)
            for frame in self.strip.frames
        ])
        self.endpoints = VGroup(
            class_point(0, self.diagram.cat[0].get_center(), size=0.11),
            class_point(1, self.diagram.dog[0].get_center(), size=0.11),
        )
        self.play(FadeOut(self.strip, scale=0.9), FadeIn(mixed_points),
                  FadeOut(self.diagram.cat, scale=0.15),
                  FadeOut(self.diagram.dog, scale=0.15), FadeIn(self.endpoints), run_time=0.65)
        self.endpoint_names = VGroup(
            label("A · Cat", 22, CAT).move_to([-2.4, -0.35, 0]),
            label("B · Dog", 22, DOG).move_to([2.4, -0.35, 0]),
        )
        self.play(self.endpoints[0].animate.move_to([-2.4, 0.25, 0]),
                  self.endpoints[1].animate.move_to([2.4, 0.25, 0]),
                  mixed_points.animate.shift(UP * 0.3).set_opacity(0.15),
                  FadeIn(self.endpoint_names), run_time=0.55)
        self._hold_to(44)
        self.play(FadeOut(mixed_points), FadeOut(self.generalization_question), run_time=0.45)
        self._hold_to(45)
