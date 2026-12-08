"""Scene 06 / 3.2 — One lambda for the mixed image and its soft target."""

import numpy as np
from manim import (
    Arrow, Create, Dot, FadeIn, FadeOut, Indicate, LEFT, MathTex,
    ReplacementTransform, RoundedRectangle, Transform,
    TransformFromCopy, UP, VGroup, Write, config, linear,
)

from mixup_visuals.components import neural_network
from mixup_visuals.english_sync import phrase_run_time
from mixup_visuals.label_interpolation import (
    CAT_INDEX, DOG_INDEX, CAT_ONE_HOT, DOG_ONE_HOT,
    LabelVector, LambdaSlider, SoftLabelChart, interpolate_labels,
)
from mixup_visuals.mixup_intro import (
    INPUT_LAYOUT, MIXED, MixupDiagram, image_mix_arrows, pulse_card,
)
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.regularization import regularization_handoff
from mixup_visuals.theme import (
    ACCENT, BACKGROUND, CAT, DOG, ERROR_COLOR, FOREGROUND, MUTED, PANEL, label,
)


class Scene06LabelInterpolation(NarratedScene):
    """Distinguish training targets from predictions without changing the network."""

    NOMINAL_TIMES = (0, 1.4, 3, 4.2, 6, 6.8, 8, 15, 15.4, 16, 16.8, 18, 23, 30, 32.5, 35.8, 37.7, 40, 43.52, 47, 48.5, 50, 52, 56, 58, 63, 65)
    CARD_SCALE = 0.65
    ORIGINAL_END = 55.0
    CAPTION_Y = -3.66
    SAMPLE_SEED = 11
    SAMPLE_COUNT = 10

    def construct(self):
        narration = self.prepare_narration(6)
        # English phrase onsets drive individual visual beats; the final
        # boundary is the allocated video timeline, independent of audio length.
        if narration.audio_path:
            actual_times = (
                0,
                self.phrase_time('new image'),  # storyboard 1.4s
                self.phrase_time('Labeling it as a cat'),  # storyboard 3s
                self.phrase_time('information from the dog image'),  # storyboard 4.2s
                self.phrase_time('Labeling it as a dog'),  # storyboard 6s
                self.phrase_time('fail to reflect'),  # storyboard 6.8s
                self.phrase_time('So Mixup combines'),  # storyboard 8s
                self.phrase_time('ten classes'),  # storyboard 15s
                self.phrase_time('ten elements'),  # storyboard 15.4s
                self.phrase_time('With lambda set to 0.7'),  # storyboard 16s
                self.phrase_time('0.7 to the cat class'),  # storyboard 16.8s
                self.phrase_time('0.3 to the dog class'),  # storyboard 18s
                self.phrase_time('Instead of asking'),  # storyboard 23s
                self.phrase_time('The key'),  # storyboard 30s
                self.phrase_time('inputs and labels'),  # storyboard 32.5s
                self.phrase_time('mixed using'),  # storyboard 35.8s
                self.phrase_time('exactly the same lambda'),  # storyboard 37.7s
                self.phrase_time('We then train'),  # storyboard 40s
                self.phrase_time('The network architecture'),  # storyboard 43.52s
                self.phrase_time('But why choose'),  # storyboard 47s
                self.phrase_time('Does Mixup always'),  # storyboard 48.5s
                self.ORIGINAL_END,  # preserve the complete original 55s ending
                self.phrase_time('randomly sampled'),  # new sampling beat
                self.phrase_time('By adjusting the hyperparameter alpha'),
                self.phrase_time('we can control'),
                narration.duration,  # finish speaking before the handoff
                self.video_duration,
            )
        else:
            actual_times = (*self.NOMINAL_TIMES[:-1], self.video_duration)
        self.configure_timeline(self.NOMINAL_TIMES, actual_times)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self._add_chrome()
        self._question_labels()
        self._reject_cat()
        self._reject_dog()
        self._interpolate_labels()
        self._show_weighted_labels()
        self._show_soft_target()
        self._synchronize_lambda()
        self._train_model()
        self._transition()
        self._random_sampling()
        self._control_strength()
        self._handoff_to_regularization()

    def _add_chrome(self):
        self.header = label("3.2   LABEL INTERPOLATION", 20)
        self.header.to_corner(UP + LEFT, buff=0.45)
        self.source = label("CIFAR-10 · Krizhevsky, 2009", 14, MUTED)
        self.source.move_to([0, -3.22, 0])
        self.diagram = MixupDiagram(0.7, layout=INPUT_LAYOUT)
        # Reconstruct Scene 05's final frame; Manim scenes share no runtime state.
        self.formula = self._formula("x", "0.7", "0.3")
        self.lambda_note = MathTex(r"\lambda = 0.7", font_size=30, color=CAT)
        self.lambda_note.move_to([0, 1.65, 0])
        self.output_name = MathTex(r"\tilde{x}", font_size=32, color=MIXED)
        self.output_name.move_to([0, -1.44, 0])
        self.input_names = VGroup(
            MathTex("x_i", font_size=30, color=CAT).move_to([-3.8, -0.78, 0]),
            MathTex("x_j", font_size=30, color=DOG).move_to([3.8, -0.78, 0]),
        )
        self.add(self.header, self.source, self.diagram.inputs,
                 self.formula, self.lambda_note, self.input_names, self.output_name)

    @staticmethod
    def _formula(variable, cat_coefficient, dog_coefficient):
        formula = MathTex(
            rf"\tilde{{{variable}}}", "=", cat_coefficient, f"{variable}_i",
            "+", dog_coefficient, f"{variable}_j", font_size=38, color=FOREGROUND,
        ).move_to([0, 2.82, 0])
        formula[0].set_color(MIXED)
        formula[2:4].set_color(CAT)
        formula[5:7].set_color(DOG)
        return formula

    def _question_labels(self):
        self.headline = label("Which label fits this image?", 30)
        self.headline.move_to([0, 2.82, 0])
        self.candidates = VGroup(
            label("Cat?", 28, CAT).move_to([-1.15, -1.90, 0]),
            label("Dog?", 28, DOG).move_to([1.15, -1.90, 0]),
        )
        self.play(FadeOut(self.formula), FadeIn(self.headline),
                  FadeIn(self.candidates[0]), run_time=0.7)
        self._hold_to(1.4)
        self.play(FadeIn(self.candidates[1]), run_time=0.5)
        self._hold_to(3)

    def _reject_cat(self):
        self.rejection_note = label("Dog contribution is lost", 20, DOG)
        self.rejection_note.move_to([0, -2.38, 0])
        self.play(Indicate(self.candidates[0], color=CAT), run_time=0.6)
        self._hold_to(4.2)
        self.play(pulse_card(self.diagram.dog),
                  FadeIn(self.rejection_note), run_time=0.7)
        self.play(self.candidates[0].animate.set_opacity(0.3), run_time=0.4)
        self._hold_to(6)

    def _reject_dog(self):
        self.play(Indicate(self.candidates[1], color=DOG), run_time=0.4)
        self._hold_to(6.8)
        self.play(Transform(self.rejection_note,
                            label("Cat contribution is lost", 20, CAT)
                            .move_to(self.rejection_note)),
                  pulse_card(self.diagram.cat), run_time=0.65)
        self.play(self.candidates[1].animate.set_opacity(0.3), run_time=0.3)
        self._hold_to(8)

    def _interpolate_labels(self):
        targets = []
        for card, position in zip(
            (self.diagram.cat, self.diagram.result, self.diagram.dog),
            ((-4.05, 1.75, 0), (0, 1.0, 0), (4.05, 1.75, 0)),
        ):
            target = card.copy().scale(self.CARD_SCALE)
            target.shift(np.asarray(position) - target[0].get_center())
            targets.append(target)
        self.cat_vector = LabelVector(CAT_ONE_HOT, width=4.55, font_size=17)
        self.dog_vector = LabelVector(DOG_ONE_HOT, width=4.55, font_size=17)
        self.cat_vector.move_to([-4.05, -0.10, 0])
        self.dog_vector.move_to([4.05, -0.10, 0])
        self.label_names = VGroup(
            MathTex("y_i", font_size=27, color=CAT).move_to([-4.05, 0.58, 0]),
            MathTex("y_j", font_size=27, color=DOG).move_to([4.05, 0.58, 0]),
        )
        self.formula = self._formula("y", r"\lambda", r"(1-\lambda)")
        self.formula.move_to([0, -1.02, 0])
        self.add(self.candidates)
        self.play(FadeOut(self.candidates), FadeOut(self.rejection_note),
                  FadeOut(self.input_names), FadeOut(self.lambda_note),
                  Transform(self.headline,
                            label("Mix the labels with the same lambda", 28)
                            .move_to(self.headline)),
                  *(card.animate.scale(self.CARD_SCALE).move_to(target)
                    for card, target in zip(
                        (self.diagram.cat, self.diagram.result, self.diagram.dog), targets)),
                  Transform(self.diagram.input_arrows,
                            image_mix_arrows(*(target[0] for target in targets))),
                  self.output_name.animate.scale(0.75).move_to([0, 0.16, 0]),
                  run_time=1.6)
        self.play(FadeIn(self.cat_vector), FadeIn(self.dog_vector),
                  Write(self.label_names), run_time=1.3)
        self.play(Write(self.formula), run_time=1.2)
        self._hold_to(15)

    def _show_weighted_labels(self):
        self.play(Indicate(self.cat_vector.class_labels, color=ACCENT, scale_factor=1.03),
                  Indicate(self.dog_vector.class_labels, color=ACCENT, scale_factor=1.03),
                  run_time=phrase_run_time(self, "ten classes", 0.3))
        self._hold_to(15.4)
        self.play(Indicate(self.cat_vector.numbers, color=ACCENT, scale_factor=1.02),
                  Indicate(self.dog_vector.numbers, color=ACCENT, scale_factor=1.02),
                  run_time=phrase_run_time(self, "ten elements", 0.3))
        self._hold_to(16)
        numeric_formula = self._formula("y", "0.7", "0.3").move_to(self.formula)
        self.play(Transform(self.formula, numeric_formula), run_time=0.5)
        self._hold_to(16.8)
        self.play(Transform(self.cat_vector,
                            self.cat_vector.copy().set_values(0.7 * CAT_ONE_HOT)),
                  Transform(self.label_names[0],
                            MathTex(r"0.7 y_i", font_size=27, color=CAT)
                            .move_to(self.label_names[0])), run_time=0.8)
        self.play(Indicate(self.formula[2], color=CAT),
                  Indicate(self.cat_vector.numbers[CAT_INDEX], color=CAT), run_time=0.35)
        self._hold_to(18.0)
        self.play(Transform(self.dog_vector,
                            self.dog_vector.copy().set_values(0.3 * DOG_ONE_HOT)),
                  Transform(self.label_names[1],
                            MathTex(r"0.3 y_j", font_size=27, color=DOG)
                            .move_to(self.label_names[1])), run_time=0.8)
        self.play(Indicate(self.formula[5], color=DOG),
                  Indicate(self.dog_vector.numbers[DOG_INDEX], color=DOG), run_time=0.35)
        self.result_vector = LabelVector(interpolate_labels(0.7), width=8.0, font_size=22)
        self.result_vector.move_to([0, -2.0, 0])
        zero_numbers = VGroup(*[
            number for index, number in enumerate(self.result_vector.numbers)
            if index not in (CAT_INDEX, DOG_INDEX)
        ])
        self.play(Create(self.result_vector.cells),
                  FadeIn(self.result_vector.class_labels), FadeIn(zero_numbers),
                  TransformFromCopy(self.cat_vector.numbers[CAT_INDEX],
                                    self.result_vector.numbers[CAT_INDEX]),
                  TransformFromCopy(self.dog_vector.numbers[DOG_INDEX],
                                    self.result_vector.numbers[DOG_INDEX]), run_time=1.2)
        self.add(self.result_vector)
        self._hold_to(23)

    def _show_soft_target(self):
        self.chart = SoftLabelChart(self.diagram.weight, width=5.2, height=2.15)
        self.chart.move_to([3.2, 0.0, 0])
        self.slider = LambdaSlider(self.diagram.weight, width=3.8)
        self.slider.move_to([-3.45, -1.65, 0])
        self.sync_note = label("Same lambda for image and target", 22, ACCENT)
        self.sync_note.move_to([0, -2.85, 0])
        image_target = self.diagram.result.copy().scale(1.45)
        image_target.shift(np.array([-3.45, 0.65, 0]) - image_target[0].get_center())
        # DecimalNumber rebuilds its glyphs on update. Morph to a frozen copy,
        # then install the live chart so glyph updates cannot break alignment.
        chart_target = self.chart.copy().clear_updaters(recursive=True)
        self.play(FadeOut(self.cat_vector), FadeOut(self.dog_vector),
                  FadeOut(self.label_names), FadeOut(self.diagram.cat),
                  FadeOut(self.diagram.dog), FadeOut(self.diagram.input_arrows),
                  Transform(self.headline, label("A soft training target", 30)
                            .move_to(self.headline)),
                  self.formula.animate.scale(0.82).move_to([0, 2.12, 0]),
                  self.diagram.result.animate.scale(1.45).move_to(image_target),
                  self.output_name.animate.move_to([-3.45, -0.55, 0]),
                  ReplacementTransform(self.result_vector, chart_target), run_time=2.3)
        self.remove(chart_target)
        self.add(self.chart)
        self.play(Indicate(self.chart.bars[CAT_INDEX], color=CAT),
                  Indicate(self.chart.bars[DOG_INDEX], color=DOG), run_time=0.8)
        self._hold_to(30)

    def _synchronize_lambda(self):
        self.play(FadeIn(self.slider), FadeIn(self.sync_note),
                  Transform(self.formula,
                            self._formula("y", r"\lambda", r"(1-\lambda)")
                            .scale(0.82).move_to(self.formula)), run_time=0.7)
        # A single tracker drives the actual RGB pixels, the chart and the slider.
        self.play(self.diagram.weight.animate.set_value(1), run_time=1.2, rate_func=linear)
        self._hold_to(32.5)
        self.play(self.diagram.weight.animate.set_value(0), run_time=2.7, rate_func=linear)
        self._hold_to(35.8)
        self.play(self.diagram.weight.animate.set_value(0.5), run_time=1.1, rate_func=linear)
        self._hold_to(37.7)
        self.play(self.diagram.weight.animate.set_value(0.7), run_time=1.0, rate_func=linear)
        self._hold_to(40)

    def _train_model(self):
        self.chart.clear_updaters(recursive=True)
        self.slider.clear_updaters(recursive=True)
        self.network, self.layers, _ = neural_network()
        self.network.move_to([-2.40, 0.65, 0])
        self.prediction = MathTex(r"f(\tilde{x})", font_size=31, color=FOREGROUND).move_to([0.2, 0.65, 0])
        self.prediction_title = label("Prediction", 20, MUTED).move_to([0.2, 1.35, 0])
        loss_box = RoundedRectangle(
            width=1.80, height=1.0, corner_radius=0.13,
            stroke_color=ERROR_COLOR, fill_color=PANEL, fill_opacity=1,
        ).move_to([4.6, 0.65, 0])
        self.loss = VGroup(loss_box, label("Loss", 29, ERROR_COLOR).move_to(loss_box))
        self.target = LabelVector(interpolate_labels(0.7), width=5.2, font_size=19)
        self.target.move_to([1.8, -1.45, 0])
        self.target_title = MathTex(r"\text{Target }\tilde{y}", font_size=26, color=MIXED)
        self.target_title.move_to([1.8, -0.75, 0])
        image_target = self.diagram.result.copy().scale(0.78)
        image_target.shift(np.array([-5.25, 0.65, 0]) - image_target[0].get_center())
        self.training_arrows = VGroup(
            Arrow(image_target[0].get_right(), self.network.get_left(),
                  buff=0.18, color=MIXED, stroke_width=2.2),
            Arrow(self.network.get_right(), self.prediction.get_left(),
                  buff=0.15, color=MUTED, stroke_width=2.2),
            Arrow(self.prediction.get_right(), loss_box.get_left(),
                  buff=0.18, color=MUTED, stroke_width=2.2),
            Arrow(self.target.get_right(), loss_box.get_bottom(),
                  buff=0.18, color=MIXED, stroke_width=2.2),
        )
        self.same_architecture = label("Same architecture", 22, ACCENT)
        self.same_architecture.move_to([-2.4, -0.5, 0])
        self.play(FadeOut(self.chart), FadeOut(self.slider), FadeOut(self.sync_note),
                  Transform(self.headline, label("Train on the new input–target pair", 28)
                            .move_to(self.headline)),
                  self.diagram.result.animate.scale(0.78).move_to(image_target),
                  self.output_name.animate.move_to([-5.25, -0.35, 0]),
                  FadeIn(self.network), FadeIn(self.prediction),
                  FadeIn(self.prediction_title), FadeIn(self.loss),
                  FadeIn(self.target), FadeIn(self.target_title),
                  Create(self.training_arrows), run_time=1.6)
        self.play(*(Indicate(layer, color=ACCENT, scale_factor=1.06)
                    for layer in self.layers), run_time=1.2)
        self._hold_to(43.52)
        self.play(FadeIn(self.same_architecture),
                  Indicate(self.network, color=ACCENT, scale_factor=1.04), run_time=0.8)
        self._hold_to(47)

    def _transition(self):
        training = VGroup(
            self.network, self.prediction, self.prediction_title, self.loss,
            self.target, self.target_title, self.training_arrows, self.same_architecture,
        )
        source_targets = []
        for card, x in ((self.diagram.cat, -4.05), (self.diagram.dog, 4.05)):
            card.set_opacity(1)
            card.shift(np.array([x, 0.7, 0]) - card[0].get_center())
            source_targets.append(card)
        image_target = self.diagram.result.copy()
        image_target.shift(np.array([0, 0.7, 0]) - image_target[0].get_center())
        self.slider = LambdaSlider(self.diagram.weight, width=4.1)
        self.slider.move_to([0, -1.8, 0])
        self.question = label("Why lambda = 0.7?", 28, ACCENT).move_to([0, -0.75, 0])
        self.play(FadeOut(training), FadeOut(self.headline),
                  FadeIn(source_targets[0]), FadeIn(source_targets[1]),
                  self.diagram.result.animate.move_to(image_target),
                  self.output_name.animate.move_to([0, -0.21, 0]),
                  self.formula.animate.move_to([0, 2.82, 0]),
                  FadeIn(self.slider), FadeIn(self.question), run_time=0.65)
        self._hold_to(48.5)
        self._hold_to(50)

    def _random_sampling(self):
        self.beta_formula = MathTex(
            r"\lambda", r"\sim\operatorname{Beta}(", r"\alpha", ",",
            r"\alpha", ")", font_size=38, color=FOREGROUND,
        ).move_to(self.formula)
        self.beta_formula[0].set_color(CAT)
        self.alpha_badge = MathTex(r"\alpha = 1", font_size=27, color=ACCENT)
        self.alpha_badge.move_to([0, 2.05, 0])
        self.beat_title = label("Random Sampling", 28, ACCENT).move_to(self.question)
        self.sample_trail = VGroup().set_z_index(2)
        self.slider.knob.set_z_index(4)
        self.play(FadeOut(self.question),
                  ReplacementTransform(self.formula, self.beta_formula),
                  FadeIn(self.beat_title), FadeIn(self.alpha_badge), run_time=0.55)
        self.add(self.sample_trail)
        self._hold_to(52)
        self._sample_until(1.0, 56)

    def _sample_until(self, alpha, nominal_deadline):
        """Draw in RNG order; share every ratio across pixels, number and knob.

        Allocate whole frames from the actual recording so both render presets
        finish exactly at the next spoken phrase. Dots record draws, never the
        positions traversed while moving between them.
        """
        weights = np.random.default_rng(self.SAMPLE_SEED).beta(
            alpha, alpha, size=self.SAMPLE_COUNT,
        )
        fps = config.frame_rate
        start_frame = round(self.time * fps)
        end_frame = round((self._narration_origin + self.narration_time(nominal_deadline)) * fps)
        if end_frame - start_frame < 2 * len(weights):
            raise ValueError("The recorded sampling beat needs at least two frames per draw")
        boundaries = np.rint(np.linspace(start_frame, end_frame, len(weights) + 1)).astype(int)
        for weight, start, end in zip(weights, boundaries, boundaries[1:]):
            motion_frames = max(1, min(3, (end - start) // 2))
            self.play_speech(self.diagram.weight.animate.set_value(float(weight)),
                             run_time=motion_frames / fps, rate_func=linear)
            dot = Dot(self.slider.track.point_from_proportion(float(weight)),
                      radius=0.055, color=CAT, fill_opacity=0.28,
                      stroke_width=0).set_z_index(2)
            self.sample_trail.add(dot)
            deadline = self.nominal_time(end / fps - self._narration_origin)
            self._hold_to(deadline)
        self._hold_to(nominal_deadline)

    def _change_alpha(self, alpha):
        # Clear history before the next distribution contributes any samples.
        self.play_speech(
            FadeOut(self.sample_trail),
            Transform(self.alpha_badge,
                      MathTex(rf"\alpha = {alpha:g}", font_size=27, color=ACCENT)
                      .move_to(self.alpha_badge)), run_time=0.25,
        )
        self.sample_trail = VGroup().set_z_index(2)
        self.add(self.sample_trail)

    def _control_strength(self):
        self.play_speech(
            Transform(self.beat_title,
                      label("Controlling Mixup Strength", 28, ACCENT)
                      .move_to(self.beat_title)),
            self.beta_formula[2].animate.set_color(ACCENT),
            self.beta_formula[4].animate.set_color(ACCENT), run_time=0.4,
        )
        self._change_alpha(0.2)
        self._sample_until(0.2, 58)
        self._change_alpha(8)
        self._sample_until(8, 63)

    def _handoff_to_regularization(self):
        self.handoff_points, self.handoff_names = regularization_handoff()
        # The original images collapse to the two observed samples. No mixed
        # points are created here; Scene 07 introduces intermediate targets.
        self.play_speech(
            FadeOut(self.beta_formula), FadeOut(self.alpha_badge),
            FadeOut(self.beat_title), FadeOut(self.slider),
            FadeOut(self.sample_trail), FadeOut(self.diagram.result),
            FadeOut(self.output_name), FadeOut(self.source),
            *(card.animate.scale(0.12, about_point=card[0].get_center()).shift(
                point.get_center() - card[0].get_center())
              for card, point in zip((self.diagram.cat, self.diagram.dog), self.handoff_points)),
            run_time=0.65,
        )
        next_header = label("08 / 5.1   REGULARIZATION MECHANISM", 20)
        next_header.to_corner(UP + LEFT, buff=0.45)
        self.play_speech(
            FadeOut(self.diagram.cat, scale=0.1), FadeOut(self.diagram.dog, scale=0.1),
            FadeIn(self.handoff_points), FadeIn(self.handoff_names),
            Transform(self.header, next_header), run_time=0.45,
        )
        self._hold_to(65)
