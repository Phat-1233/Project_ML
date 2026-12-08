"""Scene 08 / 4.2 — Compare predictions along the same interpolation path."""

import numpy as np

from manim import (
    Arrow, Create, FadeIn, FadeOut, Indicate, LEFT, RIGHT, SurroundingRectangle,
    Transform, UP, ValueTracker, VGroup, linear,
)

from mixup_visuals.components import neural_network
from mixup_visuals.mixup_intro import pulse_card
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.prediction_behavior import (
    METHODS, PairedPredictionInputs, PredictionChart, load_predictions,
)
from mixup_visuals.regularization import MIXUP
from mixup_visuals.theme import BACKGROUND, ERM, MUTED, label


class Scene08PredictionBehavior(NarratedScene):
    """Identical pixels and architectures, with recorded trained-model outputs.

    One Cat weight drives both images and both probability charts. This one
    selected pair shows no unrelated argmax; local and global variation differ.
    Rendering only reads exported arrays; no inference or training is performed.
    """

    NOMINAL_TIMES = (0, 4, 9, 12.2, 17.8, 22, 29.2, 32, 39, 44, 45)

    def construct(self):
        narration = self.prepare_narration(8)
        # English phrase onsets drive individual visual beats; the final
        # boundary is the allocated video timeline, independent of audio length.
        if narration.audio_path:
            actual_times = (
                0,
                self.phrase_time('Consider two neural networks'),  # storyboard 4s
                self.phrase_time('As we move'),  # storyboard 9s
                self.phrase_time('to one in class B'),  # storyboard 12.2s
                self.phrase_time('even predicting a class'),  # storyboard 17.8s
                self.phrase_time('In contrast'),  # storyboard 22s
                self.phrase_time('more smoothly'),  # storyboard 29.2s
                self.phrase_time('As a result'),  # storyboard 32s
                self.phrase_time('In other words'),  # storyboard 39s
                self.phrase_time('more consistently'),  # storyboard 44s
                self.video_duration,
            )
        else:
            actual_times = (*self.NOMINAL_TIMES[:-1], self.video_duration)
        self.configure_timeline(self.NOMINAL_TIMES, actual_times)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self._add_chrome()
        self._introduce_comparison()
        self._show_same_architecture()
        self._show_erm_behavior()
        self._show_mixup_behavior()
        self._compare_small_changes()
        self._summarize_and_transition()

    def _add_chrome(self):
        header = label("4.2   PREDICTION BEHAVIOR", 20)
        header.to_corner(UP + LEFT, buff=0.45)
        source = label("CIFAR-10 · Krizhevsky, 2009", 13, MUTED)
        source.move_to([0, -2.9, 0])
        self.original_source = source
        self.add(header, source)

        self.predictions = load_predictions()
        self.replay_weights = self.predictions.replay_weights
        self.prediction_source = label(
            "Source: Our CIFAR-10 reproduction — selected interpolation example.", 12, MUTED,
        ).move_to([0, -2.91, 0])
        self.source_details = label(self.predictions.source_details, 11, MUTED)
        self.source_details.move_to([0, -3.10, 0])
        self.data_source = VGroup(self.prediction_source, self.source_details)

        self.weight = ValueTracker(1)
        self.add(self.weight)
        self.input_view = PairedPredictionInputs(
            self.weight, self.predictions.cat_pixels, self.predictions.dog_pixels,
        )
        self.method_titles = VGroup(
            label("ERM", 22, ERM).move_to([-3.45, 1.95, 0]),
            label("Mixup", 22, MIXUP).move_to([3.45, 1.95, 0]),
        )
        template, _, _ = neural_network()
        template.scale(0.46)
        self.networks = VGroup(*[
            template.copy().move_to([x, 1.25, 0]) for x in (-2.5, 4.4)
        ])
        self.connections = VGroup(*[
            Arrow(frame.get_right(), network.get_left(), buff=0.15,
                  color=MUTED, stroke_width=1.8,
                  max_tip_length_to_length_ratio=0.14)
            for frame, network in zip(self.input_view.frames, self.networks)
        ])
        self.architecture = label("Same architecture", 16, MUTED)
        self.architecture.move_to([0, 1.25, 0])

        self.charts = {}
        for kind, x in zip(METHODS, (-3.45, 3.45)):
            chart = PredictionChart(center_x=x, probabilities=self.predictions.probabilities(kind, 1))
            chart.add_updater(
                lambda current, method=kind: current.set_probabilities(
                    self.predictions.probabilities(method, self.weight.get_value())
                ).set_measured(bool(self.predictions.is_measured(self.weight.get_value())))
            )
            self.charts[kind] = chart
        self.erm_status = label("Sharper local transition", 16, ERM).move_to([-3.45, -2.25, 0])
        self.mixup_status = label("Smaller peak step on this pair", 16, MIXUP).move_to([3.45, -2.25, 0])
        # The preserved narration describes a possibility, absent on this pair.
        self.no_unrelated_note = label(
            "No unrelated prediction observed for this pair.", 16, MUTED,
        ).move_to([0, -2.25, 0])

    def _introduce_comparison(self):
        self.play(FadeIn(self.method_titles), FadeIn(self.input_view.sources),
                  FadeIn(self.input_view.control), FadeIn(self.input_view.outputs),
                  FadeIn(self.input_view.input_note), FadeOut(self.original_source),
                  FadeIn(self.data_source), run_time=0.9)
        self.play(Create(self.networks), Create(self.connections),
                  FadeIn(self.architecture), run_time=0.8)
        self._hold_to(4)

    def _show_same_architecture(self):
        self.play(Indicate(self.networks, color=MUTED, scale_factor=1.06),
                  pulse_card(self.input_view.outputs),
                  run_time=0.8)
        self.play(*[FadeIn(chart) for chart in self.charts.values()], run_time=0.9)
        self._hold_to(9)

    def _show_erm_behavior(self):
        self.play(self.weight.animate.set_value(0.75), run_time=2.6, rate_func=linear)
        self._hold_to(12.2)
        self.play(self.weight.animate.set_value(self.replay_weights[1]), FadeIn(self.erm_status),
                  run_time=3.0, rate_func=linear)
        self._hold_to(17.8)
        # The actual winning bar is Cat here; do not manufacture an unrelated
        # class for the preserved "even predicting a class" narration phrase.
        winner = int(self.predictions.probabilities("erm", self.weight.get_value()).argmax())
        self.prediction_focus = SurroundingRectangle(
            self.charts["erm"].bars[winner], color=ERM,
            buff=0.08, stroke_width=2,
        ).set_z_index(7)
        self.play(Create(self.prediction_focus), FadeOut(self.erm_status),
                  FadeIn(self.no_unrelated_note), run_time=0.7)
        self._hold_to(22)

    def _show_mixup_behavior(self):
        chart = self.charts["mixup"]
        winner = int(self.predictions.probabilities("mixup", self.weight.get_value()).argmax())
        focus = SurroundingRectangle(chart.bars[winner], color=MIXUP,
                                     buff=0.06, stroke_width=1.4).set_z_index(7)
        self.play(FadeOut(self.prediction_focus), FadeOut(self.no_unrelated_note),
                  Create(focus), FadeIn(self.mixup_status), FadeIn(self.erm_status), run_time=0.6)
        self.play(FadeOut(focus), run_time=0.25)
        self.play(self.weight.animate.set_value(0.25), run_time=2.8, rate_func=linear)
        self.play(self.weight.animate.set_value(0), run_time=2.8, rate_func=linear)
        self._hold_to(29.2)
        # Reposition before the next narration paragraph; the following sweep
        # compares the same small input change rather than the full Cat/Dog path.
        self.play(self.weight.animate.set_value(self.replay_weights[0]),
                  Transform(self.input_view.input_note,
                            label("Replay the measured ERM peak step", 16, MUTED)
                            .move_to(self.input_view.input_note)),
                  run_time=0.7, rate_func=linear)
        self._hold_to(32)

    def _compare_small_changes(self):
        upper, lower = self.replay_weights
        delta = upper - lower
        changes = {kind: float(np.abs(np.diff(
            self.predictions.probabilities(kind, [upper, lower]), axis=0)).sum())
                   for kind in METHODS}
        self.play(Transform(self.input_view.input_note,
                            label(f"Same Δλ = {delta:.2f} · recorded endpoints", 16, MUTED)
                            .move_to(self.input_view.input_note)),
                  Transform(self.erm_status, label(f"Local ΔL1 = {changes['erm']:.4f}", 16, ERM)
                            .move_to(self.erm_status)),
                  Transform(self.mixup_status, label(f"Local ΔL1 = {changes['mixup']:.4f}", 16, MIXUP)
                            .move_to(self.mixup_status)), run_time=0.4)
        for target in (lower, upper, lower, upper):
            self.play(self.weight.animate.set_value(target), run_time=1.2, rate_func=linear)
        self._hold_to(39)

    def _summarize_and_transition(self):
        self.takeaway = label("Smaller peak step; higher total variation", 27, MIXUP)
        self.takeaway.move_to([0, 2.65, 0])
        ptv = {kind: self.predictions.metrics(kind)["prediction_total_variation_l1"] for kind in METHODS}
        self.variation_note = label(
            f"PTV (L1), full path: ERM {ptv['erm']:.4f} · Mixup {ptv['mixup']:.4f}", 17, MUTED,
        ).move_to([0, 3.05, 0])
        self.scope_note = label(
            "Selected Cat–Dog pair; no dataset-wide conclusion", 17, MUTED,
        ).move_to([0, 2.28, 0])
        # Freeze dynamic families before removing them, preserving every fade.
        self.input_view.control.clear_updaters(recursive=True)
        self.play(FadeOut(self.input_view.sources), FadeOut(self.input_view.control),
                  FadeOut(self.input_view.input_note), FadeIn(self.takeaway),
                  FadeIn(self.variation_note), FadeIn(self.scope_note),
                  Indicate(self.method_titles[1], color=MIXUP, scale_factor=1.06),
                  run_time=0.85)
        self._hold_to(44)
        self.input_view.outputs.clear_updaters(recursive=True)
        for chart in self.charts.values():
            chart.clear_updaters(recursive=True)
        self.play(
            FadeOut(self.input_view.outputs), FadeOut(self.networks),
            FadeOut(self.connections), FadeOut(self.architecture),
            *[FadeOut(chart) for chart in self.charts.values()],
            FadeOut(self.erm_status), FadeOut(self.mixup_status), FadeOut(self.takeaway),
            FadeOut(self.variation_note), FadeOut(self.scope_note),
            FadeOut(self.data_source), FadeIn(self.original_source),
            self.method_titles[0].animate.move_to([-3.45, 2, 0]),
            self.method_titles[1].animate.move_to([3.45, 2, 0]), run_time=0.65,
        )
        self._hold_to(45)
