"""Scene 09 / 4.3 — Toy intuition, measured generalization errors and objectives."""

from manim import (
    Arrow, Circle, Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, MathTex, RIGHT,
    RoundedRectangle, SurroundingRectangle, Transform, TransformFromCopy,
    UP, VGroup, Write, config,
)

from mixup_visuals.generalization_visuals import (
    GeneralizationErrorChart, ToyDecisionPanel, observation_legend,
)
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.regularization import MIXUP
from mixup_visuals.theme import (
    ACCENT, BACKGROUND, ERM, ERROR_COLOR, FOREGROUND, MUTED, PANEL, label,
)


class Scene09Generalization(NarratedScene):
    """Toy boundaries, measured CIFAR-10 errors and possible underfitting.

    Analytic boundaries are illustrative. The separate error chart uses full
    original train/test inference on the same final checkpoints as Scene 08.
    """

    FINAL_HOLD_SECONDS = 0.5
    NOMINAL_TIMES = (0, 6, 10.5, 13, 18, 23, 30, 32, 33, 33.5)

    def construct(self):
        narration = self.prepare_narration(9)
        # English phrase onsets drive individual visual beats; the final
        # boundary is the allocated video timeline, independent of audio length.
        if narration.audio_path:
            actual_times = (
                0,
                self.phrase_time('By encouraging simpler'),  # storyboard 6s
                self.phrase_time('limit overfitting'),  # storyboard 10.5s
                self.phrase_time('Unlike L1 or L2'),  # storyboard 13s
                self.phrase_time('Instead, it regularizes'),  # storyboard 18s
                self.phrase_time('However, if the mixing'),  # storyboard 23s
                self.phrase_time('This gives us an intuition'),  # storyboard 30s
                self.phrase_time('But do these benefits'),  # storyboard 32s
                self.phrase_span('show up in experiments')[1],
                self.video_duration,
            )
        else:
            actual_times = (*self.NOMINAL_TIMES[:-2],
                            self.video_duration - self.FINAL_HOLD_SECONDS,
                            self.video_duration)
        self.configure_timeline(self.NOMINAL_TIMES, actual_times)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self._add_chrome()
        self._show_training_fit()
        self._compare_generalization()
        self._contrast_weight_penalty()
        self._show_mixup_objective()
        self._show_underfitting()
        self._prepare_experiments()
        self._transition_to_evidence()
        self._hold_final_frame()

    def _add_chrome(self):
        header = label("4.3   FROM REGULARIZATION TO GENERALIZATION", 20)
        header.to_corner(UP + LEFT, buff=0.45)
        self.method_titles = VGroup(
            label("ERM", 27, ERM).move_to([-3.45, 1.38, 0]),
            label("Mixup", 27, MIXUP).move_to([3.45, 1.38, 0]),
        )
        self.headline = label("What does stability mean for generalization?", 29)
        self.headline.move_to([0, 2.55, 0])
        self.toy_note = label("Toy example · illustrative data, not benchmark results", 15, MUTED)
        self.toy_note.move_to([0, -3.0, 0])
        self.legend = observation_legend().shift(DOWN * 0.6)
        self.left = ToyDecisionPanel("erm", center_x=-3.45, width=5.3, height=2.65)
        self.right = ToyDecisionPanel("mixup", center_x=3.45, width=5.3, height=2.65)
        # Resize the plotting area, keeping the text and markers readable.
        # Move the owning group once so points, crosses and axes stay aligned.
        for panel in (self.left, self.right):
            panel.all.shift(DOWN * 0.35)
            panel.train_count.set_y(-2.1)
            panel.test_count.set_y(-2.65)
        self.scatter = VGroup(self.left.all, self.right.all)
        self.add(header, self.method_titles)

    def _show_training_fit(self):
        self.play(FadeIn(self.headline), FadeIn(self.toy_note), FadeIn(self.legend),
                  FadeIn(self.left.base), FadeIn(self.right.base), run_time=0.7)
        self.play(Create(self.left.boundary), Create(self.right.boundary),
                  FadeIn(self.left.training_points), FadeIn(self.right.training_points),
                  FadeIn(self.left.train_count), FadeIn(self.right.train_count), run_time=1.2)
        halos = VGroup(*[
            Circle(radius=0.13, color=ACCENT, stroke_width=1.2)
            .move_to(point).set_z_index(7)
            for panel in (self.left, self.right) for point in panel.training_points
        ])
        self.play(Create(halos), run_time=0.5)
        self.play(FadeOut(halos), run_time=0.4)
        self._hold_to(6)

    def _compare_generalization(self):
        self.play(FadeIn(self.left.test_points), FadeIn(self.right.test_points), run_time=0.8)
        self.play(Create(self.left.test_errors), Create(self.right.test_errors),
                  FadeIn(self.left.test_count), FadeIn(self.right.test_count), run_time=0.7)
        self._hold_to(10.5)
        self.error_chart = GeneralizationErrorChart(height=2.3)
        # Fade between the toy illustration and measured data. Turning toy
        # points into these bars would falsely imply they supplied the counts.
        self.play(FadeOut(self.scatter), FadeOut(self.legend),
                  FadeOut(self.toy_note), FadeIn(self.error_chart.base),
                  FadeIn(self.error_chart.bar_group),
                  Transform(self.headline, label("Training Error, Test Error & Generalization Gap", 27)
                            .move_to(self.headline)), run_time=0.7)
        self.play(FadeIn(self.error_chart.values), FadeIn(self.error_chart.counts),
                  Create(self.error_chart.gaps), run_time=0.7)
        self.add(self.error_chart.all)
        self._hold_to(13)

    def _make_objective_cards(self):
        frames = VGroup(*[
            RoundedRectangle(width=6.1, height=4.5, corner_radius=0.12,
                             stroke_color=color, stroke_width=1.3,
                             fill_color=PANEL, fill_opacity=0.7)
            .move_to([x, 0.2, 0]).set_z_index(-1)
            for x, color in ((-3.45, MUTED), (3.45, MIXUP))
        ])
        self.card_titles = VGroup(
            label("L1 / L2", 29).move_to([-3.45, 1.92, 0]),
            label("Mixup", 29, MIXUP).move_to([3.45, 1.92, 0]),
        )
        self.card_shells = VGroup(frames, self.card_titles)
        self.weight_objective = MathTex(
            r"J(\theta)", "=", r"R_{\mathrm{emp}}(\theta)", "+", r"\gamma\Omega(\theta)",
            font_size=31, color=FOREGROUND,
        )
        self.weight_objective[4].set_color(ACCENT)
        if self.weight_objective.width > 5.45:
            self.weight_objective.scale_to_fit_width(5.45)
        self.weight_objective.move_to([-3.45, 0.85, 0])
        self.norms = MathTex(
            r"\Omega(\theta)=\|\theta\|_1\quad\mathrm{or}\quad\|\theta\|_2^2", font_size=27,
            color=FOREGROUND,
        ).move_to([-3.45, -0.2, 0])
        self.weight_notes = VGroup(
            label("Penalty on regularized weights", 21, ACCENT).move_to([-3.45, -1.1, 0]),
            label("γ: penalty coefficient", 18, MUTED).move_to([-3.45, -1.62, 0]),
        )
        self.no_penalty = label("No explicit weight penalty", 24, MIXUP)
        self.no_penalty.move_to([3.45, 0.6, 0])
        self.mixup_objective = MathTex(
            r"R_{\mathrm{mix}}(\theta)=", r"\mathbb{E}_{i,j,\lambda}",
            r"[\ell(f_\theta(", r"\tilde{x}", r"),", r"\tilde{y}", r")]", font_size=28,
            color=FOREGROUND,
        )
        for index in (3, 5):
            self.mixup_objective[index].set_color(MIXUP)
        if self.mixup_objective.width > 5.45:
            self.mixup_objective.scale_to_fit_width(5.45)
        self.mixup_objective.move_to([3.45, 0.85, 0])
        self.training_pair = MathTex(r"(\tilde{x},\tilde{y})", font_size=36, color=MIXUP)
        self.training_pair.move_to([3.45, -0.2, 0])
        self.pair_arrow = Arrow([3.45, 0.1, 0], [3.45, 0.5, 0], buff=0.03,
                                color=MIXUP, stroke_width=2,
                                max_tip_length_to_length_ratio=0.24)
        self.mixup_notes = VGroup(
            label("Change training data and labels", 21, MIXUP).move_to([3.45, -1.1, 0]),
            label("Expectation over sample pairs and λ", 17, MUTED)
            .move_to([3.45, -1.62, 0]),
        )
        self.penalty_box = SurroundingRectangle(self.weight_objective[4], color=ACCENT,
                                                buff=0.1, stroke_width=1.8)
        # The temporary 'no penalty' text disappears before this full group is
        # removed; excluding it prevents a later fade from adding it back.
        self.cards_all = VGroup(
            self.card_shells, self.weight_objective, self.norms, self.weight_notes,
            self.penalty_box, self.mixup_objective, self.training_pair,
            self.pair_arrow, self.mixup_notes,
        )
        VGroup(self.cards_all, self.no_penalty).shift(DOWN * 0.6)
        self.weight_notes[1].shift(DOWN * 0.13)
        self.mixup_notes[1].shift(DOWN * 0.13)

    def _contrast_weight_penalty(self):
        self._make_objective_cards()
        self.play(FadeOut(self.error_chart.all),
                  FadeOut(self.method_titles),
                  Transform(self.headline, label("Two routes to regularization", 29)
                            .move_to(self.headline)),
                  FadeIn(self.card_shells), Write(self.weight_objective),
                  FadeIn(self.norms), FadeIn(self.weight_notes), FadeIn(self.no_penalty),
                  run_time=0.8)
        self.play(Create(self.penalty_box), run_time=0.6)
        self._hold_to(18)

    def _show_mixup_objective(self):
        self.play(FadeOut(self.no_penalty), Write(self.mixup_objective),
                  FadeIn(self.mixup_notes), run_time=1)
        self.play(FadeIn(self.training_pair), Create(self.pair_arrow),
                  Indicate(VGroup(self.mixup_objective[3], self.mixup_objective[5]),
                           color=MIXUP, scale_factor=1.08), run_time=0.7)
        self._hold_to(23)

    def _show_underfitting(self):
        self.underfit = ToyDecisionPanel("underfit", width=7.8, height=2.4)
        self.underfit.all.shift(DOWN * 0.6)
        self.underfit.train_count.set_y(-2.43)
        self.underfit_display = VGroup(
            self.underfit.base, self.underfit.boundary, self.underfit.training_points,
            self.underfit.training_errors, self.underfit.train_count,
        )
        self.possible_note = label("Too strong interpolation (possible)", 22, ERROR_COLOR)
        self.possible_note.move_to([0, 1.97, 0])
        self.mixup_summary = VGroup(
            label("Mixup", 21, MIXUP), self.mixup_objective.copy().scale(0.64),
        ).arrange(RIGHT, buff=0.2).move_to([0, 1.32, 0])
        self.play(
            FadeOut(self.cards_all),
            TransformFromCopy(self.card_titles[1], self.mixup_summary[0]),
            TransformFromCopy(self.mixup_objective, self.mixup_summary[1]),
            Transform(self.headline, label("Underfitting", 33, ERROR_COLOR).move_to(self.headline)),
            FadeIn(self.possible_note), FadeIn(self.toy_note), FadeIn(self.underfit.base),
            FadeIn(self.underfit.training_points), run_time=0.8,
        )
        self.add(self.mixup_summary)
        self.play(Create(self.underfit.boundary), run_time=0.7)
        self.play(Create(self.underfit.training_errors), FadeIn(self.underfit.train_count),
                  run_time=0.6)
        self._hold_to(30)

    def _prepare_experiments(self):
        cells = VGroup(*[
            RoundedRectangle(width=2.45, height=0.65, corner_radius=0.1,
                             stroke_color=color, stroke_width=1.8,
                             fill_color=color, fill_opacity=0.15)
            .move_to([x, 0, 0])
            for x, color in ((-1.9, ERM), (1.9, MIXUP))
        ])
        names = VGroup(
            label("ERM", 26, ERM).move_to(cells[0]),
            label("Mixup", 26, MIXUP).move_to(cells[1]),
        ).set_z_index(2)
        self.handoff_legend = VGroup(cells, names)
        # Only the bar shapes return as legend cells. All counts, settings,
        # percentages and gap labels stay removed before the multi-seed Scene 10.
        self.play(
            FadeOut(self.underfit_display), FadeOut(self.possible_note),
            FadeOut(self.mixup_summary), FadeOut(self.toy_note),
            Transform(self.headline, label("From intuition to evidence", 30)
                      .move_to(self.headline)),
            TransformFromCopy(self.error_chart.bars["erm"]["test"], cells[0]),
            TransformFromCopy(self.error_chart.bars["mixup"]["test"], cells[1]),
            FadeIn(names), run_time=0.8,
        )
        self.add(self.handoff_legend)
        self._hold_to(32)

    def _transition_to_evidence(self):
        self.evidence_question = label("Do these benefits appear in experiments?", 29, ACCENT)
        self.evidence_question.move_to([0, -1.25, 0])
        self.play(FadeIn(self.evidence_question), run_time=0.8)
        self._hold_to(33)  # End of the final spoken word, "experiments?".

    def _hold_final_frame(self):
        frames = (round((self._narration_origin + self.video_duration) * config.frame_rate)
                  - round(self.time * config.frame_rate))
        # Keep the question and ERM/Mixup legend after speech until the cut.
        self.wait(frames / config.frame_rate + 1e-8, frozen_frame=True)
