"""Scene 02 / 1.2 — Limits of ERM, synchronized to final English speech."""

from manim import (
    BOLD, Create, DOWN, Ellipse, FadeIn, FadeOut, Group, Indicate, LaggedStart, LEFT, Line, NORMAL,
    ReplacementTransform, RIGHT, Succession, Text, Transform, TransformFromCopy, UP, ValueTracker,
    VGroup, VMobject, Write, linear,
)

from mixup_visuals.components import class_point, erm_handoff_points
from mixup_visuals.decision_plot import DecisionPanel, probability_legend
from mixup_visuals.erm_models import OSCILLATING_MODEL, SMOOTH_MODEL
from mixup_visuals.english_sync import configure_english_timeline, hold_phrase
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import (
    ACCENT, BACKGROUND, CAT, DOG, ERM, FONT, FOREGROUND, GRID_COLOR, MUTED, TEXT,
)


class Scene02ERMLimits(NarratedScene):
    """Identical training predictions leave the unobserved region unconstrained."""

    NOMINAL_TIMES = (0, 7, 15, 22, 27, 32, 40, 45)
    TEXT_SCALE = 0.82
    CAPTION_FONT_SIZE = 18
    PANEL_WIDTH = 4.95
    PANEL_HEIGHT = 2.95
    PANEL_Y = -0.30

    def _label(self, text, size=24, color=FOREGROUND, *, bold=False):
        return Text(text, font=FONT, font_size=size * self.TEXT_SCALE, color=color,
                    weight=BOLD if bold else NORMAL)

    def _panel(self, model, x, title):
        return DecisionPanel(model, [x, self.PANEL_Y, 0], title,
                             width=self.PANEL_WIDTH, height=self.PANEL_HEIGHT,
                             text_scale=self.TEXT_SCALE)

    def construct(self):
        narration = self.prepare_narration(2)
        configure_english_timeline(self, self.NOMINAL_TIMES, (
            "A high-capacity neural network", "Consider these two models",
            "But between those points", "One changes its predictions smoothly",
            "That's because ERM", "So how can we help",
        ))
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self._add_chrome()
        self._finite_samples()
        self._compare_models()
        self._verify_training_points()
        self._unobserved_region()
        self._probe_predictions()
        self._explain_limitation()
        self._transition()

    def _add_chrome(self):
        header = self._label("1.2   LIMITATIONS OF ERM", 20)
        header.to_corner(UP + LEFT, buff=0.45)
        self.headline = self._label("Finite samples. Limited supervision.", 30)
        self.headline.move_to([0, 2.94, 0])
        self.legend = Group(
            probability_legend(text_scale=self.TEXT_SCALE).shift(DOWN * 0.10),
            VGroup(class_point(0, [0, 0, 0], 0.075), self._label("A / Cat", 19, CAT))
            .arrange(RIGHT, buff=0.14).move_to([-4.7, 2.34, 0]),
            VGroup(class_point(1, [0, 0, 0], 0.075), self._label("B / Dog", 19, DOG))
            .arrange(RIGHT, buff=0.14).move_to([4.7, 2.34, 0]),
        )
        self.boundary_key = self._label("Decision boundary: p(A | x) = 0.5", 16, MUTED)
        self.boundary_key.next_to(self.legend[0][0], DOWN, buff=0.16)
        self.seed_points = erm_handoff_points()
        self.add(header, self.seed_points)
        self.play(FadeIn(self.headline), FadeIn(self.legend), run_time=0.6)

    def _finite_samples(self):
        self.opening = self._panel(SMOOTH_MODEL, 0, "Finite training set")
        self.play(FadeIn(self.opening.base), Write(self.opening.title),
                  ReplacementTransform(self.seed_points, self.opening.points), run_time=1.7)
        self.supervision = self.opening.sample_rings()
        self.sample_note = self._label("ERM evaluates the labelled samples", 23, ERM)
        self.sample_note.next_to(self.opening.frame, DOWN, buff=0.30)
        self.play(LaggedStart(*[Create(ring) for ring in self.supervision], lag_ratio=0.06),
                  FadeIn(self.sample_note), run_time=1.5)
        self._hold_to(7)

    def _compare_models(self):
        self.left = self._panel(SMOOTH_MODEL, -3.25, "Model 1")
        self.right = self._panel(OSCILLATING_MODEL, 3.25, "Model 2")
        self.panels = (self.left, self.right)
        self.divider = Line([0, 1.30, 0], [0, -2.25, 0], color=GRID_COLOR,
                            stroke_width=1, stroke_opacity=0.25)
        self.play(FadeOut(self.supervision), FadeOut(self.sample_note),
                  ReplacementTransform(self.opening.base, self.left.base),
                  ReplacementTransform(self.opening.points, self.left.points),
                  ReplacementTransform(self.opening.title, self.left.title),
                  Transform(self.headline, self._label("Same training set. Different models.", 30)
                            .move_to(self.headline)), run_time=1.6)
        self.play(FadeIn(self.right.base), Write(self.right.title),
                  TransformFromCopy(self.left.points, self.right.points),
                  Create(self.divider), run_time=1.4)
        self.boundaries = VGroup(*[p.decision_boundary() for p in self.panels])
        self.fields = Group(*[p.probability_field() for p in self.panels])
        self.play(*[Create(boundary) for boundary in self.boundaries], run_time=1.8)
        self.play(FadeIn(self.fields), FadeIn(self.boundary_key), run_time=1.3)
        self._hold_to(15)

    def _verify_training_points(self):
        self.statuses = VGroup(*[
            self._label("Training points classified correctly", 20)
            .next_to(p.frame, DOWN, buff=0.20)
            for p in self.panels
        ])
        self.play(FadeIn(self.statuses), run_time=0.4)
        self.verification_rings = VGroup(*[p.sample_rings() for p in self.panels])
        hold_phrase(self, "Both make correct predictions", 16)
        self.play(*[
            LaggedStart(*[Indicate(point, color=ACCENT, scale_factor=1.35)
                          for point in panel.points], lag_ratio=0.12)
            for panel in self.panels
        ], run_time=2.0)
        # Check marks are geometric paths so rendering does not depend on a glyph.
        self.verification_checks = VGroup(*[
            VMobject(color=ACCENT, stroke_width=2.5).set_points_as_corners([
                point.get_center() + [0.08, 0.14, 0],
                point.get_center() + [0.13, 0.09, 0],
                point.get_center() + [0.23, 0.22, 0],
            ]).set_z_index(8)
            for panel in self.panels for point in panel.points
        ])
        self.play(*[Create(group) for group in self.verification_rings],
                  LaggedStart(*[Create(check) for check in self.verification_checks], lag_ratio=0.03),
                  run_time=1.6)
        # Keep the confirmation visible through the complete spoken sentence.
        self._hold_to(22)

    def _unobserved_region(self):
        self.gaps = VGroup(*[p.empty_region() for p in self.panels])
        self.paths = VGroup(*[p.probe_path() for p in self.panels])
        self.progress = ValueTracker(0)
        self.probes = VGroup(*[p.probe(self.progress) for p in self.panels])
        self.readouts = VGroup(*[p.probability_readout(self.progress) for p in self.panels])
        self.play(Transform(self.headline, self._label("No training samples here", 30, bold=True)
                            .move_to(self.headline)), FadeIn(self.gaps),
                  FadeOut(self.verification_rings), FadeOut(self.verification_checks), run_time=0.9)
        self.play(*[Create(path) for path in self.paths], run_time=1.1)
        self.play(FadeIn(self.probes), FadeIn(self.readouts), run_time=0.7)
        self._hold_to(27)

    def _probe_predictions(self):
        self.play(self.progress.animate.set_value(1), run_time=4.5, rate_func=linear)
        self._hold_to(32)

    def _explain_limitation(self):
        self.play(Transform(self.headline, self._label("Unconstrained between samples", 30, bold=True)
                            .move_to(self.headline)),
                  self.left.points.animate.set_opacity(0.35),
                  self.right.points.animate.set_opacity(0.35), run_time=0.8)
        self.play(Indicate(self.gaps, color=ACCENT, scale_factor=1.015), run_time=0.8)
        self.probes.clear_updaters(recursive=True)
        self.readouts.clear_updaters(recursive=True)
        self.takeaway = self._label("Low training error ≠ guaranteed generalization", 27, bold=True)
        self.takeaway.next_to(self.statuses, DOWN, buff=0.36)
        self.play(FadeOut(self.readouts), run_time=0.5)
        hold_phrase(self, "Low training error, therefore", 36)
        self.play(Write(self.takeaway), run_time=0.5)
        self._hold_to(40)

    def _transition(self):
        # Merge the matching sample sets before asking about the empty middle.
        self.play(FadeOut(self.boundaries), FadeOut(self.probes),
                  FadeOut(self.paths), run_time=0.8)
        self.play(FadeOut(self.fields), FadeOut(self.gaps), FadeOut(self.statuses),
                  FadeOut(self.legend), FadeOut(self.boundary_key),
                  FadeOut(self.divider), FadeOut(self.takeaway),
                  FadeOut(self.left.base), FadeOut(self.right.base),
                  FadeOut(self.left.title), FadeOut(self.right.title),
                  self.left.points.animate.set_opacity(1),
                  self.right.points.animate.set_opacity(1),
                  Transform(self.headline, self._label("More information between samples?", 30)
                            .move_to(self.headline)), run_time=1.0)
        self.play(self.left.points.animate.shift(RIGHT * -self.left.frame.get_x()),
                  self.right.points.animate.shift(LEFT * self.right.frame.get_x()), run_time=0.8)
        # Both panels show the same samples; keep one copy after they coincide.
        self.remove(self.right.points)
        self.merged_points = self.left.points
        self.question_region = Ellipse(
            width=self.PANEL_WIDTH * 0.34, height=self.PANEL_HEIGHT * 0.82,
            color=TEXT, stroke_width=2, fill_opacity=0,
        ).move_to([0, self.PANEL_Y, 0]).set_z_index(7)
        self.question_mark = self._label("?", 38, TEXT, bold=True)
        self.question_mark.move_to(self.question_region).set_z_index(8)
        self.play(Succession(Create(self.question_region), Write(self.question_mark)), run_time=0.6)
        self._hold_to(45)
