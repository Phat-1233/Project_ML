"""Scene 02 / 1.2 — Limits of ERM, synchronized to the existing voiceover."""

from manim import (
    Create, FadeIn, FadeOut, Group, Indicate, LaggedStart, LEFT, Line,
    ReplacementTransform, RIGHT, Transform, TransformFromCopy, UP, ValueTracker,
    VGroup, VMobject, Write, linear,
)

from mixup_visuals.components import class_point, erm_handoff_points, image_card
from mixup_visuals.decision_plot import DecisionPanel, probability_legend
from mixup_visuals.erm_models import OSCILLATING_MODEL, SMOOTH_MODEL
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import ACCENT, BACKGROUND, CAT, DOG, MUTED, label


class Scene02ERMLimits(NarratedScene):
    """Identical training predictions leave the unobserved region unconstrained."""

    NOMINAL_TIMES = (0, 7, 15, 22, 27, 32, 40, 45)

    def construct(self):
        narration = self.prepare_narration(2)
        if narration.audio_path:
            if len(narration.paragraphs) != 7:
                raise ValueError("Scene 02 needs seven paragraph timestamps in its existing voiceover")
            actual_times = (0, *[p["start"] for p in narration.paragraphs[1:]],
                            narration.duration)
        else:
            # An explicitly silent preview can use the nominal storyboard.
            actual_times = self.NOMINAL_TIMES
        self.configure_timeline(self.NOMINAL_TIMES, actual_times)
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
        header = label("02 / 1.2   LIMITATIONS OF ERM", 20, MUTED)
        header.to_corner(UP + LEFT, buff=0.45)
        self.headline = label("Finite samples. Limited supervision.", 30)
        self.headline.move_to([0, 2.94, 0])
        self.legend = Group(
            probability_legend(),
            VGroup(class_point(0, [0, 0, 0], 0.075), label("A / Cat", 19, CAT))
            .arrange(RIGHT, buff=0.14).move_to([-4.7, 2.34, 0]),
            VGroup(class_point(1, [0, 0, 0], 0.075), label("B / Dog", 19, DOG))
            .arrange(RIGHT, buff=0.14).move_to([4.7, 2.34, 0]),
        )
        self.illustration = label("Illustration / Minh họa", 14, MUTED)
        self.illustration.move_to([5.4, -2.83, 0])
        self.boundary_key = label("Decision boundary: p(A | x) = 0.5", 16, MUTED)
        self.boundary_key.move_to([0, -2.83, 0])
        self.seed_points = erm_handoff_points()
        self.add(header, self.illustration, self.seed_points)
        self.play(FadeIn(self.headline), FadeIn(self.legend), run_time=0.6)

    def _finite_samples(self):
        self.opening = DecisionPanel(SMOOTH_MODEL, [0, -0.15, 0], "Finite training set")
        self.play(FadeIn(self.opening.base), Write(self.opening.title),
                  ReplacementTransform(self.seed_points, self.opening.points), run_time=1.7)
        self.supervision = self.opening.sample_rings()
        self.sample_note = label("ERM evaluates the labelled samples", 23, ACCENT)
        self.sample_note.move_to([0, -2.25, 0])
        self.play(LaggedStart(*[Create(ring) for ring in self.supervision], lag_ratio=0.06),
                  FadeIn(self.sample_note), run_time=1.5)
        self._hold_to(7)

    def _compare_models(self):
        self.left = DecisionPanel(SMOOTH_MODEL, [-3.45, -0.15, 0], "Model 1")
        self.right = DecisionPanel(OSCILLATING_MODEL, [3.45, -0.15, 0], "Model 2")
        self.panels = (self.left, self.right)
        self.divider = Line([0, 1.92, 0], [0, -2.68, 0], color=MUTED,
                            stroke_width=1, stroke_opacity=0.25)
        self.play(FadeOut(self.supervision), FadeOut(self.sample_note),
                  ReplacementTransform(self.opening.base, self.left.base),
                  ReplacementTransform(self.opening.points, self.left.points),
                  ReplacementTransform(self.opening.title, self.left.title),
                  Transform(self.headline, label("Same training set. Different models.", 30)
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
            label("Training points classified correctly", 20).move_to([p.frame.get_x(), -2.17, 0])
            for p in self.panels
        ])
        self.play(FadeIn(self.statuses), run_time=0.6)
        rings = VGroup(*[p.sample_rings() for p in self.panels])
        self.play(*[
            LaggedStart(*[Indicate(point, color=ACCENT, scale_factor=1.35)
                          for point in panel.points], lag_ratio=0.12)
            for panel in self.panels
        ], run_time=2.0)
        # Check marks are geometric paths so rendering does not depend on a glyph.
        checks = VGroup(*[
            VMobject(color=ACCENT, stroke_width=2.5).set_points_as_corners([
                point.get_center() + [0.08, 0.14, 0],
                point.get_center() + [0.13, 0.09, 0],
                point.get_center() + [0.23, 0.22, 0],
            ]).set_z_index(8)
            for panel in self.panels for point in panel.points
        ])
        self.play(*[Create(group) for group in rings],
                  LaggedStart(*[Create(check) for check in checks], lag_ratio=0.03), run_time=1.6)
        self.play(FadeOut(rings), FadeOut(checks), run_time=0.5)
        self._hold_to(22)

    def _unobserved_region(self):
        self.gaps = VGroup(*[p.empty_region() for p in self.panels])
        self.paths = VGroup(*[p.probe_path() for p in self.panels])
        self.progress = ValueTracker(0)
        self.probes = VGroup(*[p.probe(self.progress) for p in self.panels])
        self.readouts = VGroup(*[p.probability_readout(self.progress) for p in self.panels])
        self.play(Transform(self.headline, label("No training samples here", 30, ACCENT)
                            .move_to(self.headline)), FadeIn(self.gaps), run_time=0.9)
        self.play(*[Create(path) for path in self.paths], run_time=1.1)
        self.play(FadeIn(self.probes), FadeIn(self.readouts), run_time=0.7)
        self._hold_to(27)

    def _probe_predictions(self):
        self.play(self.progress.animate.set_value(1), run_time=4.5, rate_func=linear)
        self._hold_to(32)

    def _explain_limitation(self):
        self.play(Transform(self.headline, label("Unconstrained between samples", 30, ACCENT)
                            .move_to(self.headline)),
                  self.left.points.animate.set_opacity(0.35),
                  self.right.points.animate.set_opacity(0.35), run_time=0.8)
        self.play(Indicate(self.gaps, color=ACCENT, scale_factor=1.015), run_time=0.8)
        self.probes.clear_updaters(recursive=True)
        self.readouts.clear_updaters(recursive=True)
        self.takeaway = label("Low training error ≠ guaranteed generalization", 27, ACCENT)
        self.takeaway.move_to([0, -2.50, 0])
        self.play(FadeOut(self.readouts), Write(self.takeaway), run_time=1.0)
        self._hold_to(40)

    def _transition(self):
        # The existing question remains on screen as captions throughout the hold.
        self.play(FadeOut(self.boundaries), FadeOut(self.probes),
                  FadeOut(self.paths), run_time=0.8)
        self.play(FadeOut(self.fields), FadeOut(self.gaps), FadeOut(self.statuses),
                  FadeOut(self.legend), FadeOut(self.boundary_key),
                  FadeOut(self.divider), FadeOut(self.takeaway),
                  FadeOut(self.left.base), FadeOut(self.right.base),
                  FadeOut(self.left.title), FadeOut(self.right.title),
                  Transform(self.headline, label("More information between samples?", 30)
                            .move_to(self.headline)), run_time=1.0)
        points = VGroup(self.left.points, self.right.points)
        handoff = erm_handoff_points()
        self.play(ReplacementTransform(points, handoff), run_time=0.8)
        self.handoff_card = image_card("cat").scale(1.3).move_to([0, -0.15, 0])
        self.handoff_source = label("CIFAR-10 · Krizhevsky, 2009", 14, MUTED)
        self.handoff_source.move_to([0, -2.72, 0])
        self.play(FadeOut(handoff), FadeIn(self.handoff_card),
                  FadeIn(self.handoff_source), run_time=0.6)
        self._hold_to(45)
