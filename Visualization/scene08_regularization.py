"""Scene 08 / 5.1 — Mixup constrains predictions between observed samples."""

from manim import (
    Circle, Create, DashedLine, FadeIn, FadeOut, Group, Indicate, LEFT,
    Line, MathTex, PI, RIGHT, Square, Transform, TransformFromCopy, UP,
    VGroup, VMobject, Write,
)

from mixup_visuals.components import class_point, image_card, neural_network
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.regularization import (
    CURVE_COLORS, MIXUP, OSCILLATING, TARGET_WEIGHTS, InterpolationStrip,
    RegularizationPlot, mean_target_loss,
)
from mixup_visuals.theme import ACCENT, BACKGROUND, CAT, DOG, MUTED, label


class Scene08Regularization(NarratedScene):
    """Compare endpoint fits with intermediate soft targets on one set of axes.

    Curves are fixed analytic illustrations, not trained models. Loss badges
    average actual binary soft cross-entropy over the three visible targets.
    """

    NOMINAL_TIMES = (0, 5, 7, 9, 20, 26, 31, 41, 49, 55, 60)

    def construct(self):
        narration = self.prepare_narration(8)
        if narration.audio_path:
            if len(narration.paragraphs) != 9:
                raise ValueError(
                    "Scene 08 needs nine paragraph timestamps from its existing voiceover"
                )
            if len(narration.sentences) != 10:
                raise ValueError(
                    "Scene 08 needs ten sentence timestamps from its existing voiceover"
                )
            paragraphs = narration.paragraphs
            actual_times = (
                0, paragraphs[1]["start"], narration.sentences[2]["start"],
                *[paragraph["start"] for paragraph in paragraphs[2:]],
                narration.duration,
            )
        else:
            actual_times = self.NOMINAL_TIMES
        self.configure_timeline(self.NOMINAL_TIMES, actual_times)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self._add_chrome()
        self._recall_erm()
        self._build_erm()
        self._highlight_endpoints()
        self._compare_hypotheses()
        self._add_targets()
        self._compare_predictions()
        self._explain_loss()
        self._encourage_linearity()
        self._show_unchanged_network()
        self._finish_regularization()

    def _add_chrome(self):
        header = label("08 / 5.1   REGULARIZATION MECHANISM", 20, MUTED)
        header.to_corner(UP + LEFT, buff=0.45)
        # Recreate Scene 07's last two points, also for standalone rendering.
        self.seed_points = VGroup(
            class_point(0, [-2.4, 0.25, 0], size=0.11),
            class_point(1, [2.4, 0.25, 0], size=0.11),
        )
        self.seed_names = VGroup(
            label("A · Cat", 22, CAT).move_to([-2.4, -0.35, 0]),
            label("B · Dog", 22, DOG).move_to([2.4, -0.35, 0]),
        )
        self.add(header, self.seed_points, self.seed_names)

    def _recall_erm(self):
        self.question = label("What happens between training samples?", 30, ACCENT)
        self.question.move_to([0, 2.82, 0])
        self.observed = label("ERM · observed samples", 23, MUTED)
        self.observed.move_to([0, -1.3, 0])
        self.play(Write(self.question), FadeIn(self.observed), run_time=1.1)
        self.play(Indicate(self.seed_points, color=ACCENT, scale_factor=1.2), run_time=0.7)
        self._hold_to(5)

    def _build_erm(self):
        self.strip = InterpolationStrip()
        self.plot = RegularizationPlot()
        # Reorder by class identity: lambda=0 is Dog/B, lambda=1 is Cat/A.
        self.play(
            FadeOut(self.question), FadeOut(self.observed),
            Transform(self.seed_points[0], self.strip.endpoints[1]),
            Transform(self.seed_points[1], self.strip.endpoints[0]),
            Transform(self.seed_names[0], self.strip.endpoint_labels[1]),
            Transform(self.seed_names[1], self.strip.endpoint_labels[0]),
            Create(self.strip.line), Write(self.strip.formula), run_time=0.8,
        )
        self.remove(self.seed_points, self.seed_names)
        self.add(self.strip.base)
        self.play(FadeIn(self.plot.base), run_time=0.55)
        self.play(TransformFromCopy(self.strip.endpoints, self.plot.endpoints), run_time=0.4)
        self._hold_to(7)

    def _highlight_endpoints(self):
        self.right_title = label("ERM supervision", 25, MUTED).move_to([4.35, 1.05, 0])
        self.endpoint_note = label("Only the two observed targets", 20, ACCENT)
        self.endpoint_note.move_to([4.35, 0.36, 0])
        self.endpoint_rings = VGroup(*[
            Circle(radius=0.18, color=ACCENT, stroke_width=2)
            .move_to(point).set_z_index(10)
            for point in self.plot.endpoints
        ])
        self.play(FadeIn(self.right_title), FadeIn(self.endpoint_note),
                  Create(self.endpoint_rings), run_time=0.7)
        self.play(Indicate(self.plot.endpoints, color=ACCENT), run_time=0.5)
        self._hold_to(9)

    def _compare_hypotheses(self):
        self.legend_rows = VGroup()
        self.checks = VGroup()
        names = {"linear": "Near-linear", "s_curve": "S-curve", "oscillating": "Oscillating"}
        self.play(FadeOut(self.endpoint_note), FadeOut(self.endpoint_rings),
                  Transform(self.right_title, label("Same endpoint fit", 25, MUTED)
                            .move_to(self.right_title)), run_time=0.5)
        for index, (kind, color) in enumerate(CURVE_COLORS.items()):
            y = 0.42 - 0.65 * index
            swatch = Line([2.65, y, 0], [3.15, y, 0], color=color, stroke_width=3)
            name = label(names[kind], 20, color).move_to([4.35, y, 0])
            row = VGroup(swatch, name)
            check = VMobject(stroke_color=MUTED, stroke_width=2.3)
            check.set_points_as_corners([
                [-0.1, 0, 0], [-0.02, -0.08, 0], [0.14, 0.12, 0],
            ]).move_to([6.0, y, 0])
            self.legend_rows.add(row)
            self.checks.add(check)
            self.play(Create(self.plot.curves[kind]), FadeIn(row), run_time=1.25)
            self.play(FadeIn(check), Indicate(self.plot.endpoints, color=color), run_time=0.5)
        self.gap_note = label("Different behavior in between", 20, MUTED)
        self.gap_note.move_to([4.35, -1.65, 0])
        self.play(FadeIn(self.gap_note), run_time=0.5)
        self._hold_to(20)

    def _add_targets(self):
        self.play(FadeOut(self.checks), FadeOut(self.gap_note),
                  Transform(self.right_title, label("Mixup supervision", 25, MIXUP)
                            .move_to(self.right_title)), FadeIn(self.strip.label_key), run_time=0.6)
        self.links = VGroup(*[
            DashedLine(sample[0].get_center(), target.get_center(), color=MUTED,
                       stroke_width=1.0, stroke_opacity=0.4, dash_length=0.08)
            .set_z_index(2)
            for sample, target in zip(self.strip.samples, self.plot.targets)
        ])
        for index in range(len(TARGET_WEIGHTS)):
            self.play(FadeIn(self.strip.samples[index]), Create(self.links[index]),
                      Create(self.plot.guides[index]),
                      TransformFromCopy(self.strip.samples[index][0], self.plot.targets[index]),
                      run_time=1.0)
        self._hold_to(26)

    def _compare_predictions(self):
        self.prediction_marks = VGroup(*[
            self.plot.predictions_for(kind) for kind in ("s_curve", "oscillating")
        ])
        self.residuals = VGroup(*[
            self.plot.residuals_for(kind) for kind in ("s_curve", "oscillating")
        ])
        self.target_key = VGroup(
            Square(side_length=0.1, color=MIXUP, fill_opacity=1).rotate(PI / 4),
            label("soft target", 18, MUTED),
            Circle(radius=0.06, color=MUTED, stroke_width=1.8),
            label("prediction", 18, MUTED),
        ).arrange(RIGHT, buff=0.12)
        self.target_key.move_to([4.35, -1.65, 0])
        self.play(Indicate(self.plot.endpoints, color=ACCENT),
                  Indicate(self.plot.targets, color=MIXUP), run_time=0.8)
        self.play(FadeIn(self.prediction_marks), Create(self.residuals),
                  FadeIn(self.target_key), run_time=1.3)
        self._hold_to(31)

    def _explain_loss(self):
        self.loss_values = VGroup(*[
            label(f"{mean_target_loss(kind):.3f}", 21, color)
            .move_to([6.0, 0.42 - 0.65 * index, 0])
            for index, (kind, color) in enumerate(CURVE_COLORS.items())
        ])
        self.loss_formula = MathTex(
            r"\ell(p,\lambda)=-\lambda\log p-(1-\lambda)\log(1-p)",
            font_size=27,
        ).move_to([0, -2.76, 0])
        self.loss_note = VGroup(
            label("Mean soft CE · 3 targets", 23, MUTED).move_to(self.right_title),
            label("Matching a soft target: loss > 0", 18, MUTED)
            .move_to([4.35, -1.25, 0]),
        )
        self.play(FadeOut(self.right_title), FadeIn(self.loss_note),
                  FadeIn(self.loss_values), Write(self.loss_formula), run_time=1.0)
        # At lambda=.5 the S-curve equals the target; only the oscillating
        # prediction deviates. The numerical cards compare the three-point mean.
        self.play(Indicate(self.residuals[1][1], color=OSCILLATING, scale_factor=1.1),
                  Indicate(self.plot.targets[1], color=MIXUP), run_time=0.8)
        self._hold_to(41)

    def _encourage_linearity(self):
        self.near_linear = label("Near-linear behavior", 24, MIXUP)
        self.near_linear.move_to([4.35, -1.9, 0])
        self.optimization_note = label("Optimization favors target-consistent predictions", 20, MUTED)
        self.optimization_note.move_to([0, -2.76, 0])
        self.play(
            self.plot.curves["linear"].animate.set_stroke(width=4.5),
            self.plot.curves["s_curve"].animate.set_stroke(opacity=0.15),
            self.plot.curves["oscillating"].animate.set_stroke(opacity=0.15),
            self.legend_rows[1:].animate.set_opacity(0.4),
            self.loss_values[1:].animate.set_opacity(0.4),
            FadeOut(self.prediction_marks), FadeOut(self.residuals), FadeOut(self.target_key),
            FadeOut(self.loss_formula), FadeIn(self.optimization_note),
            FadeIn(self.near_linear), run_time=1.7,
        )
        self.play(Indicate(self.plot.targets, color=MIXUP, scale_factor=1.15), run_time=0.8)
        self._hold_to(49)

    def _show_unchanged_network(self):
        # The same static network remains intact: regularization changes the
        # training targets, without adding layers or a hard linearity constraint.
        network, _, _ = neural_network()
        network.scale(0.95).move_to([4.35, -0.1, 0])
        self.network = network
        self.network_title = label("Same network architecture", 22, MUTED)
        self.network_title.move_to([4.35, 1.05, 0])
        self.network_note = label("Regularization through training targets", 18, MIXUP)
        self.network_note.move_to([4.35, -1.3, 0])
        self.play(FadeOut(self.legend_rows), FadeOut(self.loss_values), FadeOut(self.loss_note),
                  FadeOut(self.near_linear), FadeIn(self.network_title),
                  FadeIn(self.network), FadeIn(self.network_note), run_time=0.9)
        self._hold_to(55)

    def _finish_regularization(self):
        title = label("Regularization", 33, MIXUP).move_to([0, 2.93, 0])
        conclusion = label("Near-linear behavior", 24, MIXUP).move_to([0, -2.76, 0])
        chart = VGroup(self.plot.base, self.plot.endpoints, self.plot.curves["linear"],
                       self.plot.guides, self.plot.targets)
        # Keep the disappearing formula outside the moving group so two
        # animations never interpolate the same object's opacity/coordinates.
        strip_content = VGroup(self.strip.line, self.strip.endpoints,
                               self.strip.endpoint_labels, self.strip.samples)
        self.play(
            FadeOut(self.network_title), FadeOut(self.network), FadeOut(self.network_note),
            FadeOut(self.plot.curves["s_curve"]), FadeOut(self.plot.curves["oscillating"]),
            FadeOut(self.links), FadeOut(self.strip.label_key), FadeOut(self.strip.formula),
            FadeOut(self.optimization_note), FadeIn(title), FadeIn(conclusion),
            chart.animate.shift(RIGHT * 1.85), strip_content.animate.shift(RIGHT * 1.85),
            run_time=0.8,
        )
        self._hold_to(57)
        # Remove the increasing-lambda graph before reversing the image strip.
        # The next scene traverses Cat -> Dog: lambda decreases from 1 to 0.
        self.handoff_cat = image_card("cat")
        self.handoff_dog = image_card("dog")
        for card, x in ((self.handoff_cat, -4.05), (self.handoff_dog, 4.05)):
            card.shift([x - card[0].get_x(), 0.7 - card[0].get_y(), 0])
            card[0].set_z_index(1)
            card[1].set_z_index(2)
            card[2].set_z_index(3)
        self.handoff = Group(self.handoff_cat, self.handoff_dog)
        self.handoff_direction = label("Cat → Dog     λ: 1 → 0", 24, MIXUP)
        self.handoff_direction.move_to([0, -0.75, 0])
        self.cifar_source = label("CIFAR-10 · Krizhevsky, 2009", 14, MUTED)
        self.cifar_source.move_to([0, -2.78, 0])
        self.play(FadeOut(chart), FadeOut(self.strip.endpoint_labels),
                  FadeOut(self.strip.samples), FadeOut(conclusion), run_time=0.35)
        handoff_line = Line([-4.05, 0.7, 0], [4.05, 0.7, 0], color=MUTED,
                            stroke_width=2.2).set_z_index(0)
        self.play(Transform(self.strip.line, handoff_line),
                  self.strip.endpoints[0].animate.move_to([4.05, 0.7, 0]),
                  self.strip.endpoints[1].animate.move_to([-4.05, 0.7, 0]), run_time=0.55)
        self.play(FadeOut(self.strip.endpoints), FadeIn(self.handoff),
                  FadeIn(self.handoff_direction), FadeIn(self.cifar_source), run_time=0.5)
        self._hold_to(60)
