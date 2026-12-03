"""Scene 01 / 1.1 — Empirical Risk Minimization, timed to Vietnamese speech.

Render through render.py, or use Manim's CLI from this directory.
The six methods follow the six beats in Mixup_Scene_Specification.md.
"""

import json
from pathlib import Path

import numpy as np
from manim import (
    Arrow, Circle, Create, DOWN, Ellipse, FadeIn, FadeOut,
    Group, Indicate, LaggedStart, LEFT, MathTex, ReplacementTransform,
    RIGHT, SurroundingRectangle, Transform,
    TransformFromCopy, UP, VGroup, Write,
)

from mixup_visuals.components import class_point, distribution, image_card, neural_network
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import ACCENT, BACKGROUND, CAT, DOG, ERM, MUTED, label

ROOT = Path(__file__).resolve().parent


class Scene01ERM(NarratedScene):
    """Generalization → unknown population → finite sample → ERM."""

    def construct(self):
        narration = self.prepare_narration(1)
        nominal_times = [0, 5, 10, 16, 22, 30, 32, 35]
        if len(narration.paragraphs) == 6 and len(narration.sentences) >= 2:
            # Training problem and Generalization share the first paragraph;
            # every later visual beat follows its corresponding paragraph.
            actual_times = [
                0, narration.sentences[1]["start"],
                *[paragraph["start"] for paragraph in narration.paragraphs[1:]],
                narration.duration,
            ]
            cues = narration.cues
        else:
            # A silent, uncached layout preview can still use the storyboard.
            actual_times = nominal_times
            cues = json.loads((ROOT / "scripts/scene01_captions.json").read_text(encoding="utf-8"))
        self.configure_timeline(nominal_times, actual_times)
        self.camera.background_color = BACKGROUND
        self._add_chrome()
        self._add_captions(cues)
        self._training_problem()
        self._generalization()
        self._expected_risk()
        self._finite_sample()
        self._empirical_risk()
        self._erm_and_transition()

    def _add_chrome(self):
        self.header = label("01 / 1.1   EMPIRICAL RISK MINIMIZATION", 20, MUTED)
        self.header.to_corner(UP + LEFT, buff=0.45)
        self.illustration = label("Illustration / Minh họa", 15, MUTED).move_to([4.95, -2.58, 0])
        self.source = label("Images: CIFAR-10 · Krizhevsky, 2009 · cs.toronto.edu/~kriz/cifar.html", 13, MUTED)
        self.source.move_to([0, -2.72, 0])
        self.add(self.header, self.illustration, self.source)

    def _training_problem(self):
        self.train_cards = Group(*[
            image_card(kind, i) for kind in ("cat", "dog") for i in range(3)
        ]).arrange_in_grid(rows=2, cols=3, buff=(0.18, 0.30)).move_to([-4.45, 0.45, 0])
        self.train_title = label("Training Set", 28).next_to(self.train_cards, UP, buff=0.3)
        self.network, self.layers, self.edges = neural_network()
        self.network.move_to([0, 0.5, 0])
        self.network_label = label("Model f", 23, MUTED).next_to(self.network, DOWN, buff=0.35)
        self.layer_labels = VGroup(*[
            label(name, 15, MUTED).next_to(layer, UP, buff=0.2)
            for name, layer in zip(("Input", "Hidden", "Output"), self.layers)
        ])
        self.input_arrow = Arrow([-2.45, 0.5, 0], [-1.15, 0.5, 0], buff=0.1, color=MUTED)
        self.output_arrow = Arrow([1.15, 0.5, 0], [2.4, 0.5, 0], buff=0.1, color=MUTED)
        self.play(FadeIn(self.train_cards, shift=UP * 0.15), Write(self.train_title), run_time=1.5)
        self.play(Create(self.edges), LaggedStart(*[FadeIn(layer) for layer in self.layers], lag_ratio=0.3),
                  FadeIn(self.layer_labels), FadeIn(self.network_label), run_time=1.8)
        self.play(Create(self.input_arrow), Create(self.output_arrow), run_time=0.7)
        self._hold_to(5)

    def _generalization(self):
        self.unseen = Group(*[image_card(kind, unseen=True) for kind in ("cat", "dog")])
        self.unseen.arrange(DOWN, buff=0.32).move_to([-1.9, 0.45, 0]).scale(0.8)
        self.prediction_cards = Group(*[image_card(kind, unseen=True) for kind in ("cat", "dog")])
        self.prediction_cards.arrange(RIGHT, buff=0.6).move_to([4.35, 0.65, 0])
        self.generalization_title = label("Generalization", 30).move_to([4.35, 2.2, 0])
        predictions = VGroup(*[
            label(f"Prediction:\n{kind.title()}", 19, color).next_to(card, DOWN, buff=0.12)
            for card, kind, color in zip(self.prediction_cards, ("cat", "dog"), (CAT, DOG))
        ])
        self.prediction_labels = predictions
        self.play(self.train_cards.animate.fade(0.82), self.train_title.animate.set_opacity(0.25),
                  FadeOut(self.input_arrow), FadeIn(self.unseen, shift=RIGHT * 0.3), run_time=1)
        self.play(LaggedStart(*[Indicate(layer, color=ACCENT, scale_factor=1.08)
                               for layer in self.layers], lag_ratio=0.35),
                  self.edges.animate.set_stroke(ACCENT, opacity=0.85), run_time=1.3)
        self.play(TransformFromCopy(self.unseen, self.prediction_cards),
                  FadeIn(predictions), Write(self.generalization_title), run_time=1.5)
        self._hold_to(10)

    def _expected_risk(self):
        opening = Group(self.train_cards, self.train_title, self.network, self.network_label,
                        self.layer_labels, self.output_arrow, self.unseen, self.prediction_cards,
                        self.prediction_labels, self.generalization_title)
        self.play(opening.animate.scale(0.92), run_time=0.4)
        self.play(FadeOut(opening), FadeOut(self.source), run_time=0.6)
        self.cloud = distribution()
        self.envelope = Ellipse(width=5.05, height=3.15, color=MUTED, stroke_opacity=0.5,
                                fill_color="#263449", fill_opacity=0.38).move_to([-3.6, 0.65, 0])
        self.population_label = MathTex(r"P(X,Y)", font_size=32).move_to([-5.65, 2.65, 0])
        self.risk_title = label("Expected Risk", 31).move_to([3.0, 2.2, 0])
        # Keep the loss at a fixed anchor across the population/sample substitution.
        self.loss = MathTex(r"[\ell(f(X),Y)]", font_size=35).move_to([4.85, 0.8, 0])
        self.risk_prefix = MathTex(r"R(f)=", font_size=35).move_to([0.9, 0.8, 0])
        self.operator = MathTex(r"\mathbb{E}_{(X,Y)\sim P}", font_size=35).move_to([2.8, 0.8, 0])
        self.glossary = label("f: model     ℓ: loss", 21, MUTED).move_to([3.1, -0.45, 0])
        self.unknown = label("Unknown distribution", 21, MUTED).move_to([-3.05, 2.65, 0])
        self.play(Create(self.envelope), FadeIn(self.cloud), Write(self.population_label),
                  FadeIn(self.unknown), run_time=1.2)
        self.play(Write(self.risk_title), Write(self.risk_prefix), Write(self.operator),
                  Write(self.loss), FadeIn(self.glossary), run_time=1.2)
        self.play(Indicate(self.operator, color=ACCENT), run_time=0.7)
        self.play(Indicate(self.loss, color=ACCENT), run_time=0.7)
        self._hold_to(16)

    def _finite_sample(self):
        self.selected_indices = (2, 13, 24, 35, 46, 57)
        chosen = VGroup(*[self.cloud[i] for i in self.selected_indices])
        rings = VGroup(*[Circle(radius=0.15, color=ACCENT, stroke_width=1.5).move_to(p)
                         for p in chosen])
        self.play(Create(rings), run_time=0.8)
        unobserved = VGroup(*[p for i, p in enumerate(self.cloud) if i not in self.selected_indices])
        self.play(unobserved.animate.set_opacity(0.15),
                  self.unknown.animate.set_color(ACCENT), run_time=0.7)
        self.sample = VGroup(*[p.copy() for p in chosen])
        target_positions = [np.array([-5.4 + i * 0.72, -1.65, 0]) for i in range(6)]
        targets = VGroup(*[p.copy().move_to(pos) for p, pos in zip(self.sample, target_positions)])
        self.sample.move_to(chosen)
        self.play(TransformFromCopy(chosen, self.sample), run_time=0.4)
        self.play(Transform(self.sample, targets), run_time=1)
        self.sample_frame = SurroundingRectangle(self.sample, buff=0.22, color=ERM, corner_radius=0.1)
        self.sample_title = label("Training Set", 20, ERM).next_to(self.sample_frame, UP, buff=0.15)
        self.dataset_label = MathTex(r"D=\{(x_i,y_i)\}_{i=1}^{n}", font_size=27)
        self.dataset_label.move_to([3.1, -1.5, 0])
        self.play(Create(self.sample_frame), FadeIn(self.sample_title), Write(self.dataset_label),
                  FadeOut(rings), run_time=1)
        self._hold_to(22)

    def _empirical_risk(self):
        approximation = VGroup(label("Approximation", 21, ACCENT),
                               Arrow(LEFT * 0.5, RIGHT * 0.5, color=ACCENT, buff=0))
        approximation.arrange(RIGHT, buff=0.2).move_to([3.1, 1.55, 0])
        self.play(FadeIn(approximation), run_time=0.6)
        empirical_prefix = MathTex(r"R_{\mathrm{emp}}(f)=", font_size=33).move_to([0.75, 0.8, 0])
        empirical_operator = MathTex(r"\frac{1}{n}", r"\sum_{i=1}^{n}", font_size=35).move_to([2.85, 0.8, 0])
        empirical_loss = MathTex(r"\ell(f(x_i),y_i)", font_size=35).move_to(self.loss)
        # This is a change of objective based on observed data, never an equality
        # between expected and empirical risk. Only one large equation is shown.
        self.play(ReplacementTransform(self.risk_prefix, empirical_prefix),
                  ReplacementTransform(self.operator, empirical_operator),
                  ReplacementTransform(self.loss, empirical_loss),
                  Transform(self.risk_title, label("Empirical Risk", 31, ERM).move_to(self.risk_title)),
                  run_time=2)
        self.risk_prefix, self.operator, self.loss = empirical_prefix, empirical_operator, empirical_loss
        self.play(Indicate(self.operator[0], color=ACCENT), run_time=0.8)
        self.play(Indicate(self.operator[1], color=ACCENT),
                  LaggedStart(*[Indicate(p, scale_factor=1.6) for p in self.sample], lag_ratio=0.1), run_time=1.2)
        self.play(Transform(self.glossary, label("f: model     ℓ: loss     n: samples", 20, MUTED)
                            .move_to(self.glossary)), FadeOut(approximation), run_time=0.7)
        self.minimize = MathTex(r"\min_f\; R_{\mathrm{emp}}(f)", color=ERM, font_size=26).move_to([3.1, -0.85, 0])
        self.play(Write(self.minimize), run_time=0.8)
        self._hold_to(30)

    def _erm_and_transition(self):
        title = label("Empirical Risk Minimization (ERM)", 30, ERM).move_to([0, 2.65, 0])
        self.play(FadeOut(self.population_label), FadeOut(self.unknown), run_time=0.4)
        self.play(Write(title), run_time=0.6)
        self._hold_to(32)
        theory = VGroup(self.envelope, self.cloud, self.risk_title,
                        self.risk_prefix, self.operator, self.loss, self.glossary,
                        self.dataset_label, self.minimize, self.sample_frame, self.sample_title, title)
        # Public handoff: stable class order and coordinates for Scene 02's match cut.
        self.handoff_points = VGroup(*[
            class_point(i % 2, [-1.8 + (i // 2) * 0.62 + (i % 2) * 2.7,
                                0.15 + ((i // 2) % 2) * 0.65, 0], size=0.10)
            for i in range(6)
        ])
        self.play(FadeOut(theory), Transform(self.sample, self.handoff_points), run_time=1.5)
        self._hold_to(35)
