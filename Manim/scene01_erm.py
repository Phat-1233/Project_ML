"""Scene 01 / 1.1 — Empirical Risk Minimization, timed to English speech.

Render through render.py, or use Manim's CLI from this directory.
The opening continues Scene 00; the later English visual beats are preserved.
"""

import json
from pathlib import Path

from manim import (
    Arrow, Circle, Create, DOWN, Ellipse, FadeIn, FadeOut,
    Group, GrowFromCenter, Indicate, LaggedStart, LEFT, MathTex,
    RIGHT, Succession, SurroundingRectangle, Transform,
    TransformFromCopy, UP, VGroup, Write, config, smooth,
)

from mixup_visuals.components import distribution, image_card, neural_network
from mixup_visuals.english_sync import configure_english_timeline, hold_phrase, phrase_run_time
from mixup_visuals.introduction_visuals import intro_erm_handoff
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import (
    ACCENT, BACKGROUND, CAT, DOG, ERM, FOREGROUND, MUTED, PANEL, label,
)

ROOT = Path(__file__).resolve().parent


class Scene01ERM(NarratedScene):
    """Generalization → unknown population → finite sample → ERM."""

    def construct(self):
        narration = self.prepare_narration(1)
        nominal_times = [0, 5, 10, 16, 22, 30, 32]
        configure_english_timeline(self, nominal_times, (
            "unseen data", "Ideally", "But this distribution", "So instead", "This principle",
        ))
        self.camera.background_color = BACKGROUND
        self._add_chrome()
        self._add_captions(narration.cues)
        self._training_problem()
        self._generalization()
        self._expected_risk()
        self._finite_sample()
        self._empirical_risk()
        self._finish_erm()

    def _hold_for_phrase(self, phrase, fallback):
        hold_phrase(self, phrase, fallback)

    def _add_chrome(self):
        self.header = label("1.1   EMPIRICAL RISK MINIMIZATION", 20)
        self.header.to_corner(UP + LEFT, buff=0.45)
        self.source = label("Images: CIFAR-10 · Krizhevsky, 2009 · cs.toronto.edu/~kriz/cifar.html", 13, MUTED)
        self.source.move_to([0, -2.72, 0])
        # Defer the header/source until the reveal: the first frame must match
        # Scene 00's final question, without an opening flash of extra objects.
        self.handoff_question = intro_erm_handoff()
        self.add(self.handoff_question)

    def _opening_reveal_spans(self):
        """Use live word alignment or its packaged spans for silent renders."""
        phrases = ("machine learning", "our goal", "models")
        if self.voiceover_track.audio_path:
            return {phrase: self.phrase_span(phrase) for phrase in phrases}
        timing = json.loads((ROOT / "assets/animation_timing.json").read_text(encoding="utf-8"))
        spans = timing["scenes"]["1"]["phrases"]
        return {phrase: (spans[phrase]["start"], spans[phrase]["end"]) for phrase in phrases}

    def _reveal_model(self, training):
        spans = self._opening_reveal_spans()
        # Each endpoint belongs to an actual spoken word; frame quantization
        # changes it by at most half a frame and never extends the scene.
        deadlines = (spans["machine learning"][1], spans["our goal"][1], spans["models"][0])
        ends = [round(deadline * config.frame_rate) for deadline in deadlines]
        if not 0 < ends[0] < ends[1] < ends[2]:
            raise ValueError("Scene01 model reveal needs increasing final English word boundaries")

        def until(frame):
            current = round((self.time - self._narration_origin) * config.frame_rate)
            if frame <= current:
                raise ValueError("Scene01 model reveal overran its English word boundary")
            return (frame - current) / config.frame_rate

        final_center = self.network.get_center().copy()
        reveal_scale = 1.35
        self.network.scale(reveal_scale).move_to([0, .5, 0])
        question = self.handoff_question
        self.play_speech(FadeOut(question.other_words),
                         question.model_word.animate.move_to(self.network),
                         run_time=until(ends[0]), rate_func=smooth)
        # Reveal the existing diagram around the word, using a crossfade and
        # growing nodes/drawn connections rather than distorting letter shapes.
        self.play_speech(
            FadeOut(question.model_word, scale=.9),
            Create(self.edges),
            LaggedStart(*[GrowFromCenter(layer) for layer in self.layers], lag_ratio=.18),
            run_time=until(ends[1]), rate_func=smooth,
        )
        self.remove(question, question.model_word, question.other_words,
                    *self.layers, self.edges)
        self.add(self.network)  # same nine nodes and twenty connections; no new network
        self.play_speech(
            self.network.animate.scale(1 / reveal_scale).move_to(final_center),
            FadeIn(training, shift=UP * .15), Create(self.input_arrow),
            FadeIn(self.layer_labels), FadeIn(self.network_label),
            FadeIn(self.header), FadeIn(self.source),
            run_time=until(ends[2]), rate_func=smooth,
        )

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
        training = Group(self.train_cards, self.train_title)
        model = VGroup(self.network, self.layer_labels, self.network_label)
        opening = Group(training, self.input_arrow, model)
        opening.shift(LEFT * opening.get_x())
        self._reveal_model(training)
        self._hold_to(3.2)
        self.play(training.animate.scale(0.68).fade(0.78), run_time=0.65)
        self.play(training.animate.move_to([-4.65, 0.7, 0]),
                  model.animate.shift(LEFT * self.network.get_x()),
                  FadeOut(self.input_arrow), run_time=0.85)
        self._hold_to(5)

    def _generalization(self):
        self.unseen = Group(*[image_card(kind, unseen=True) for kind in ("cat", "dog")])
        self.unseen.arrange(DOWN, buff=0.32).move_to([-2.2, 0.45, 0])
        self.prediction_cards = Group(*[image_card(kind, unseen=True) for kind in ("cat", "dog")])
        self.prediction_cards.arrange(RIGHT, buff=0.6).move_to([4.35, 0.65, 0])
        # Center the network between the cards, leaving equal room for both arrows.
        model = VGroup(self.network, self.layer_labels, self.network_label)
        model_x = (self.unseen.get_right()[0] + self.prediction_cards.get_left()[0]) / 2
        model_shift = model_x - self.network.get_x()
        arrow_gap = 0.12
        self.unseen_arrow = Arrow(
            [self.unseen.get_right()[0] + arrow_gap, self.network.get_y(), 0],
            [self.network.get_left()[0] + model_shift - arrow_gap, self.network.get_y(), 0],
            buff=0, color=MUTED, stroke_width=3, tip_length=0.14,
        )
        self.output_arrow = Arrow(
            [self.network.get_right()[0] + model_shift + arrow_gap, self.network.get_y(), 0],
            [self.prediction_cards.get_left()[0] - arrow_gap, self.network.get_y(), 0],
            buff=0, color=MUTED, stroke_width=3, tip_length=0.14,
        )
        self.generalization_title = label("Generalization", 30).move_to([4.35, 2.2, 0])
        predictions = VGroup(*[
            label(f"Prediction:\n{kind.title()}", 19, color).next_to(card, DOWN, buff=0.12)
            for card, kind, color in zip(self.prediction_cards, ("cat", "dog"), (CAT, DOG))
        ])
        self.prediction_labels = predictions
        self.play(FadeIn(self.unseen, shift=RIGHT * 0.3),
                  model.animate.shift(RIGHT * model_shift),
                  Create(self.unseen_arrow), run_time=1)
        self.play(LaggedStart(*[Indicate(layer, color=ACCENT, scale_factor=1.08)
                               for layer in self.layers], lag_ratio=0.35),
                  self.edges.animate.set_stroke(ACCENT, opacity=0.85), run_time=1.3)
        self.play(Create(self.output_arrow), run_time=0.5)
        self.play(TransformFromCopy(self.unseen, self.prediction_cards),
                  FadeIn(predictions), Write(self.generalization_title), run_time=1.5)
        self._hold_to(10)

    def _expected_risk(self):
        opening = Group(self.train_cards, self.train_title, self.network, self.network_label,
                        self.layer_labels, self.output_arrow, self.unseen, self.unseen_arrow,
                        self.prediction_cards,
                        self.prediction_labels, self.generalization_title)
        self.play(opening.animate.scale(0.92), run_time=0.2)
        self.play(FadeOut(opening), FadeOut(self.source), run_time=0.3)
        self.cloud = distribution()
        self.envelope = Ellipse(width=5.05, height=3.15, color=MUTED, stroke_opacity=0.5,
                                fill_color=PANEL, fill_opacity=0.38).move_to([-3.6, 0.65, 0])
        self.population_label = MathTex(r"P(X,Y)", font_size=32, color=FOREGROUND)
        self.unknown = label("Unknown distribution", 21, MUTED)
        population_heading = VGroup(self.population_label, self.unknown).arrange(RIGHT, buff=0.4)
        population_heading.next_to(self.envelope, UP, buff=0.18)
        self.population = VGroup(self.envelope, self.cloud, self.population_label, self.unknown)
        self.population.move_to([-3.55, 0.15, 0])

        # Keep one complete expression; the loss handle aligns the next formula.
        self.risk_formula = MathTex(
            r"R(f)=", r"\mathbb{E}_{(X,Y)\sim P}", r"[\ell(f(X),Y)]",
            font_size=35, color=FOREGROUND,
        )
        self.risk_prefix, self.operator, self.loss = self.risk_formula
        self.risk_title = label("Expected Risk", 31)
        self.glossary = VGroup(label("f: model   ℓ: loss", 21, MUTED))
        self.risk_block = VGroup(self.risk_title, self.risk_formula, self.glossary)
        self.risk_block.arrange(DOWN, buff=0.50).move_to([3.25, 0.15, 0])
        self.play(Create(self.envelope), FadeIn(self.cloud), Write(self.population_label),
                  FadeIn(self.unknown), run_time=0.7)
        self.play(Write(self.risk_title), Write(self.risk_formula),
                  FadeIn(self.glossary), run_time=0.5)
        self._hold_for_phrase("expected loss", 13.1)
        self.play(Indicate(self.risk_formula, color=ACCENT, scale_factor=1.04), run_time=0.45)
        self._hold_for_phrase("true data distribution", 14.7)
        self.play(Indicate(self.risk_formula, color=ACCENT, scale_factor=1.04), run_time=0.45)
        self._hold_to(16)

    def _finite_sample(self):
        # Open vertical room for the sample without changing the class colors.
        population_target = self.population.copy()
        scatter = VGroup(population_target[0], population_target[1])
        scatter.stretch(0.70, 1).move_to([-3.55, 1.25, 0])
        VGroup(population_target[2], population_target[3]).next_to(scatter, UP, buff=0.18)
        self.selected_indices = (2, 13, 24, 35, 46, 57)
        self.sample = VGroup(*[self.cloud[i].copy().scale(1.35) for i in self.selected_indices])
        self.sample.arrange(RIGHT, buff=0.53).move_to([-3.55, -1.65, 0])
        self.sample_frame = SurroundingRectangle(self.sample, buff=0.22, color=ERM, corner_radius=0.1)
        self.sample_title = label("Training Set", 23, ERM).next_to(self.sample_frame, UP, buff=0.14)
        self.dataset_label = MathTex(r"D=\{(x_i,y_i)\}_{i=1}^{n}", font_size=29, color=FOREGROUND)
        self.dataset_label.next_to(self.sample_frame, DOWN, buff=0.16)
        self.training_set = VGroup(self.sample_title, self.sample_frame, self.sample, self.dataset_label)
        self.sampling_arrow = Arrow(
            population_target[0].get_bottom() + DOWN * 0.08,
            self.sample_title.get_top() + UP * 0.10,
            buff=0, color=MUTED, stroke_width=2, tip_length=0.12,
        )
        self.sampling_label = label("Sampling", 15, MUTED).next_to(self.sampling_arrow, RIGHT, buff=0.12)
        VGroup(population_target, self.training_set, self.sampling_arrow, self.sampling_label).move_to(
            [-3.55, 0.15, 0]
        )
        self.play(Transform(self.population, population_target), run_time=0.7)
        self._hold_for_phrase("usually unknown", 17.2)
        self.play(Indicate(self.unknown, color=ACCENT, scale_factor=1.04),
                  run_time=phrase_run_time(self, "usually unknown", 0.7))
        self._hold_for_phrase("All we have", 18.4)
        chosen = VGroup(*[self.cloud[i] for i in self.selected_indices])
        rings = VGroup(*[Circle(radius=0.15, color=ACCENT, stroke_width=1.5).move_to(p)
                         for p in chosen])
        unobserved = VGroup(*[p for i, p in enumerate(self.cloud) if i not in self.selected_indices])
        self.play(Create(rings), unobserved.animate.set_opacity(0.15), run_time=0.55)
        self.play(Create(self.sampling_arrow), FadeIn(self.sampling_label),
                  Create(self.sample_frame), FadeIn(self.sample_title), run_time=0.45)
        self.play(TransformFromCopy(chosen, self.sample), Write(self.dataset_label), run_time=1.1)
        self.play(FadeOut(rings), run_time=0.35)
        self._hold_to(22)

    def _empirical_risk(self):
        self._hold_for_phrase("instead of minimizing", 22.8)
        self.play(Indicate(self.risk_formula, color=ACCENT, scale_factor=1.04), run_time=0.6)
        empirical_formula = MathTex(
            r"R_{\mathrm{emp}}(f)=", r"\frac{1}{n}", r"\sum_{i=1}^{n}",
            r"\ell(f(x_i),y_i)", font_size=35, color=FOREGROUND,
        ).move_to(self.risk_formula)
        # Start from the shared loss baseline before centering the taller block.
        empirical_formula.shift(UP * (self.loss.get_y() - empirical_formula[3].get_y()))
        empirical_title = label("Empirical Risk", 31, ERM).next_to(empirical_formula, UP, buff=0.50)
        empirical_glossary = VGroup(
            label("f: model   ℓ: loss", 21, MUTED),
            label("n: number of training samples", 19, MUTED),
        ).arrange(DOWN, buff=0.13).next_to(empirical_formula, DOWN, buff=0.42)
        self.minimize = MathTex(r"\min_f R_{\mathrm{emp}}(f)", color=ERM, font_size=26)
        self.minimize.next_to(empirical_glossary, DOWN, buff=0.28)
        empirical_block = VGroup(empirical_title, empirical_formula, empirical_glossary, self.minimize)
        empirical_block.move_to([3.25, 0.15, 0])
        self._hold_for_phrase("we minimize the average loss", 26)
        # This is a change of objective based on observed data, never an equality
        # between expected and empirical risk. Only one large equation is shown.
        # Replace the complete expression in place. Sequential fades keep the
        # changing glyphs readable instead of overlaying two dense equations.
        self.play(Succession(FadeOut(self.risk_formula), FadeIn(empirical_formula)),
                  Succession(FadeOut(self.risk_title), FadeIn(empirical_title)),
                  Succession(FadeOut(self.glossary), FadeIn(empirical_glossary)), run_time=0.55)
        self.risk_formula = empirical_formula
        self.risk_title, self.glossary = empirical_title, empirical_glossary
        self.risk_block = empirical_block
        self.risk_prefix, self.loss = empirical_formula[0], empirical_formula[3]
        self.operator = VGroup(empirical_formula[1], empirical_formula[2])
        self.play(Indicate(self.risk_formula, color=ACCENT, scale_factor=1.04), run_time=0.4)
        self._hold_for_phrase("on the training set", 28.4)
        self.play(Indicate(self.training_set, color=ACCENT, scale_factor=1.025),
                  Indicate(self.risk_formula, color=ACCENT, scale_factor=1.04), run_time=0.4)
        self.play(Write(self.minimize), run_time=0.3)
        self._hold_to(30)

    def _finish_erm(self):
        title = label("Empirical Risk Minimization (ERM)", 30, ERM).move_to([0, 2.65, 0])
        self.erm_title = title
        content = VGroup(self.envelope, self.cloud, self.training_set,
                         self.sampling_arrow, self.sampling_label, self.risk_block)
        # Center the visible body between the fixed ERM title and subtitle line.
        # Exclude the population headings, which disappear before the title.
        content_center_y = (title.get_y() - 3.43) / 2
        self.play(FadeOut(self.population_label), FadeOut(self.unknown),
                  content.animate.set_y(content_center_y), run_time=0.4)
        self._hold_for_phrase("Empirical Risk Minimization", 30.45)
        self.play(Write(title), run_time=0.45)
        self.play(Indicate(title, color=ACCENT, scale_factor=1.035), run_time=0.35)
        self._hold_for_phrase("ERM", 31.25)
        self.play(title[-4:-1].animate.set_color(ACCENT), run_time=0.35)
        # End on the ERM highlight after its spoken explanation.
        self._hold_to(32)
