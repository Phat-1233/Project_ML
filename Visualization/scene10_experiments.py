"""Scene 10 / 5.1 — The team's measured CIFAR classification results."""

from manim import (
    DOWN, LEFT, ORIGIN, UP, FadeIn, FadeOut, Group, GrowFromEdge, Indicate,
    ReplacementTransform, RoundedRectangle, Transform, VGroup,
)

from mixup_visuals.evidence_visuals import method_legend
from mixup_visuals.experiment_results import (
    ExperimentalIntroduction, ReproductionBarChart, ResultSummary,
    compact_settings, load_experiment_results, result_source,
)
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import ACCENT, BACKGROUND, ERM, MIXUP, label


class Scene10Experiments(NarratedScene):
    CHART_SCALE = 0.90

    # Beat identifiers, not seconds or a target duration. Each voiced boundary
    # is resolved independently from the final recording below.
    BEATS = (
        ("we reproduced", 1),
        ("CIFAR-10", 1),
        ("CIFAR-100", 1),
        ("PreAct ResNet-18", 1),
        ("WideResNet", 1),
        ("two hundred epochs", 1),
        ("three runs", 1),
        ("On CIFAR-10", 2),
        ("5.34", 1),
        ("4.25", 1),
        ("and from 4.64", 1),
        ("4.64", 1),
        ("3.32", 1),
        ("with WideResNet", 1),
        ("We observed similar improvements", 1),
        ("Across all four experimental settings", 1),
        ("Mixup consistently", 1),
        ("lower test error", 1),
        ("Although the exact numbers differ", 1),
        ("same overall trend", 1),
    )
    NOMINAL_TIMES = tuple(range(23))

    def construct(self):
        narration = self.prepare_narration(10)
        if narration.audio_path:
            actual = (0, *(self.phrase_time(phrase, occurrence)
                           for phrase, occurrence in self.BEATS),
                      narration.duration, self.video_duration)
        else:
            # Spread silent storyboard beats across the full video allocation.
            actual = tuple(beat * self.video_duration / self.NOMINAL_TIMES[-1]
                           for beat in self.NOMINAL_TIMES)
        self.configure_timeline(self.NOMINAL_TIMES, actual)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self.results = load_experiment_results()
        self.intro = ExperimentalIntroduction()
        # Lower the introduction while keeping its citation above subtitles.
        Group(self.intro.datasets, self.intro.architectures,
              self.intro.settings).shift(DOWN * 0.25)
        self.legend = method_legend(y=2.50)
        self.source = result_source().scale(self.CHART_SCALE, about_point=ORIGIN)
        self.setup = compact_settings().scale(self.CHART_SCALE, about_point=ORIGIN)
        self._incoming_handoff()
        self._introduce_experiment()
        self._show_cifar10()
        self._show_cifar100()
        self._summarize()
        self._outgoing_handoff()

    def _incoming_handoff(self):
        # Recreate Scene09's actual final frame for independent scene renders.
        self.header = label("4.3   FROM REGULARIZATION TO GENERALIZATION", 20)
        self.header.to_corner(UP + LEFT, buff=0.45)
        self.title = label("From intuition to evidence", 30).move_to([0, 2.55, 0])
        cells = VGroup(*[
            RoundedRectangle(width=2.45, height=0.65, corner_radius=0.1,
                             stroke_color=color, stroke_width=1.8,
                             fill_color=color, fill_opacity=0.15)
            .move_to([x, 0, 0])
            for x, color in ((-1.9, ERM), (1.9, MIXUP))
        ])
        names = VGroup(label("ERM", 26, ERM).move_to(cells[0]),
                       label("Mixup", 26, MIXUP).move_to(cells[1])).set_z_index(2)
        self.handoff = VGroup(cells, names)
        question = label("Do these benefits appear in experiments?", 29, ACCENT)
        question.move_to([0, -1.25, 0])
        self.add(self.header, self.title, self.handoff, question)
        next_header = label("5.1   CIFAR-10 AND CIFAR-100 CLASSIFICATION", 20)
        next_header.to_corner(UP + LEFT, buff=0.45)
        self.play_speech(
            FadeOut(question), Transform(self.header, next_header),
            Transform(self.title, label("Experimental Results", 30).move_to([0, 2.55, 0])),
            ReplacementTransform(self.handoff, self.legend), run_time=0.65,
        )

    def _introduce_experiment(self):
        self._hold_to(1)
        self._hold_to(2)
        self.play_speech(FadeIn(self.intro.datasets[0], shift=UP * 0.1),
                         FadeIn(self.intro.image_source), run_time=0.35)
        self._hold_to(3)
        self.play_speech(FadeIn(self.intro.datasets[1], shift=UP * 0.1), run_time=0.35)
        for beat, architecture in zip((4, 5), self.intro.architectures):
            self._hold_to(beat)
            self.play_speech(FadeIn(architecture), run_time=0.35)
        self._hold_to(6)
        self.play_speech(FadeIn(self.intro.settings[0]),
                         FadeIn(self.intro.settings[2]), run_time=0.35)
        self._hold_to(7)
        self.play_speech(FadeIn(self.intro.settings[1]), run_time=0.35)

    def _show_cifar10(self):
        self._hold_to(8)
        self.chart = ReproductionBarChart("CIFAR-10", self.results)
        VGroup(self.chart.title, self.chart.all).scale(self.CHART_SCALE, about_point=ORIGIN)
        self.play_speech(
            FadeOut(self.intro.all), FadeIn(self.setup),
            Transform(self.title, self.chart.title),
            Transform(self.legend, method_legend(y=2.75)
                      .scale(self.CHART_SCALE, about_point=ORIGIN)),
            FadeIn(self.chart.base), FadeIn(self.source), run_time=0.4,
        )
        self._grow_results(self.chart)
        self.play_speech(self.chart.groups[1].animate.set_opacity(0.3), run_time=0.15)
        self._hold_to(9)
        self._emphasize("erm", 0)
        self._hold_to(10)
        self._emphasize("mixup", 0)
        self._hold_to(11)
        self.play_speech(self.chart.groups[0].animate.set_opacity(0.3),
                         self.chart.groups[1].animate.set_opacity(1), run_time=0.15)
        self._hold_to(12)
        self._emphasize("erm", 1)
        self._hold_to(13)
        self._emphasize("mixup", 1)
        self._hold_to(14)
        self.play_speech(self.chart.groups[0].animate.set_opacity(1), run_time=0.2)

    def _grow_results(self, chart):
        self.play_speech(*[GrowFromEdge(bar, DOWN)
                           for method in ("erm", "mixup") for bar in chart.bars[method]],
                         run_time=0.65)
        self.play_speech(*[FadeIn(chart.error_bars[method]) for method in ("erm", "mixup")],
                         *[FadeIn(chart.values[method]) for method in ("erm", "mixup")],
                         run_time=0.2)

    def _emphasize(self, method, index):
        self.play_speech(Indicate(self.chart.values[method][index],
                                  color=ERM if method == "erm" else MIXUP,
                                  scale_factor=1.12), run_time=0.4)

    def _show_cifar100(self):
        self._hold_to(15)
        next_chart = ReproductionBarChart("CIFAR-100", self.results)
        VGroup(next_chart.title, next_chart.all).scale(self.CHART_SCALE, about_point=ORIGIN)
        # Clear every old mark before changing scale. The new zero-based axis
        # appears before its bars, so absolute heights cannot imply one scale.
        self.play_speech(FadeOut(self.chart.all), FadeOut(self.title), run_time=0.25)
        self.title = next_chart.title
        self.chart = next_chart
        self.play_speech(FadeIn(self.title), FadeIn(self.chart.base), run_time=0.3)
        self._grow_results(self.chart)
        self.play_speech(Indicate(self.chart.bars["mixup"], color=MIXUP,
                                  scale_factor=1.025), run_time=0.4)
        self._hold_to(16)
        # Keep the unspoken values visible into the summary sentence for reading.

    def _summarize(self):
        self._hold_to(17)
        self.summary = ResultSummary(self.results)
        heading_y = (self.header.get_bottom()[1] + self.summary.cards.get_top()[1]) / 2
        self.play_speech(FadeOut(self.chart.all), FadeOut(self.setup),
                         Transform(self.title, label("Experimental Results", 30)
                                   .move_to([0, heading_y, 0])),
                         Transform(self.legend, method_legend(y=heading_y)),
                         Transform(self.source, result_source()),
                         FadeIn(self.summary.cards), run_time=0.5)
        self._hold_to(18)
        self.play_speech(FadeIn(self.summary.message),
                         Indicate(self.summary.values["mixup"], color=MIXUP,
                                  scale_factor=1.04), run_time=0.45)
        self._hold_to(19)
        self._hold_to(20)
        self.play_speech(Indicate(self.summary.message, color=ACCENT,
                                  scale_factor=1.025), run_time=0.6)

    def _outgoing_handoff(self):
        self._hold_to(21)  # Measured WAV end, never an estimated speech timestamp.
        next_header = label("5.2   BEHAVIOR BETWEEN TRAINING SAMPLES", 20)
        next_header.to_corner(UP + LEFT, buff=0.45)
        self.play_speech(FadeOut(self.summary.all), FadeOut(self.title),
                         FadeOut(self.source), Transform(self.header, next_header),
                         Transform(self.legend, method_legend(y=2.75)),
                         run_time=0.55)
        # method_legend(y=2.75) and header exactly match Scene11's opening.
        self._hold_to(22)
