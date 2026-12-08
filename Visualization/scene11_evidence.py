"""Scene 11 / 5.2 — simultaneous Figure 2 charts with direct midpoint evidence."""
from manim import FadeIn, FadeOut, Indicate, LEFT, Transform, UP

from mixup_visuals.components import image_card
from mixup_visuals.evidence_visuals import method_legend
from mixup_visuals.figure2_paper import (
    EVIDENCE_MIXUP, MIDPOINT, PaperEvidencePanel,
    figure2_source, load_figure2_data, midpoint_comparison,
)
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import BACKGROUND, HIGHLIGHT_COLOR, MUTED, label


def evidence_beats(series):
    """Relative-reduction speech triggers use the same data as the callouts."""
    miss = midpoint_comparison(series, "miss_rate_pct")
    gradient = midpoint_comparison(series, "grad_norm")
    return (
        "On CIFAR-10",
        "At lambda equals 0.5",
        "predictions outside the two source classes",
        f"approximately {miss.relative_reduction_pct:.0f} percent",
        "The loss gradient norm",
        f"approximately {gradient.relative_reduction_pct:.0f} percent",
        "Together, these results support",
        "more stable behavior",
    )


def evidence_legend(y):
    """Smaller local labels; the shared legend and other scenes keep their size."""
    legend = method_legend(y=y)
    for item in legend:
        item[1].scale(16 / 19)
    legend[1].set_color(EVIDENCE_MIXUP)
    return legend


class Scene11Evidence(NarratedScene):
    CAPTION_FONT_SIZE = 17
    CAPTION_Y = -3.53
    HANDOFF_START = 23.6
    INACTIVE_CURVE_OPACITY = 0.55

    # IDs, not seconds. Speech anchors resolve against the final recording;
    # the final two boundaries reserve the existing 0.6-second handoff.
    NOMINAL_TIMES = tuple(range(12))
    # Offline previews mirror this recording; voiced scenes always resolve
    # their anchors from its signed word alignment instead of these constants.
    SILENT_TIMES = (0, 0.079541, 6.022708, 8.659083, 10.943166, 14.284083,
                    16.795458, 18.852291, 20.738625, 23.472, 23.6, 24.2)
    BEAT_EFFECTS = (
        "Reveal both fixed side-by-side Figure 2 charts, CIFAR-10, legend and source together",
        "Focus miss rate, dim only the right curves and reveal the fixed lambda 0.50 probe",
        "Reveal both data-derived miss-rate values and their midpoint difference arrow",
        "Reveal the relative miss-rate reduction and emphasize its Mixup marker",
        "Focus gradient norm, retain left results and reveal its same-lambda comparison",
        "Reveal the relative gradient-norm reduction and emphasize its Mixup marker",
        "Restore both curves while keeping both quantitative comparisons visible",
        "Show the stability takeaway and retain both graphs until the handoff",
    )

    def construct(self):
        self.series, self.metadata = load_figure2_data()
        self.BEATS = evidence_beats(self.series)
        narration = self.prepare_narration(11)
        if narration.audio_path:
            if narration.duration >= self.HANDOFF_START:
                raise ValueError("Scene11 narration must finish before its 23.6s handoff")
            actual = (0, *(self.phrase_time(phrase) for phrase in self.BEATS),
                      narration.duration, self.HANDOFF_START, self.video_duration)
        else:
            actual = self.SILENT_TIMES
        self.configure_timeline(self.NOMINAL_TIMES, actual)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)

        # Reconstruct Scene 10's actual outgoing frame before the entry effect.
        self.header = label("5.2   BEHAVIOR BETWEEN TRAINING SAMPLES", 20)
        self.header.to_corner(UP + LEFT, buff=0.45)
        self.legend = method_legend(y=2.75)
        self.add(self.header, self.legend)
        self._introduce_experiment()
        self._compare_miss_rate()
        self._compare_gradient()
        self._summarize()
        self._handoff()

    def _introduce_experiment(self):
        self.miss = PaperEvidencePanel("miss_rate_pct", -3.35, self.series,
                                       self.metadata, show_detail=False)
        self.gradient = PaperEvidencePanel("grad_norm", 3.35, self.series,
                                           self.metadata, show_detail=False)
        for panel in (self.miss, self.gradient):
            panel.weight.set_value(MIDPOINT)
            panel.update_probe()
            panel.stop_probe()
        self.headline = label("Empirical Evidence on CIFAR-10", 24).move_to([0, 2.89, 0])
        self.definition = label("Miss = outside the two source classes", 16, MUTED)
        self.definition.move_to([-3.35, 1.99, 0])
        self.sensitivity = label("Sensitivity of loss to input changes", 16, MUTED)
        self.sensitivity.move_to([3.35, 1.99, 0])
        self.source = figure2_source()
        compact_header = label("5.2   BEHAVIOR BETWEEN TRAINING SAMPLES", 16)
        compact_header.to_corner(UP + LEFT, buff=0.45)
        self._hold_to(1)
        self.play_speech(
            Transform(self.header, compact_header),
            Transform(self.legend, evidence_legend(y=3.5)),
            FadeIn(self.headline), FadeIn(self.definition), FadeIn(self.sensitivity),
            FadeIn(self.miss.base), FadeIn(self.miss.curves), FadeIn(self.miss.gap),
            FadeIn(self.gradient.base), FadeIn(self.gradient.curves), FadeIn(self.gradient.gap),
            FadeIn(self.source), run_time=0.6,
        )

    def _compare_miss_rate(self):
        self._hold_to(2)
        self.play_speech(
            self.gradient.curves.animate.set_stroke(opacity=self.INACTIVE_CURVE_OPACITY),
            FadeIn(self.miss.probe), run_time=0.3,
        )
        self._hold_to(3)
        self.play_speech(FadeIn(self.miss.comparison), run_time=0.25)
        self._hold_to(4)
        self.play_speech(
            FadeIn(self.miss.result_group),
            Indicate(self.miss.markers[1], color=EVIDENCE_MIXUP, scale_factor=1.15),
            run_time=0.35,
        )

    def _compare_gradient(self):
        self._hold_to(5)
        self.play_speech(
            self.miss.curves.animate.set_stroke(opacity=self.INACTIVE_CURVE_OPACITY),
            self.gradient.curves.animate.set_stroke(opacity=1),
            FadeIn(self.gradient.probe), FadeIn(self.gradient.comparison), run_time=0.3,
        )
        self._hold_to(6)
        self.play_speech(
            FadeIn(self.gradient.result_group),
            Indicate(self.gradient.markers[1], color=EVIDENCE_MIXUP, scale_factor=1.15),
            run_time=0.35,
        )

    def _summarize(self):
        self._hold_to(7)
        self.play_speech(self.miss.curves.animate.set_stroke(opacity=1),
                         self.gradient.curves.animate.set_stroke(opacity=1), run_time=0.3)
        self._hold_to(8)
        self.takeaway = label("More stable behavior between training samples", 20, HIGHLIGHT_COLOR)
        self.takeaway.move_to([0, -2.85, 0])
        self.play_speech(FadeIn(self.takeaway), run_time=0.4)

    def _handoff(self):
        self._hold_to(9)  # Keep both charts through the final spoken word.
        self._hold_to(10)  # Keep the conclusion until the 23.6-second handoff.
        self.cat, self.dog = image_card("cat"), image_card("dog")
        for card, x in ((self.cat, -4.05), (self.dog, 4.05)):
            card[2].scale(14 / 17)
            card.shift([x-card[0].get_x(), 0.7-card[0].get_y(), 0])
        self.play_speech(
            FadeOut(self.miss.all), FadeOut(self.gradient.all),
            FadeOut(self.legend), FadeOut(self.source), FadeOut(self.takeaway),
            FadeOut(self.header), FadeOut(self.headline),
            FadeOut(self.definition), FadeOut(self.sensitivity),
            FadeIn(self.cat), FadeIn(self.dog), run_time=0.6,
        )
        self._hold_to(11)
