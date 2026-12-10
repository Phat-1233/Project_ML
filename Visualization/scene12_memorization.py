"""Scene 12 / 5.2 — Memorization of Corrupted Labels, our 80% reproduction."""

from manim import FadeIn, FadeOut, GrowFromEdge, Indicate, LEFT, Transform, UP, config, smooth

from mixup_visuals.corrupted_labels import (
    IMAGE_SOURCE_TEXT, MemorizationComparison, MemorizationResultHighlight, handoff_cards,
    load_corrupted_results, training_grid,
)
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import BACKGROUND, ERROR_COLOR, MIXUP, MUTED, label


class Scene12Memorization(NarratedScene):
    CAPTION_FONT_SIZE = 17
    RESULT_HOLD_SECONDS = 0.5

    # Beat IDs, not seconds. Every voiced onset comes from the final WAV.
    BEATS = (
        "What happens",
        "training labels themselves are wrong",
        "In our experiment",
        "eighty percent",
        "ERM achieved",
        "1.04 percent",
        "yet its final test error reached",
        "73.71 percent",
        "Mixup resisted memorizing",
        "30.51 percent",
        "Memorizing training labels",
        "is not the same as",
        "learning patterns that generalize",
    )
    NOMINAL_TIMES = tuple(range(16))

    def construct(self):
        narration = self.prepare_narration(12)
        if narration.audio_path:
            actual = (0, *(self.phrase_time(phrase) for phrase in self.BEATS),
                      narration.duration, self.video_duration)
        else:
            speech_end = self.video_duration - self.RESULT_HOLD_SECONDS
            actual = (*[index * speech_end / self.NOMINAL_TIMES[-2]
                        for index in self.NOMINAL_TIMES[:-1]], self.video_duration)
        self.configure_timeline(self.NOMINAL_TIMES, actual)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self.results = load_corrupted_results()
        self._introduce_corruption()
        self._show_eighty_percent()
        self._compare_results()
        self._hold_final_frame()

    def _introduce_corruption(self):
        self.incoming = handoff_cards()
        self.cat, self.dog = self.incoming
        self.add(self.cat, self.dog)
        self.header = label("5.2   MEMORIZATION OF CORRUPTED LABELS", 16)
        self.header.to_corner(UP + LEFT, buff=0.45)
        self.headline = label("Memorization of Corrupted Labels", 24).move_to([0, 2.77, 0])
        self.image_source = label(IMAGE_SOURCE_TEXT, 15, MUTED).move_to([0, -2.95, 0])
        self._hold_to(1)
        self.play_speech(FadeIn(self.header), FadeIn(self.headline), FadeIn(self.image_source),
                         FadeOut(self.dog), self.cat.animate.scale(1.8).shift([4.05, 0, 0]),
                         run_time=0.55)
        self.corrupted_note = label("Corrupted label", 23, ERROR_COLOR).move_to([0, -1.25, 0])
        self._hold_to(2)
        wrong_label = label("Dog", 17 * 1.8, ERROR_COLOR).move_to(self.cat[2])
        self.play_speech(Transform(self.cat[2], wrong_label),
                         self.cat[0].animate.set_stroke(ERROR_COLOR),
                         FadeIn(self.corrupted_note), run_time=0.4)

    def _show_eighty_percent(self):
        self._hold_to(3)
        self.samples, self.wrong_labels = training_grid()
        self.illustration_note = label("Illustrative training samples", 17, MUTED).move_to([0, 2.17, 0])
        # Move the existing image into slot zero. Only label/frame geometry
        # changes: never Transform an image into a different sample's pixels.
        first = self.samples[0]
        first_image = self.cat[1]
        self.play_speech(
            Transform(self.cat[0], first[0]),
            first_image.animate.set_height(first[1].height).move_to(first[1]),
            Transform(self.cat[2], first[2]),
            FadeOut(self.corrupted_note), FadeIn(self.illustration_note),
            *(FadeIn(card) for card in self.samples[1:]), run_time=0.55)
        self.samples.submobjects[0] = self.cat
        self.corruption_rate = label("80% Label Corruption", 29, ERROR_COLOR).move_to([0, -2.24, 0])
        self.protocol_note = label("Random relabeling can retain the original class", 16, MUTED)
        self.protocol_note.move_to([0, -2.63, 0])
        self._hold_to(4)
        self.play_speech(
            *(Transform(self.samples[index][2], target) for index, target in self.wrong_labels.items()),
            *(self.samples[index][0].animate.set_stroke(ERROR_COLOR) for index in self.wrong_labels),
            FadeIn(self.corruption_rate), FadeIn(self.protocol_note), run_time=0.45)

    def _compare_results(self):
        self._hold_to(5)
        self.comparison = MemorizationComparison(self.results)
        self.play_speech(FadeOut(self.samples), FadeOut(self.illustration_note),
                         FadeOut(self.corruption_rate), FadeOut(self.protocol_note),
                         FadeOut(self.image_source), FadeIn(self.comparison.base),
                         FadeIn(self.comparison.training_base), FadeIn(self.comparison.source), run_time=0.5)
        self._hold_to(6)
        self._reveal(self.comparison.training["ERM"], self.comparison.interpretations["ERM"])
        self._hold_to(7)
        self.play_speech(FadeIn(self.comparison.test_base), run_time=0.3)
        self._hold_to(8)
        self._reveal(self.comparison.test["ERM"])
        self._hold_to(9)
        self._reveal(self.comparison.training["Mixup"], self.comparison.interpretations["Mixup"])
        self._hold_to(10)
        self._reveal(self.comparison.test["Mixup"])
        self._hold_to(11)
        self._highlight_results()

    def _highlight_results(self):
        self.highlight = MemorizationResultHighlight(self.results)
        title = self.highlight.title
        title.scale(22 / self.highlight.TITLE_SIZE).move_to(self.comparison.takeaway)
        # Reserve a little breathing room before each next acoustic onset.
        first = self.narration_time(12) - self.narration_time(11)
        self.play_speech(FadeIn(title), run_time=first * 0.16)
        self.comparison.all.remove(self.comparison.takeaway)
        self.play_speech(
            FadeOut(self.comparison.all), FadeOut(self.header), FadeOut(self.headline),
            title.animate.scale(self.highlight.TITLE_SIZE / 22).move_to([0, self.highlight.TITLE_Y, 0]),
            FadeIn(self.highlight.base), FadeIn(self.highlight.columns["ERM"].all),
            run_time=first * 0.28, rate_func=smooth)
        erm = self.highlight.columns["ERM"]
        self.play_speech(erm.tracker.animate.set_value(erm.mean),
                         Indicate(self.highlight.memorization, color=MIXUP, scale_factor=1.035),
                         run_time=first * 0.44, rate_func=smooth)
        erm.finish()

        self._hold_to(12)
        second = self.narration_time(13) - self.narration_time(12)
        mixup = self.highlight.columns["Mixup"]
        self.play_speech(FadeIn(mixup.all), run_time=second * 0.2)
        self.play_speech(mixup.tracker.animate.set_value(mixup.mean),
                         Indicate(self.highlight.not_equal, color=MIXUP, scale_factor=1.14),
                         run_time=second * 0.68, rate_func=smooth)
        mixup.finish()

        self._hold_to(13)
        third = self.narration_time(14) - self.narration_time(13)
        self.play_speech(
            Indicate(self.highlight.generalization, color=MIXUP, scale_factor=1.035),
            Indicate(mixup.method_name, color=MIXUP, scale_factor=1.08),
            FadeIn(self.highlight.reduction, scale=0.94),
            FadeIn(self.highlight.explanation), FadeIn(self.highlight.context),
            run_time=third * 0.45, rate_func=smooth)
        self.remove(erm.tracker, mixup.tracker)

    def _reveal(self, metric, interpretation=None):
        animations = [GrowFromEdge(metric.bar, LEFT), FadeIn(metric.value)]
        if interpretation is not None:
            animations.append(FadeIn(interpretation))
        self.play_speech(*animations, run_time=0.45)

    def _hold_final_frame(self):
        self._hold_to(14)  # Actual decoded WAV end; preserve all existing captions/audio.
        frames = (round((self._narration_origin + self.video_duration) * config.frame_rate)
                  - round(self.time * config.frame_rate))
        # Leave the completed result card on screen until the cut to Scene13.
        self.wait(frames / config.frame_rate + 1e-8, frozen_frame=True)
