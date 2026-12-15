"""Scene 04 / 2.2 — Introduce Mixup using final English word boundaries."""

from manim import (
    AnimationGroup, ApplyMethod, Create, FadeIn, FadeOut, Indicate, LEFT, ReplacementTransform,
    RIGHT, Succession, Transform, UP, VGroup, Wait, Write,
)

from mixup_visuals.augmentation_visuals import mixup_handoff
from mixup_visuals.english_sync import configure_english_timeline, hold_phrase
from mixup_visuals.mixup_intro import (
    DataModalities, INPUT_LAYOUT, MixupDiagram, image_mix_arrows, pulse_card,
)
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import ACCENT, BACKGROUND, MIXUP, MUTED, label


class Scene04MixupIntro(NarratedScene):
    """Show mixed pixels and labels before introducing mathematical notation."""

    NOMINAL_TIMES = (0, 7, 13, 17, 26, 34, 37, 42, 45)

    def construct(self):
        narration = self.prepare_narration(4)
        configure_english_timeline(self, self.NOMINAL_TIMES, (
            "Instead of transforming individual samples", "For instance",
            "The key idea", "This linear combination", "In other words",
            "The model learns", "So how exactly",
        ))
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self._add_chrome()
        self._introduce_mixup()
        self._combine_inputs()
        self._show_image_example()
        self._combine_labels()
        self._show_data_types()
        self._name_data_agnostic()
        self._learn_between_samples()
        self._transition()

    def _add_chrome(self):
        header = label("2.2   INTRODUCING MIXUP", 20)
        header.to_corner(UP + LEFT, buff=0.45)
        self.headline = label("Combine samples from different classes?", 30)
        self.headline.move_to([0, 2.94, 0])
        self.paper = label("Zhang et al., ICLR 2018", 17, MUTED).move_to([0, 2.22, 0])
        self.source = label("CIFAR-10 · Krizhevsky, 2009", 14, MUTED)
        self.source.move_to([0, -2.72, 0])
        self.handoff = mixup_handoff()
        self.diagram = MixupDiagram()
        self.full_center = self.diagram.group.get_center().copy()
        self.add(header, self.headline, self.source, self.handoff)

    def _introduce_mixup(self):
        operators = VGroup(self.handoff[1], self.handoff[3], self.handoff[4])
        self.play(FadeOut(operators),
                  ReplacementTransform(self.handoff[0], self.diagram.cat),
                  ReplacementTransform(self.handoff[2], self.diagram.dog),
                  Transform(self.headline, label("mixup", 44, MIXUP).move_to(self.headline)),
                  FadeIn(self.paper), run_time=1.6)
        hold_phrase(self, "called Mixup", 5.6)
        self.play(Indicate(self.headline, color=ACCENT, scale_factor=1.05), run_time=0.4)
        self._hold_to(7)

    def _combine_inputs(self):
        self.note = label("Combine two samples", 26, ACCENT).move_to([0, -2.13, 0])
        self.play(Create(self.diagram.input_arrows), FadeIn(self.note), run_time=0.7)
        hold_phrase(self, "creates new training examples", 8.8)
        self.play(FadeIn(self.diagram.result), run_time=0.7)
        self.play(self.diagram.weight.animate.set_value(0.5), run_time=1.0)
        self._hold_to(13)

    def _show_image_example(self):
        # Pulse the complete source cards at their spoken names while the
        # original blend-weight animation continues on the same timeline.
        cat_pulse = self._image_phrase_pulse(self.diagram.cat, "a cat image", (1.15, 1.59))
        dog_pulse = self._image_phrase_pulse(self.diagram.dog, "a dog image", (1.76, 2.20))
        sweep_duration = max(2.4, cat_pulse.run_time, dog_pulse.run_time)
        sequence = AnimationGroup(
            Succession(
                ApplyMethod(self.diagram.weight.set_value, 0.25, run_time=sweep_duration / 2),
                ApplyMethod(self.diagram.weight.set_value, 0.5, run_time=sweep_duration / 2),
            ),
            cat_pulse, dog_pulse,
            lag_ratio=0,
        )
        self.play_speech(sequence, run_time=sequence.max_end_time)
        self._hold_to(17)

    def _image_phrase_pulse(self, card, phrase, fallback):
        """Schedule an opacity pulse using the final English acoustic span."""
        onset, end = fallback
        if self.voiceover_track.audio_path:
            start, finish = self.phrase_span(phrase)
            beat_start = self.time - self._narration_origin
            onset, end = start - beat_start, finish - beat_start
            if onset < -0.001:
                raise ValueError(f"The {phrase!r} card pulse missed its English onset")
            onset = max(0, onset)
        return Succession(Wait(onset), pulse_card(card, run_time=end - onset))

    def _combine_labels(self):
        delay = 4.0
        if self.voiceover_track.audio_path:
            delay = self.phrase_time("their corresponding labels") - (self.time - self._narration_origin)
        available = self.narration_time(26) - (self.time - self._narration_origin)
        weight_duration = min(4.6, available - 0.1)
        sequence = AnimationGroup(
            Succession(
                ApplyMethod(self.diagram.weight.set_value, 0.7, run_time=weight_duration * 0.4),
                ApplyMethod(self.diagram.weight.set_value, 0.35, run_time=weight_duration * 0.35),
                ApplyMethod(self.diagram.weight.set_value, 0.5, run_time=weight_duration * 0.25),
            ),
            Succession(Wait(delay), AnimationGroup(
                Create(self.diagram.label_arrows), FadeIn(self.diagram.bar),
                Write(self.diagram.mix_caption),
                Transform(self.note, label("Mix inputs + labels", 26, ACCENT).move_to(self.note)),
                run_time=0.5,
            )), lag_ratio=0,
        )
        self.play_speech(sequence, run_time=sequence.max_end_time)
        self._hold_to(26)

    def _show_data_types(self):
        self.modalities = DataModalities()
        self.add(self.diagram.group)
        self.play(FadeOut(self.note),
                  self.diagram.group.animate.scale(0.62).move_to([0, 1.4, 0]),
                  self.source.animate.move_to([0, -2.98, 0]),
                  self.paper.animate.to_corner(UP + RIGHT, buff=0.45), run_time=1.1)
        self.play(FadeIn(self.modalities.keyword), run_time=0.6)
        # These onsets map to the spoken list of images, audio and tabular data.
        for index, (phrase, onset) in enumerate(zip(("images", "audio", "tabular data"), (31.5, 32.1, 33.0))):
            hold_phrase(self, phrase, onset)
            self.play(Create(self.modalities.arrows[index]),
                      FadeIn(self.modalities.icons[index]),
                      FadeIn(self.modalities.captions[index]),
                      Create(self.modalities.checks[index]), run_time=0.2)
        self._hold_to(34)

    def _name_data_agnostic(self):
        hold_phrase(self, "data-agnostic", 34.85)
        self.play(Transform(self.modalities.keyword,
                            label("Data-agnostic", 31, ACCENT)
                            .move_to(self.modalities.keyword)), run_time=0.25)
        self.play(Indicate(self.modalities.keyword, color=ACCENT, scale_factor=1.07),
                  run_time=0.25)
        self._hold_to(37)

    def _learn_between_samples(self):
        self.add(self.modalities.group)
        self.play(FadeOut(self.modalities.group),
                  self.diagram.group.animate.scale(1 / 0.62).move_to(self.full_center),
                  self.source.animate.move_to([0, -2.72, 0]),
                  self.paper.animate.move_to([0, 2.22, 0]), run_time=0.9)
        self.note = label("Learn between samples", 26, ACCENT).move_to([0, -2.13, 0])
        self.play(Write(self.note), run_time=0.5)
        self.play(self.diagram.weight.animate.set_value(0.7), run_time=1.2)
        self.play(self.diagram.weight.animate.set_value(0.4), run_time=1.2)
        self.play(self.diagram.weight.animate.set_value(0.7), run_time=0.6)
        self._hold_to(42)

    def _transition(self):
        cat_position, mixed_position, dog_position = INPUT_LAYOUT
        cat_target, dog_target = self.diagram.cat.copy(), self.diagram.dog.copy()
        cat_target.shift(cat_position - cat_target[0].get_center())
        dog_target.shift(dog_position - dog_target[0].get_center())
        result_target = self.diagram.result.copy().move_to(mixed_position)
        arrows_target = image_mix_arrows(cat_target[0], result_target[0], dog_target[0])
        self.play(FadeOut(self.note), FadeOut(self.diagram.labels), run_time=0.5)
        self.play(self.diagram.cat.animate.move_to(cat_target),
                  self.diagram.dog.animate.move_to(dog_target),
                  self.diagram.result.animate.move_to(result_target),
                  Transform(self.diagram.input_arrows, arrows_target), run_time=1.0)
        self._hold_to(45)
