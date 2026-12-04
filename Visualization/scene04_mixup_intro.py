"""Scene 04 / 2.2 — Introduce Mixup using the existing audio and subtitles."""

from manim import (
    Create, FadeIn, FadeOut, Indicate, LEFT, ReplacementTransform, RIGHT,
    Transform, UP, VGroup, Write,
)

from mixup_visuals.augmentation_visuals import mixup_handoff
from mixup_visuals.mixup_intro import (
    DataModalities, INPUT_LAYOUT, MixupDiagram, image_mix_arrows,
)
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import ACCENT, BACKGROUND, MUTED, label


class Scene04MixupIntro(NarratedScene):
    """Show mixed pixels and labels before introducing mathematical notation."""

    NOMINAL_TIMES = (0, 7, 13, 17, 26, 34, 37, 42, 45)

    def construct(self):
        narration = self.prepare_narration(4)
        if narration.audio_path:
            if len(narration.paragraphs) != 7 or len(narration.sentences) != 8:
                raise ValueError(
                    "Scene 04 needs seven paragraph and eight sentence timestamps "
                    "from its existing voiceover"
                )
            paragraphs = narration.paragraphs
            actual_times = (
                0, paragraphs[1]["start"], paragraphs[2]["start"],
                paragraphs[3]["start"], paragraphs[4]["start"],
                narration.sentences[5]["start"], paragraphs[5]["start"],
                paragraphs[6]["start"], narration.duration,
            )
        else:
            actual_times = self.NOMINAL_TIMES
        self.configure_timeline(self.NOMINAL_TIMES, actual_times)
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
        header = label("04 / 2.2   INTRODUCING MIXUP", 20, MUTED)
        header.to_corner(UP + LEFT, buff=0.45)
        self.headline = label("Combine samples from different classes?", 30)
        self.headline.move_to([0, 2.94, 0])
        self.paper = label("Zhang et al., ICLR 2018", 17, MUTED).move_to([0, 2.22, 0])
        source = label("CIFAR-10 · Krizhevsky, 2009", 14, MUTED)
        source.move_to([0, -2.72, 0])
        illustration = label("Illustration / Minh họa", 14, MUTED)
        illustration.move_to([5.4, -2.83, 0])
        self.handoff = mixup_handoff()
        self.diagram = MixupDiagram()
        self.full_center = self.diagram.group.get_center().copy()
        self.add(header, self.headline, source, illustration, self.handoff)

    def _introduce_mixup(self):
        operators = VGroup(self.handoff[1], self.handoff[3], self.handoff[4])
        self.play(FadeOut(operators),
                  ReplacementTransform(self.handoff[0], self.diagram.cat),
                  ReplacementTransform(self.handoff[2], self.diagram.dog),
                  Transform(self.headline, label("mixup", 44).move_to(self.headline)),
                  FadeIn(self.paper), run_time=1.6)
        self._hold_to(7)

    def _combine_inputs(self):
        self.note = label("Combine two samples", 26, ACCENT).move_to([0, -2.13, 0])
        self.play(Create(self.diagram.input_arrows), FadeIn(self.note), run_time=0.7)
        self.play(FadeIn(self.diagram.result), run_time=1.0)
        self.play(self.diagram.weight.animate.set_value(0.5), run_time=1.6)
        self._hold_to(13)

    def _show_image_example(self):
        self.play(self.diagram.weight.animate.set_value(0.25), run_time=1.2)
        self.play(self.diagram.weight.animate.set_value(0.5), run_time=1.2)
        self._hold_to(17)

    def _combine_labels(self):
        self.play(Create(self.diagram.label_arrows), FadeIn(self.diagram.bar),
                  Write(self.diagram.mix_caption),
                  Transform(self.note, label("Mix inputs + labels", 26, ACCENT)
                            .move_to(self.note)), run_time=1.1)
        self.play(self.diagram.weight.animate.set_value(0.7), run_time=2.2)
        self.play(self.diagram.weight.animate.set_value(0.35), run_time=2.2)
        self.play(self.diagram.weight.animate.set_value(0.5), run_time=1.3)
        self._hold_to(26)

    def _show_data_types(self):
        self.modalities = DataModalities()
        self.add(self.diagram.group)
        self.play(FadeOut(self.note),
                  self.diagram.group.animate.scale(0.62).move_to([0, 1.4, 0]),
                  self.paper.animate.to_corner(UP + RIGHT, buff=0.45), run_time=1.1)
        self.play(FadeIn(self.modalities.keyword), run_time=0.6)
        # These onsets map to the spoken list of images, audio and tabular data.
        for index, onset in enumerate((31.5, 32.1, 33.0)):
            self._hold_to(onset)
            self.play(Create(self.modalities.arrows[index]),
                      FadeIn(self.modalities.icons[index]),
                      FadeIn(self.modalities.captions[index]),
                      Create(self.modalities.checks[index]), run_time=0.4)
        self._hold_to(34)

    def _name_data_agnostic(self):
        self._hold_to(34.85)
        self.play(Transform(self.modalities.keyword,
                            label("Data-agnostic", 31, ACCENT)
                            .move_to(self.modalities.keyword)), run_time=0.65)
        self.play(Indicate(self.modalities.keyword, color=ACCENT, scale_factor=1.07),
                  run_time=0.65)
        self._hold_to(37)

    def _learn_between_samples(self):
        self.add(self.modalities.group)
        self.play(FadeOut(self.modalities.group),
                  self.diagram.group.animate.scale(1 / 0.62).move_to(self.full_center),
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
