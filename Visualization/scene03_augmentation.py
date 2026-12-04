"""Scene 03 / 2.1 — From Data Augmentation to Mixup, with existing narration."""

from manim import (
    Create, DEGREES, FadeIn, FadeOut, Indicate, LEFT, PI,
    ReplacementTransform, RIGHT, Rotate, RoundedRectangle, Transform,
    TransformFromCopy, UP, VGroup, Write,
)

from mixup_visuals.augmentation_visuals import (
    AugmentationRow, CAUTION, SUCCESS, expert_icon, flip_image, mixup_handoff,
    outcome_mark, rotation_indicator, transform_choices, xray_card,
)
from mixup_visuals.components import image_card
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.theme import ACCENT, BACKGROUND, CAT, MUTED, label


class Scene03Augmentation(NarratedScene):
    """Label-preserving transforms motivate a question about different classes."""

    NOMINAL_TIMES = (0, 5, 13, 17, 25, 31, 38, 45)

    def construct(self):
        narration = self.prepare_narration(3)
        if narration.audio_path:
            if len(narration.paragraphs) != 6 or len(narration.sentences) != 7:
                raise ValueError(
                    "Scene 03 needs six paragraph and seven sentence timestamps "
                    "from its existing voiceover"
                )
            paragraphs = narration.paragraphs
            actual_times = (
                0, paragraphs[1]["start"], paragraphs[2]["start"],
                narration.sentences[3]["start"], paragraphs[3]["start"],
                paragraphs[4]["start"], paragraphs[5]["start"], narration.duration,
            )
        else:
            actual_times = self.NOMINAL_TIMES
        self.configure_timeline(self.NOMINAL_TIMES, actual_times)
        self.camera.background_color = BACKGROUND
        self._add_captions(narration.cues)
        self._add_chrome()
        self._introduce_augmentation()
        self._augment_cat()
        self._compare_domains()
        self._rotate_examples()
        self._explain_expertise()
        self._same_class()
        self._transition()

    def _add_chrome(self):
        header = label("03 / 2.1   FROM DATA AUGMENTATION TO MIXUP", 20, MUTED)
        header.to_corner(UP + LEFT, buff=0.45)
        self.headline = label("Data Augmentation", 34).move_to([0, 2.94, 0])
        self.source = label("CIFAR-10 · Krizhevsky, 2009", 14, MUTED)
        self.source.move_to([0, -2.72, 0])
        illustration = label("Illustration / Minh họa", 14, MUTED)
        illustration.move_to([5.4, -2.83, 0])
        # Reconstruct the unchanged canonical Cat from the Scene 02 final frame.
        self.opening_cat = image_card("cat").scale(1.3).move_to([0, -0.15, 0])
        self.add(header, self.source, illustration, self.opening_cat)

    def _introduce_augmentation(self):
        self.row = AugmentationRow()
        self.intro_note = label("Improve generalization", 25, ACCENT)
        self.intro_note.move_to([0, -2.12, 0])
        self.play(FadeIn(self.headline), run_time=0.6)
        self.play(ReplacementTransform(self.opening_cat, self.row.original),
                  FadeIn(self.row.operations[0]), FadeIn(self.intro_note), run_time=1.1)
        self._hold_to(5)

    def _augment_cat(self):
        self.play(FadeOut(self.intro_note), Create(self.row.links), run_time=0.7)
        for index, card in enumerate(self.row.variants):
            self.play(TransformFromCopy(self.row.original, card),
                      FadeIn(self.row.operations[index + 1]), run_time=0.45)
            image = card[1]
            animation = (
                flip_image(image) if index == 0 else
                Rotate(image, angle=15 * DEGREES) if index == 1 else
                image.animate.scale(0.85)
            )
            self.play(animation, run_time=0.65)
        self.preserved = label("New images · Same Cat label", 25, CAT)
        self.preserved.move_to([0, -2.12, 0])
        self._hold_to(11)
        self.play(Write(self.preserved), run_time=0.6)
        self._hold_to(13)

    def _compare_domains(self):
        self.play(FadeOut(self.row.variants), FadeOut(self.row.operations),
                  FadeOut(self.row.links), FadeOut(self.preserved),
                  self.row.original.animate.move_to([-3.3, 0.25, 0]),
                  Transform(self.headline,
                            label("Does every transform preserve the target?", 30)
                            .move_to(self.headline)), run_time=0.8)
        self.cat = self.row.original
        # Leave enough inset for the full 180° animation to remain in the frame.
        self.cat[1].scale(0.85)
        self.xray = xray_card().move_to([3.3, 0.25, 0])
        self.task_labels = VGroup(
            label("Cat classification", 23, CAT).move_to([-3.3, 1.94, 0]),
            label("Orientation-sensitive task", 23, ACCENT).move_to([3.3, 1.94, 0]),
        )
        self.play(FadeIn(self.xray), FadeIn(self.task_labels), run_time=0.7)
        self._hold_to(17)

    def _rotate_examples(self):
        self.rotations = VGroup(rotation_indicator(self.cat[0]),
                                rotation_indicator(self.xray[0]))
        self.play(Create(self.rotations), run_time=0.6)
        # Only the image/artwork rotates; frames, task titles and labels stay upright.
        self.play(Rotate(self.cat[1], angle=PI), Rotate(self.xray[1], angle=PI),
                  run_time=2.4)
        self.outcomes = VGroup(
            VGroup(outcome_mark(accepted=True), label("Still Cat", 22, SUCCESS))
            .arrange(RIGHT, buff=0.2).move_to([-3.3, -1.65, 0]),
            VGroup(outcome_mark(accepted=False), label("Orientation target changes", 22, CAUTION))
            .arrange(RIGHT, buff=0.2).move_to([3.3, -1.65, 0]),
        )
        self.domain_note = label("The valid transform depends on the task", 24, ACCENT)
        self.domain_note.move_to([0, -2.22, 0])
        self.play(Create(self.outcomes[0][0]), FadeIn(self.outcomes[0][1]), run_time=0.4)
        self._hold_to(22)
        self.play(Create(self.outcomes[1][0]), FadeIn(self.outcomes[1][1]),
                  FadeIn(self.domain_note), run_time=0.6)
        self._hold_to(25)

    def _explain_expertise(self):
        self.play(FadeOut(self.task_labels), FadeOut(self.rotations),
                  FadeOut(self.outcomes), FadeOut(self.domain_note),
                  self.cat.animate.scale(0.64).move_to([-4.7, 0.25, 0]),
                  self.xray.animate.scale(0.64).move_to([-2.4, 0.25, 0]),
                  Transform(self.headline, label("Choose transforms for the task", 30)
                            .move_to(self.headline)), run_time=0.8)
        self.principles = VGroup(
            label("Dataset-dependent", 27, ACCENT).move_to([-3.55, 1.85, 0]),
            label("Requires expert knowledge", 27, ACCENT).move_to([3.1, 1.85, 0]),
        )
        self.expert = expert_icon().move_to([1.25, 0.35, 0])
        self.choices = transform_choices().move_to([4.1, 0.20, 0])
        self.expert_note = label("Which transforms preserve the target?", 20, MUTED)
        self.expert_note.move_to([3.1, -1.48, 0])
        self.play(Write(self.principles[0]), run_time=0.7)
        self.play(FadeIn(self.expert), FadeIn(self.choices),
                  Write(self.principles[1]), FadeIn(self.expert_note), run_time=1.2)
        self._hold_to(31)

    def _same_class(self):
        self.play(FadeOut(self.cat), FadeOut(self.xray), FadeOut(self.principles),
                  FadeOut(self.expert), FadeOut(self.choices), FadeOut(self.expert_note),
                  Transform(self.headline, label("Variants of one sample", 30)
                            .move_to(self.headline)), run_time=0.7)
        self.row = AugmentationRow(transformed=True)
        self.same_class_frame = RoundedRectangle(
            width=12.0, height=3.82, corner_radius=0.20,
            stroke_color=CAT, stroke_width=1.5, stroke_opacity=0.7,
        ).move_to([-0.15, 0.13, 0])
        self.same_class_note = label("Same class", 27, CAT).move_to([0, -2.19, 0])
        self.play(FadeIn(self.row.group), Create(self.same_class_frame),
                  Write(self.same_class_note), run_time=0.9)
        self.play(*[Indicate(card[2], color=CAT, scale_factor=1.15)
                    for card in self.row.cards], run_time=0.9)
        self._hold_to(38)

    def _transition(self):
        self.handoff = mixup_handoff()
        self.play(FadeOut(self.row.variants), FadeOut(self.row.operations),
                  FadeOut(self.row.links), FadeOut(self.same_class_frame),
                  FadeOut(self.same_class_note),
                  ReplacementTransform(self.row.original, self.handoff[0]),
                  Transform(self.headline,
                            label("Combine samples from different classes?", 30)
                            .move_to(self.headline)), run_time=1.0)
        self.play(FadeIn(self.handoff[2], shift=RIGHT * 3),
                  FadeIn(self.handoff[1]), run_time=1.1)
        self.play(Write(self.handoff[3]), Write(self.handoff[4]), run_time=0.7)
        self._hold_to(45)
