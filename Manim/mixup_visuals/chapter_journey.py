"""Native, independently reconstructible chapter journey and robot mascot."""

import numpy as np
from manim import (
    BOLD, NORMAL, UP, Circle, Create, CubicBezier, DashedVMobject,
    Dot, Ellipse, FadeIn, FadeOut, Indicate, LaggedStart, Line, MarkupText,
    Rectangle, RoundedRectangle, Scene, Text, Transform, ValueTracker, VGroup,
    VMobject, config,
)

from mixup_visuals.chapters import CHAPTERS, chapter_metadata
from mixup_visuals.theme import BACKGROUND, FONT, FOREGROUND, GRID_COLOR, MIXUP, MUTED

CHECKPOINT_PROGRESS = (0.0, 0.25, 0.5, 0.75, 1.0)
ROBOT_OFFSET = np.array([0, 0.70, 0])
ENTRY_SECONDS = 0.35
TRAVEL_SECONDS = 1.15
ARRIVAL_SECONDS = 0.45
EXIT_SECONDS = 0.30
ROBOT_SCALE = 0.72


def journey_path():
    # One cubic keeps point_from_proportion and pointwise_become_partial on
    # exactly the same parameter, without multi-curve arc-length remapping.
    return CubicBezier([-5.2, -0.85, 0], [-1.6, -1.1, 0],
                       [1.6, 1.9, 0], [5.2, 1.0, 0])


def journey_text(text, size, color=FOREGROUND, *, bold=False):
    return Text(text, font=FONT, font_size=size, color=color,
                weight=BOLD if bold else NORMAL, disable_ligatures=True)


class JourneyRobot(VGroup):
    def __init__(self):
        head = RoundedRectangle(width=.75, height=.50, corner_radius=.12,
                                fill_color="#29323B", fill_opacity=1,
                                stroke_color=MUTED, stroke_width=1.5).shift(UP * .12)
        face = RoundedRectangle(width=.56, height=.29, corner_radius=.07,
                                fill_color=BACKGROUND, fill_opacity=1,
                                stroke_color=GRID_COLOR, stroke_width=1).shift(UP * .12)
        eyes, glow = VGroup(), VGroup()
        for x in (-.13, .13):
            eyes.add(RoundedRectangle(width=.09, height=.08, corner_radius=.025,
                                      fill_color=MIXUP, fill_opacity=1, stroke_width=0)
                     .move_to([x, .15, 0]))
            glow.add(Circle(radius=.085, fill_color=MIXUP, fill_opacity=.10,
                            stroke_width=0).move_to([x, .15, 0]))
        mouth = Line([-.06, .025, 0], [.06, .025, 0], stroke_color=MIXUP,
                     stroke_width=1.2, stroke_opacity=.7)
        ears = VGroup(*(Dot([x, .12, 0], radius=.045, color=MUTED) for x in (-.42, .42)))
        antenna = VGroup(Line([0, .37, 0], [0, .53, 0], stroke_color=MUTED, stroke_width=1.4),
                          Dot([0, .56, 0], radius=.04, color=MIXUP))
        body = RoundedRectangle(width=.34, height=.19, corner_radius=.045,
                                fill_color="#29323B", fill_opacity=1,
                                stroke_color=MUTED, stroke_width=1.2).move_to([0, -.26, 0])
        neck = Line([0, -.13, 0], [0, -.17, 0], stroke_color=MUTED, stroke_width=2)
        hover = Ellipse(width=.43, height=.09, fill_color=MIXUP, fill_opacity=.12,
                        stroke_width=0).move_to([0, -.43, 0])
        super().__init__(hover, neck, body, ears, antenna, head, face, glow, eyes, mouth)
        self.scale(ROBOT_SCALE).set_z_index(5)


class ChapterJourney:
    """Recreate any chapter from its index, then advance without resetting it."""

    def __init__(self, chapter=1):
        self.metadata = chapter_metadata(chapter)
        self.chapter = chapter
        self.background = Rectangle(width=128 / 9, height=8, stroke_width=0,
                                    fill_color=BACKGROUND, fill_opacity=1).set_z_index(-10)
        self.grid = VGroup(*[
            Line([x, -4, 0], [x, 4, 0], stroke_color=GRID_COLOR,
                 stroke_opacity=.25, stroke_width=.7) for x in np.arange(-7.2, 7.3, .8)
        ], *[
            Line([-128 / 18, y, 0], [128 / 18, y, 0], stroke_color=GRID_COLOR,
                 stroke_opacity=.25, stroke_width=.7) for y in np.arange(-4, 4.1, .8)
        ]).set_z_index(-9)
        self.path = journey_path()
        self.dashed = DashedVMobject(self.path.copy(), num_dashes=68, dashed_ratio=.48)
        self.dashed.set_stroke(MUTED, width=2, opacity=.42)
        self.completed = VMobject(stroke_color=MIXUP, stroke_width=3.6, fill_opacity=0)
        self.progress = ValueTracker(CHECKPOINT_PROGRESS[chapter - 1])
        self.robot = JourneyRobot()
        self.motion = VGroup(self.completed, self.robot)
        self.positions = [self.path.point_from_proportion(value) for value in CHECKPOINT_PROGRESS]
        self.checkpoints, self.rings, self.labels = VGroup(), VGroup(), VGroup()
        for index, position in enumerate(self.positions):
            dot, ring, text = self._checkpoint(index, chapter)
            self.checkpoints.add(dot)
            self.rings.add(ring)
            self.labels.add(text)
        self.markers = VGroup(*(VGroup(dot, ring, text) for dot, ring, text in
                                zip(self.checkpoints, self.rings, self.labels)))
        self.indicator, self.title, self.subtitle = self._headings(self.metadata)
        self.headings = VGroup(self.indicator, self.title, self.subtitle)
        self.bars, self.progress_labels = VGroup(), VGroup()
        for index in range(5):
            bar, text = self._progress_segment(index, chapter)
            self.bars.add(bar)
            self.progress_labels.add(text)
        self.progress_bar = VGroup(self.bars, self.progress_labels)
        self.all = VGroup(self.background, self.grid, self.dashed, self.markers,
                          self.motion, self.headings, self.progress_bar)
        self._sync_motion()

    def _checkpoint(self, index, chapter):
        current, visited = index == chapter - 1, index < chapter - 1
        position = self.positions[index]
        dot = Circle(radius=.13 if current else .10 if visited else .085,
                     fill_color=MIXUP if current or visited else GRID_COLOR, fill_opacity=1,
                     stroke_color=MIXUP if current or visited else MUTED,
                     stroke_width=1.5, stroke_opacity=1 if current or visited else .45).move_to(position)
        ring = Circle(radius=.23, stroke_color=MIXUP, stroke_width=1.5,
                      stroke_opacity=.7 if current else 0).move_to(position)
        text = journey_text(CHAPTERS[index].label, 16,
                            MIXUP if current else FOREGROUND if visited else MUTED,
                            bold=current).move_to(position + [0, -.40, 0])
        return dot, ring, text

    @staticmethod
    def _headings(metadata):
        indicator = MarkupText(f'<span letter_spacing="1600">{metadata.indicator}</span>',
                               font=FONT, font_size=13, color=MUTED)
        indicator.move_to([-6.45, 3.42, 0], aligned_edge=np.array([-1, 0, 0]))
        title = journey_text(metadata.title, 34, bold=True).move_to([0, 2.65, 0])
        subtitle = journey_text(metadata.subtitle, 20, MUTED).move_to([0, -1.92, 0])
        return indicator, title, subtitle

    @staticmethod
    def _progress_segment(index, chapter):
        x = (index - 2) * 2.32
        bar = Rectangle(width=2.1, height=.075, stroke_width=0,
                        fill_color=MIXUP if index < chapter else GRID_COLOR,
                        fill_opacity=1).move_to([x, -2.91, 0])
        text = journey_text(CHAPTERS[index].label, 14,
                            FOREGROUND if index == chapter - 1 else MUTED,
                            bold=index == chapter - 1).move_to([x, -3.27, 0])
        return bar, text

    def _sync_motion(self):
        proportion = self.progress.get_value()
        self.completed.pointwise_become_partial(self.path, 0, proportion)
        self.robot.move_to(self.path.point_from_proportion(proportion) + ROBOT_OFFSET)

    def show(self, scene, *, seconds=ENTRY_SECONDS):
        scene.play_seconds(FadeIn(self.all), seconds=seconds)

    def advance(self, scene, next_chapter):
        chapter_metadata(next_chapter)
        if next_chapter != self.chapter + 1:
            raise ValueError("A chapter transition must advance to the next checkpoint")
        self.motion.add_updater(lambda _: self._sync_motion())
        scene.play_seconds(self.progress.animate.set_value(CHECKPOINT_PROGRESS[next_chapter - 1]),
                           seconds=TRAVEL_SECONDS)
        self._sync_motion()
        self.motion.clear_updaters()
        scene.remove(self.progress)
        new_metadata = chapter_metadata(next_chapter)
        new_headings = self._headings(new_metadata)
        animations = [FadeOut(self.headings), FadeIn(VGroup(*new_headings))]
        for index in range(5):
            targets = self._checkpoint(index, next_chapter)
            animations.extend(Transform(source, target) for source, target in
                              zip((self.checkpoints[index], self.rings[index], self.labels[index]), targets))
            bar, text = self._progress_segment(index, next_chapter)
            animations.extend((Transform(self.bars[index], bar), Transform(self.progress_labels[index], text)))
        scene.play_seconds(*animations, seconds=ARRIVAL_SECONDS)
        self.all.remove(self.headings)
        self.indicator, self.title, self.subtitle = new_headings
        self.headings = VGroup(*new_headings)
        self.all.add(self.headings)
        self.chapter, self.metadata = next_chapter, new_metadata
        scene.add(self.all)

    def hide(self, scene):
        self.motion.clear_updaters()
        scene.play_seconds(FadeOut(self.all), seconds=EXIT_SECONDS)


class ChapterTransitionScene(Scene):
    CHAPTER = 1

    def play_seconds(self, *animations, seconds):
        frames = max(1, round(seconds * config.frame_rate))
        # Preserve each animation's easing; Indicate must return to its start
        # geometry rather than inherit a one-way smooth rate function.
        self.play(*animations, run_time=frames / config.frame_rate - 1e-8)

    def construct(self):
        self.camera.background_color = BACKGROUND
        metadata = chapter_metadata(self.CHAPTER)
        self.video_duration = metadata.seconds
        if getattr(self, 'final_frame_only', False):
            self.journey = ChapterJourney(self.CHAPTER)
            self.add(self.journey.all)
            self.wait(1 / config.frame_rate)
            return
        self.journey = journey = ChapterJourney(max(1, self.CHAPTER - 1))
        if self.CHAPTER == 1:
            self.play_seconds(FadeIn(VGroup(journey.background, journey.grid)), seconds=.2)
            self.play_seconds(Create(journey.dashed),
                              LaggedStart(*(FadeIn(marker) for marker in journey.markers), lag_ratio=.1),
                              seconds=.65)
            self.play_seconds(FadeIn(journey.robot, scale=.85, shift=UP * .12),
                              Indicate(journey.rings[0], color=MIXUP, scale_factor=1.15), seconds=.4)
            self.play_seconds(FadeIn(journey.headings), FadeIn(journey.progress_bar), seconds=.45)
            self.add(journey.all)
        else:
            journey.show(self)
            journey.advance(self, self.CHAPTER)
        exit_frames = round(EXIT_SECONDS * config.frame_rate)
        hold_frames = round(metadata.seconds * config.frame_rate) - exit_frames - round(self.time * config.frame_rate)
        if hold_frames < 1:
            raise ValueError("Chapter animation must leave time to read its complete frame")
        self.wait(hold_frames / config.frame_rate + 1e-8, frozen_frame=True)
        journey.hide(self)
