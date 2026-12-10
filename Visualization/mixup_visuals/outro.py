"""Native Manim reconstruction of the user-supplied Mixup outro design.

The four labels use vector letter outlines to retain the reference typography.
No bitmap reference is loaded at runtime. Curves, dots, veil and progress
bar are ordinary Manim geometry; colors are local to this outro.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from manim import (
    AnimationGroup, Create, Dot, FadeIn, FadeOut, GrowFromCenter, LaggedStart,
    ManimColor, Rectangle, Succession, Transform, VGroup, VMobject, Wait, config, smooth,
    interpolate_color,
)

LETTERING_PATH = Path(__file__).resolve().parents[1] / "assets/outro/reference_lettering.json"
ANIMATION_TIMING_PATH = Path(__file__).resolve().parents[1] / "assets/animation_timing.json"
OUTRO_BACKGROUND = "#141618"
OUTRO_CYAN = "#51C9ED"
OUTRO_MINT = "#76DDC9"
OUTRO_PINK = "#EA83B4"


def reference_point(x, y):
    """1920x1080 reference pixels -> the project's 16:9, eight-unit frame."""
    return np.array([(x - 960) / 135, (540 - y) / 135, 0.0])


class ReferenceLettering(VMobject):
    def __init__(self, record):
        super().__init__(fill_color=record["color"], fill_opacity=1, stroke_width=0)
        self.reference_text = record["text"]
        for outline in record["outlines_px"]:
            # Contours describe pixel centers, whereas the camera's integer
            # coordinates describe pixel edges. Preserve the half-pixel offset.
            points = [reference_point(x + .5, y + .5) for x, y in outline]
            self.start_new_path(points[0])
            self.add_points_as_corners(points[1:])
            self.close_path()


class MixupOutroCard:
    """Independent final frame and separately animated semantic layers."""

    def __init__(self):
        payload = json.loads(LETTERING_PATH.read_text(encoding="utf-8"))
        if payload["canvas"] != [1920, 1080]:
            raise ValueError("Outro lettering must use the supplied 1920x1080 design coordinates")
        self.reference_sha256 = payload["reference_sha256"]
        self.background = Rectangle(width=128 / 9, height=8, stroke_width=0,
                                    fill_color=OUTRO_BACKGROUND, fill_opacity=1).set_z_index(-50)
        left, right = reference_point(299, 797), reference_point(1620, 385)
        self.endpoints = VGroup(Dot(left, radius=22.5 / 135, color=OUTRO_MINT),
                                Dot(right, radius=22.5 / 135, color=OUTRO_PINK)).set_z_index(-10)
        self.curves = VGroup()
        for controls in (((739.3, 265.6), (1236.5, 260.5)),
                         ((880.1, 815.7), (1386.8, 522.5))):
            curve = VMobject(stroke_color=OUTRO_CYAN, stroke_opacity=.30,
                             stroke_width=3.0, fill_opacity=0)
            curve.start_new_path(left)
            curve.add_cubic_bezier_curve_to(reference_point(*controls[0]),
                                           reference_point(*controls[1]), right)
            self.curves.add(curve)
        self.curves.set_z_index(-30)
        self.points = VGroup(*[
            Dot(reference_point(x, y), radius=17 / 135,
                color=interpolate_color(ManimColor(OUTRO_MINT), ManimColor(OUTRO_PINK), weight))
            for (x, y), weight in zip(((637, 627), (960, 526), (1286, 447)), (.25, .5, .75))
        ]).set_z_index(-25)
        self.veil = Rectangle(width=1186 / 135, height=451 / 135,
                              stroke_width=0, fill_color="#131518", fill_opacity=.90)
        self.veil.move_to(reference_point(960, 532.5)).set_z_index(-20)
        for name in ("title", "subtitle", "kicker", "footer"):
            setattr(self, name, ReferenceLettering(payload["labels"][name]).set_z_index(0))
        self.progress_track = Rectangle(width=128 / 9, height=18 / 135, stroke_width=0,
                                        fill_color="#34373B", fill_opacity=1)
        self.progress_track.move_to(reference_point(960, 1071)).set_z_index(10)
        self.progress = self.progress_track.copy().set_fill(OUTRO_CYAN)
        self.base = VGroup(self.background, self.progress_track)
        self.all = VGroup(self.base, self.curves, self.points, self.veil, self.endpoints,
                          self.title, self.subtitle, self.kicker, self.footer, self.progress)


@dataclass(frozen=True)
class OutroTiming:
    start: float
    curves: float
    data: float
    speech_end: float
    audio_end: float
    complete: float
    end: float


def resolve_outro_timing(scene):
    """Resolve live word cues or packaged animation timing without audio cache."""
    track = scene.voiceover_track
    phrases = ("And sometimes", "what we need to change is not the model itself",
               "but the way it sees the data")
    if track.audio_path:
        first, second, third = (scene.phrase_span(phrase) for phrase in phrases)
        audio_end = track.duration
    else:
        packaged = json.loads(ANIMATION_TIMING_PATH.read_text(encoding="utf-8"))["scenes"]["13"]
        spans = packaged["phrases"]
        first, second, third = ((spans[phrase]["start"], spans[phrase]["end"]) for phrase in phrases)
        audio_end = packaged["audio_seconds"]
    end = scene.video_duration
    complete = end
    timing = OutroTiming(first[0], second[0], third[0], third[1], audio_end, complete, end)
    if not timing.start < timing.curves < timing.data < timing.speech_end <= timing.audio_end < timing.complete == end:
        raise ValueError("Scene 13 must complete the progress animation after the full WAV and end immediately")
    return timing


def hold_outro_until(scene, seconds):
    # The inverse keeps existing speech anchors intact, rather than introducing
    # another nominal-time scale for the closing card.
    scene._hold_to(scene.nominal_time(seconds))


def outro_duration_until(scene, seconds):
    current = round(scene.time * config.frame_rate)
    target = round((scene._narration_origin + seconds) * config.frame_rate)
    if target <= current:
        raise ValueError(f"Outro animation has overrun the audio boundary at {seconds:.6f}s")
    return (target - current) / config.frame_rate


def animate_mixup_outro(scene, outgoing=None, *, timing=None):
    """One choreography shared by the actual scene and the outro-only preview."""
    timing = timing if timing is not None else resolve_outro_timing(scene)
    card = scene.outro = MixupOutroCard()
    scene.outro_timing = timing
    hold_outro_until(scene, timing.start)
    entering = [FadeIn(card.base),
                LaggedStart(*[GrowFromCenter(point) for point in card.endpoints], lag_ratio=.2)]
    if outgoing is not None:
        entering.append(FadeOut(outgoing))
    scene.play_speech(*entering, run_time=.6, rate_func=smooth)
    # Build the backdrop first; each lettering group follows its spoken cue.
    card.title.scale(.985)
    scene.play_speech(AnimationGroup(
        Create(card.curves[0], run_time=.9), Create(card.curves[1], run_time=.9),
        LaggedStart(*[GrowFromCenter(point) for point in card.points], lag_ratio=.2, run_time=.6),
        Succession(Wait(.1), FadeIn(card.veil, run_time=.35)),
    ), run_time=.9, rate_func=smooth)
    hold_outro_until(scene, timing.curves)  # "what we need to change..."
    scene.play_speech(FadeIn(card.title, scale=.96), run_time=.55, rate_func=smooth)
    title_finish = card.title.animate.scale(1 / .985).build()
    title_finish.set_run_time(.35)
    scene.play_speech(title_finish, run_time=.35, rate_func=smooth)
    hold_outro_until(scene, timing.data)  # "but the way..."
    scene.play_speech(
        LaggedStart(FadeIn(card.subtitle), FadeIn(card.kicker), FadeIn(card.footer),
                    lag_ratio=.12, run_time=.65),
        run_time=.65, rate_func=smooth)
    hold_outro_until(scene, timing.audio_end)
    full_progress = card.progress.copy()
    # Only the bar width changes: height, bottom-edge placement and color stay fixed.
    card.progress.stretch_to_fit_width(.0001).align_to(card.progress_track, np.array([-1, 0, 0]))
    scene.add(card.progress)
    remaining = outro_duration_until(scene, timing.complete)
    scene.play_speech(Transform(card.progress, full_progress),
                      run_time=remaining, rate_func=smooth)
    scene.add(card.all)
    # Deliberately retain the complete frame: any fade to black belongs in CapCut.
    return card
