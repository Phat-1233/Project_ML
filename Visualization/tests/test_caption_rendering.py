"""Regress subtitle ghosts in Cairo's rendered frames, including cue gaps."""

from pathlib import Path
import sys

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import BLUE, GREEN, RED, Rectangle, VectorizedPoint, VGroup, tempconfig

import mixup_visuals.narrated_scene as narrated
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.voiceover import VoiceoverSettings


def test_caption_replacement_clears_previous_frame_across_plays_and_gaps(tmp_path, monkeypatch):
    # Keep a non-rendering, centered anchor so _add_captions' move_to preserves
    # distinct marker positions. A stale previous caption remains visible at
    # its old position, even when the new caption draws on top of the holder.
    marker_x = {"A": -2, "B": 2, "C": 0}
    colors = {"A": RED, "B": GREEN, "C": BLUE}

    def fake_label(text, size):
        # Points have no painted area even if caption opacity changes to 1;
        # a transparent Rectangle would become visible and mask older glyphs.
        anchor = VGroup(VectorizedPoint([-3, -0.2, 0]),
                        VectorizedPoint([3, 0.2, 0]))
        marker = Rectangle(width=0.5, height=0.35, stroke_width=0,
                           fill_opacity=1, fill_color=colors[text])
        marker.move_to([marker_x[text], 0, 0])
        return VGroup(anchor, marker)

    monkeypatch.setattr(narrated, "label", fake_label)

    class CaptionScene(NarratedScene):
        def construct(self):
            self.voiceover_settings = VoiceoverSettings(enabled=False)
            self._narration_origin = 0
            self._add_captions([
                {"start": 0.1, "end": 0.7, "text": "A"},
                {"start": 0.7, "end": 1.2, "text": "B"},
                {"start": 1.4, "end": 1.9, "text": "C"},
            ])
            # A exists when the second play starts. Cairo must discard it when
            # B arrives, including while one play crosses several boundaries.
            self.wait(0.4, frozen_frame=False)
            self.wait(1.2, frozen_frame=False)
            self.wait(0.6, frozen_frame=False)

    with tempconfig({
        "renderer": "cairo", "pixel_width": 320, "pixel_height": 180,
        "frame_width": 128 / 9, "frame_height": 8, "frame_rate": 10,
        "media_dir": str(tmp_path), "output_file": "caption_replacement",
        "background_color": "#000000", "write_to_movie": True,
        "save_last_frame": False, "disable_caching": True,
        "verbosity": "ERROR", "progress_bar": "none",
    }):
        scene = CaptionScene()
        scene.render()
        movie_path = Path(scene.renderer.file_writer.movie_file_path)

    frames = {}
    with av.open(str(movie_path)) as movie:
        for frame in movie.decode(video=0):
            frames[round(frame.time * 10)] = frame.to_ndarray(format="rgb24")

    observed = []
    # Samples lie inside marker interiors, away from encoding/raster edges.
    y = round((4 + 3.43) / 8 * 180)
    for frame_index, expected in [(5, "A"), (9, "B"), (13, None), (18, "C"), (20, None)]:
        visible = []
        for name, x in marker_x.items():
            pixel_x = round((x + 64 / 9) / (128 / 9) * 320)
            patch = frames[frame_index][y - 1:y + 2, pixel_x - 1:pixel_x + 2]
            if float(np.mean(patch)) > 35:
                visible.append(name)
        observed.append((frame_index, visible))
        assert visible == ([] if expected is None else [expected]), observed
