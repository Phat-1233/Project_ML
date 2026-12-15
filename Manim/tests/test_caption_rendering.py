"""Verify progressive subtitles in encoded Cairo frames, including replacements."""

from pathlib import Path
import re
import sys

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig

from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.voiceover import VoiceoverSettings


def test_caption_reveal_and_replacement_clear_previous_frames_and_gaps(tmp_path):
    class CaptionScene(NarratedScene):
        def construct(self):
            self.voiceover_settings = VoiceoverSettings(enabled=False)
            self._narration_origin = 0
            self._add_captions([
                {"start": 0.1, "end": 0.9, "text": "Trong học máy", "words": [
                    {"text": "Trong", "start": 0.1, "end": 0.3},
                    {"text": "học", "start": 0.4, "end": 0.6},
                    {"text": "máy", "start": 0.7, "end": 0.9},
                ]},
                {"start": 0.9, "end": 1.4, "text": "Câu tiếp", "words": [
                    {"text": "Câu", "start": 0.9, "end": 1.1},
                    {"text": "tiếp", "start": 1.2, "end": 1.4},
                ]},
                {"start": 1.6, "end": 2.0, "text": "Kết thúc", "words": [
                    {"text": "Kết", "start": 1.6, "end": 1.7},
                    {"text": "thúc", "start": 1.8, "end": 2.0},
                ]},
            ])
            self.captions = self.mobjects[-1]
            self.wait(0.3, frozen_frame=False)
            self.wait(1.1, frozen_frame=False)
            self.wait(0.8, frozen_frame=False)

    with tempconfig({
        "renderer": "cairo", "pixel_width": 640, "pixel_height": 360,
        "frame_width": 128 / 9, "frame_height": 8, "frame_rate": 10,
        "media_dir": str(tmp_path), "output_file": "caption_reveal",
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

    def word_patch(frame, word):
        left = max(0, int((word.get_left()[0] + 64 / 9) / (128 / 9) * 640) - 1)
        right = min(640, int((word.get_right()[0] + 64 / 9) / (128 / 9) * 640) + 2)
        top = max(0, int((4 - word.get_top()[1]) / 8 * 360) - 1)
        bottom = min(360, int((4 - word.get_bottom()[1]) / 8 * 360) + 2)
        return frame[top:bottom, left:right]

    first = scene.captions[0]
    words = [first[m.start():m.end()] for m in re.finditer(r"\S+", first.original_text)]
    # Check actual painted pixels; the first word stays in place while later
    # words remain dark until their acoustic onsets.
    for frame_index, expected in [(2, [True, False, False]),
                                   (5, [True, True, False]), (8, [True, True, True])]:
        assert [np.max(word_patch(frames[frame_index], word)) > 100
                for word in words] == expected
    # Full subtitle bands are black during the cue gap and after the final cue.
    for frame_index in (15, 21):
        assert np.max(frames[frame_index][325:345]) < 25
    # The first phrase is wider than the second. Check the exclusive left edge
    # so newly painted letters at overlapping positions cannot mask a ghost.
    old_left = int((first.get_left()[0] + 64 / 9) / (128 / 9) * 640)
    new_left = int((scene.captions[1].get_left()[0] + 64 / 9) / (128 / 9) * 640)
    assert new_left > old_left + 3
    assert np.max(frames[10][325:345, old_left:new_left - 2]) < 25
