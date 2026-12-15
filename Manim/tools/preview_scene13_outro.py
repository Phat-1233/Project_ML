"""Render only the new Scene 13 outro, with its original narration and subtitles.

The actual Scene 13 prefix is evaluated without writing frames, preserving its
real outgoing objects. The shared outro choreography then renders normally.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Scene, config, tempconfig
from manim.animation.animation import prepare_animation
from pydub import AudioSegment
from mixup_visuals.outro import animate_mixup_outro, resolve_outro_timing
from mixup_visuals.voiceover import VoiceoverSettings
from scene13_conclusion import Scene13Conclusion


class OutroPreview(Scene13Conclusion):
    def construct(self):
        self.play = self._prefix_play
        super().construct()

    def _prefix_play(self, *pending, **kwargs):
        animations = [prepare_animation(item) for item in pending]
        duration = kwargs.get("run_time", max(a.run_time for a in animations))
        self.add_mobjects_from_animations(animations)
        for animation in animations:
            animation._setup_scene(self)
            animation.begin()
        for animation in animations:
            animation.interpolate(1)
            animation.finish()
            animation.clean_up_from_scene(self)
        self.renderer.time += round(duration * config.frame_rate) / config.frame_rate
        self.update_mobjects(0)

    def _show_outro(self, outgoing):
        timing = resolve_outro_timing(self)
        self.preview_audio_offset = timing.start
        self.renderer.time = 0
        self._narration_origin = -timing.start
        del self.play  # restore actual Manim rendering for the outro alone
        if config.write_to_movie:
            # WAV slicing only; the source recording remains byte-identical.
            audio = AudioSegment.from_wav(self.voiceover_track.audio_path)
            tail = audio[round(1000 * timing.start):]
            self.renderer.file_writer.add_audio_segment(tail, time=0)
        animate_mixup_outro(self, outgoing, timing=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", choices=("preview", "production"), default="preview")
    parser.add_argument("--still", action="store_true", help="Render the completed outro as a PNG")
    args = parser.parse_args()
    width, height, fps = (1920, 1080, 30) if args.quality == "production" else (854, 480, 15)
    destination = ROOT / "reports/scene13_outro"
    media = destination / "manim"
    destination.mkdir(parents=True, exist_ok=True)
    settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=True)
    with tempconfig({
        "pixel_width": width, "pixel_height": height, "frame_rate": fps,
        "frame_width": 128 / 9, "frame_height": 8,
        "media_dir": str(media), "tex_dir": str(media / "Tex"), "text_dir": str(media / "texts"),
        "output_file": "outro_final" if args.still else "outro_preview",
        "save_last_frame": args.still, "write_to_movie": not args.still,
        "disable_caching": True, "verbosity": "WARNING", "progress_bar": "none",
    }):
        scene = OutroPreview(skip_animations=args.still)
        scene.voiceover_settings = settings
        scene.render()
        writer = scene.renderer.file_writer
        produced = Path(writer.image_file_path if args.still else writer.movie_file_path)
        artifact = destination / ("outro_final.png" if args.still else "outro_preview.mp4")
        shutil.copyfile(produced, artifact)
        expected_duration = scene.video_duration - scene.preview_audio_offset
        if not args.still and abs(scene.time - expected_duration) > 1 / fps:
            raise ValueError(f"Out-of-sync outro preview: {scene.time}s, expected {expected_duration}s")
        report = {
            "artifact": str(artifact), "scene": 13, "partial_scene_preview": not args.still,
            "original_audio": str(scene.voiceover_track.audio_path),
            "original_audio_sha256": hashlib.sha256(scene.voiceover_track.audio_path.read_bytes()).hexdigest(),
            "source_offset_seconds": scene.preview_audio_offset,
            "preview_seconds": scene.time, "full_scene_seconds": scene.video_duration,
            "reference_sha256": scene.outro.reference_sha256,
            "timing": vars(scene.outro_timing), "frame_rate": fps,
            "resolution": [width, height], "final_progress": 1,
        }
        artifact.with_suffix(".validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(artifact)


if __name__ == "__main__":
    main()
