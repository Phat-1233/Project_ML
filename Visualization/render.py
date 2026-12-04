"""Render a Mixup scene with paths resolved independently of the working directory."""

import argparse
from dataclasses import replace
from pathlib import Path
import shutil

from manim import tempconfig

from scene01_erm import Scene01ERM
from scene02_erm_limits import Scene02ERMLimits
from scene03_augmentation import Scene03Augmentation
from scene04_mixup_intro import Scene04MixupIntro
from scene05_input_interpolation import Scene05InputInterpolation
from scene06_label_interpolation import Scene06LabelInterpolation
from scene07_mixup_strength import Scene07MixupStrength
from scene08_regularization import Scene08Regularization
from scene09_prediction_behavior import Scene09PredictionBehavior
from scene10_generalization import Scene10Generalization
from mixup_visuals.voiceover import VoiceoverSettings

ROOT = Path(__file__).resolve().parent
PRESETS = {
    "preview": (854, 480, 15),
    "production": (1920, 1080, 30),
}
SCENES = {
    1: (Scene01ERM, "scene01_erm"),
    2: (Scene02ERMLimits, "scene02_erm_limits"),
    3: (Scene03Augmentation, "scene03_augmentation"),
    4: (Scene04MixupIntro, "scene04_mixup_intro"),
    5: (Scene05InputInterpolation, "scene05_input_interpolation"),
    6: (Scene06LabelInterpolation, "scene06_label_interpolation"),
    7: (Scene07MixupStrength, "scene07_mixup_strength"),
    8: (Scene08Regularization, "scene08_regularization"),
    9: (Scene09PredictionBehavior, "scene09_prediction_behavior"),
    10: (Scene10Generalization, "scene10_generalization"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, choices=SCENES, default=1,
                        help="Specification scene number (1: ERM; 2: ERM limits; "
                             "3: augmentation; 4: Mixup intro; 5: input interpolation; "
                             "6: label interpolation; 7: Mixup strength; "
                             "8: regularization; 9: prediction behavior; "
                             "10: generalization)")
    parser.add_argument("--quality", choices=PRESETS, default="preview")
    parser.add_argument("--still", action="store_true", help="Save only the final frame for layout checks")
    parser.add_argument("--voiceover", action=argparse.BooleanOptionalAction, default=None,
                        help="Enable/disable narration (default: voiceover.json)")
    parser.add_argument("--subtitles", action=argparse.BooleanOptionalAction, default=None,
                        help="Show/hide subtitles (default: voiceover.json)")
    parser.add_argument("--voiceover-config", type=Path, help="Voiceover JSON configuration")
    args = parser.parse_args()
    settings = VoiceoverSettings.load(args.voiceover_config)
    if args.voiceover is not None:
        settings = replace(settings, enabled=args.voiceover)
    if args.subtitles is not None:
        settings = replace(settings, subtitles=args.subtitles)
    if args.still:
        settings = replace(settings, enabled=False)
    width, height, fps = PRESETS[args.quality]
    scene_type, output_name = SCENES[args.scene]
    with tempconfig({
        "pixel_width": width, "pixel_height": height, "frame_rate": fps,
        "frame_width": 128 / 9, "frame_height": 8,
        "media_dir": str(ROOT / "media"), "output_file": output_name,
        "save_last_frame": args.still, "write_to_movie": not args.still,
        "disable_caching": True, "verbosity": "WARNING", "progress_bar": "none",
    }):
        scene = scene_type()
        scene.voiceover_settings = settings
        scene.render()
        track = scene.voiceover_track
        if not args.still and track.audio_path:
            movie_path = Path(scene.renderer.file_writer.movie_file_path)
            for suffix in (".srt", ".vtt"):
                shutil.copyfile(track.audio_path.with_name("subtitles" + suffix),
                                movie_path.with_suffix(suffix))
            print(f"Scene {args.scene:02d}: {track.duration:.3f}s; planned {track.expected_duration:.0f}s")
            print(f"Voiceover: {track.audio_path}")


if __name__ == "__main__":
    main()
