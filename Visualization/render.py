"""Render a Mixup scene with paths resolved independently of the working directory."""

import argparse
from dataclasses import replace
import importlib
import json
from pathlib import Path
import shutil

from manim import tempconfig

from scene01_erm import Scene01ERM
from scene02_erm_limits import Scene02ERMLimits
from scene03_augmentation import Scene03Augmentation
from scene04_mixup_intro import Scene04MixupIntro
from scene05_input_interpolation import Scene05InputInterpolation
from scene06_label_interpolation import Scene06LabelInterpolation
from scene07_regularization import Scene07Regularization
from scene08_prediction_behavior import Scene08PredictionBehavior
from scene09_generalization import Scene09Generalization
from mixup_visuals.voiceover import VoiceoverSettings
from mixup_visuals.chapters import CHAPTERS, chapter_metadata
from mixup_visuals.video_timeline import load_video_timeline, video_segments

ROOT = Path(__file__).resolve().parent
PRESETS = {
    "preview": (854, 480, 15),
    "production": (1920, 1080, 30),
}
SCENES = {
    0: ("Scene00Introduction", "scene00_introduction"),
    1: (Scene01ERM, "scene01_erm"),
    2: (Scene02ERMLimits, "scene02_erm_limits"),
    3: (Scene03Augmentation, "scene03_augmentation"),
    4: (Scene04MixupIntro, "scene04_mixup_intro"),
    5: (Scene05InputInterpolation, "scene05_input_interpolation"),
    6: (Scene06LabelInterpolation, "scene06_label_interpolation"),
    7: (Scene07Regularization, "scene07_regularization"),
    8: (Scene08PredictionBehavior, "scene08_prediction_behavior"),
    9: (Scene09Generalization, "scene09_generalization"),
    10: ("Scene10Experiments", "scene10_experiments"),
    11: ("Scene11Evidence", "scene11_evidence"),
    12: ("Scene12Memorization", "scene12_memorization"),
    13: ("Scene13Conclusion", "scene13_conclusion"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, choices=SCENES, default=0,
                        help="Specification scene number (0: introduction; 1: ERM; 2: ERM limits; "
                             "3: augmentation; 4: Mixup intro; 5: input interpolation; "
                             "6: label interpolation and Mixup strength; "
                             "7: regularization; 8: prediction behavior; "
                             "9: generalization; 10: experiments; 11: Figure 2; "
                             "12: corrupted labels; 13: conclusion)")
    parser.add_argument("--all", action="store_true", help="Render scenes 00–13 and five chapters in timeline order")
    parser.add_argument("--chapter", type=int, choices=range(1, 6),
                        help="Render one visual-only Chapter Journey (1–5)")
    parser.add_argument("--chapters", action="store_true", help="Render all five chapter transitions only")
    parser.add_argument("--silent-preflight", action="store_true",
                        help="Check complete storyboard motion without audio; writes to english_preflight")
    parser.add_argument("--quality", choices=PRESETS, default="preview")
    parser.add_argument("--still", action="store_true", help="Save only the final frame for layout checks")
    parser.add_argument("--voiceover", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable narration from local cache (default: silent video without cache)")
    parser.add_argument("--subtitles", action=argparse.BooleanOptionalAction, default=None,
                        help="Show/hide subtitles (default: on with --voiceover)")
    parser.add_argument("--voiceover-config", type=Path, help="Voiceover JSON configuration")
    args = parser.parse_args()
    settings = VoiceoverSettings.load(args.voiceover_config)
    if args.silent_preflight:
        settings = replace(settings, enabled=False, subtitles=False)
    if args.voiceover is not None:
        settings = replace(settings, enabled=args.voiceover)
    if args.subtitles is not None:
        settings = replace(settings, subtitles=args.subtitles)
    elif not settings.enabled:
        settings = replace(settings, subtitles=False)
    if not settings.enabled and not settings.subtitles:
        args.silent_preflight = True
    if args.still:
        settings = replace(settings, enabled=False)
    width, height, fps = PRESETS[args.quality]
    if sum((args.all, args.chapters, args.chapter is not None)) > 1:
        parser.error("Choose only one of --all, --chapters or --chapter")
    sequence = ([key for key, _ in video_segments(load_video_timeline())] if args.all else
                [chapter.key for chapter in CHAPTERS] if args.chapters else
                [chapter_metadata(args.chapter).key] if args.chapter is not None else [args.scene])
    for key in sequence:
        if isinstance(key, str):
            render_chapter(int(key.removeprefix("chapter")), args, width, height, fps)
        else:
            render_scene(key, settings, args, width, height, fps)


def render_chapter(chapter_number, args, width, height, fps):
    """No narration cache, soundtrack or caption sidecars for visual-only clips."""
    from mixup_visuals.chapter_journey import ChapterTransitionScene
    chapter = chapter_metadata(chapter_number)
    media_root = ROOT / ("media/english_preflight" if args.silent_preflight else "media/english")
    output_name = f"{chapter.key}_transition"
    with tempconfig({
        "pixel_width": width, "pixel_height": height, "frame_rate": fps,
        "frame_width": 128 / 9, "frame_height": 8,
        "media_dir": str(media_root), "output_file": output_name,
        "tex_dir": str(media_root / "Tex/chapters"),
        "text_dir": str(media_root / "texts/chapters"),
        "save_last_frame": args.still, "write_to_movie": not args.still,
        "disable_caching": True, "verbosity": "WARNING", "progress_bar": "none",
    }):
        scene = ChapterTransitionScene()
        scene.CHAPTER = chapter_number
        scene.final_frame_only = args.still
        scene.render()
        writer = scene.renderer.file_writer
        if args.still:
            print(writer.image_file_path)
            return Path(writer.image_file_path)
        movie_path = Path(writer.movie_file_path)
        import av
        with av.open(str(movie_path)) as movie:
            stream = movie.streams.video[0]
            seconds, frames = float(stream.duration * stream.time_base), stream.frames
            if movie.streams.audio:
                raise ValueError("A Chapter Journey clip must not contain an audio stream")
        if frames != round(chapter.seconds * fps) or abs(scene.time - chapter.seconds) > 1e-6:
            raise ValueError(f"{chapter.key}: rendered duration differs from its chapter allocation")
        metadata = {"kind": "chapter", "scene": chapter.key, "chapter": chapter_number,
                    "before_scene": chapter.before_scene, "quality": args.quality,
                    "allocated_video_seconds": chapter.seconds, "video_seconds": seconds,
                    "video_frames": frames, "frame_rate": fps, "movie_path": str(movie_path),
                    "voiceover_enabled": False, "subtitles_enabled": False,
                    "audio_path": None, "audio_seconds": None, "subtitle_cues": 0,
                    "silent_preflight": args.silent_preflight}
        movie_path.with_suffix(".render.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{chapter.key}: {seconds:.3f}s; visual-only; before Scene {chapter.before_scene:02d}")
        return movie_path


def render_scene(scene_id, settings, args, width, height, fps):
    scene_type, output_name = SCENES[scene_id]
    if isinstance(scene_type, str):
        scene_type = getattr(importlib.import_module(output_name), scene_type)
    media_root = ROOT / ("media/english_preflight" if args.silent_preflight else "media/english")
    for directory in (media_root / f"Tex/scene{scene_id:02d}",
                      media_root / f"texts/scene{scene_id:02d}"):
        directory.mkdir(parents=True, exist_ok=True)
    with tempconfig({
        "pixel_width": width, "pixel_height": height, "frame_rate": fps,
        "frame_width": 128 / 9, "frame_height": 8,
        "media_dir": str(media_root), "output_file": output_name,
        "tex_dir": str(media_root / f"Tex/scene{scene_id:02d}"),
        "text_dir": str(media_root / f"texts/scene{scene_id:02d}"),
        "save_last_frame": args.still, "write_to_movie": not args.still,
        "disable_caching": True, "verbosity": "WARNING", "progress_bar": "none",
    }):
        scene = scene_type()
        scene.voiceover_settings = settings
        scene.silent_preflight = args.silent_preflight
        scene.render()
        track = scene.voiceover_track
        if not args.still and abs(scene.time - scene.video_duration) > 1 / fps + 1e-6:
            raise ValueError(f"Scene {scene_id:02d}: rendered {scene.time:.3f}s; "
                             f"allocated {scene.video_duration:.3f}s")
        if not args.still and track.audio_path:
            movie_path = Path(scene.renderer.file_writer.movie_file_path)
            for suffix in (".srt", ".vtt"):
                shutil.copyfile(track.audio_path.with_name("subtitles" + suffix),
                                movie_path.with_suffix(suffix))
        if not args.still:
            movie_path = Path(scene.renderer.file_writer.movie_file_path)
            import av
            with av.open(str(movie_path)) as video:
                stream = video.streams.video[0]
                video_seconds = float(stream.duration * stream.time_base)
                video_frames = stream.frames
            metadata = {
                "scene": scene_id, "quality": args.quality,
                "target_seconds": track.expected_duration,
                "allocated_video_seconds": scene.video_duration,
                "audio_seconds": track.duration if track.audio_path else None, "video_seconds": video_seconds,
                "video_frames": video_frames, "frame_rate": fps,
                "audio_path": str(track.audio_path) if track.audio_path else None, "movie_path": str(movie_path),
                "voiceover_enabled": settings.enabled, "subtitles_enabled": settings.subtitles,
                "silent_preflight": args.silent_preflight,
                "voice": settings.voice, "rate": settings.rate,
                "pitch": settings.pitch, "volume": settings.volume,
                "subtitle_cues": len(track.cues),
                "word_count": len(scene._speech_words),
                "anchors": {"nominal": list(scene._nominal_times), "english": list(scene._actual_times)},
                "sync_events": scene.sync_events,
                "visual_review": "pending", "listening_review": "pending",
            }
            movie_path.with_suffix(".render.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            audio_label = f"{track.duration:.3f}s" if settings.enabled and track.audio_path else "disabled/unavailable"
            print(f"Scene {scene_id:02d}: audio {audio_label}; "
                  f"video {video_seconds:.3f}s; planned {track.expected_duration:.0f}s")
            print(f"Voiceover: {track.audio_path}")


if __name__ == "__main__":
    main()
