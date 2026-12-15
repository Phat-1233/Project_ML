"""Execute scene animation schedules against cached English word timing.

This diagnostic neither synthesizes speech nor renders a video. It may use a
provisional scene allocation to expose animation scheduling errors before the
final allocation is chosen. The official timeline is never changed.
"""

import argparse
from dataclasses import replace
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig
from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover
from render import SCENES


def inspect_scene(number, settings, *, minimum_tail=0.6, provisional_budget=False):
    track = ensure_voiceover(number, settings, allow_synthesis=False)
    if not track.audio_path:
        raise FileNotFoundError(f"Scene {number:02d}: a final English cache is required")
    timeline = json.loads((ROOT / "scripts/english_timeline.json").read_text(encoding="utf-8"))
    allocation = float(timeline["scenes"][str(number)]["video_seconds"])
    if not provisional_budget and track.duration > allocation + 0.001:
        raise ValueError(f"English audio {track.duration:.3f}s exceeds allocation {allocation:.3f}s; "
                         "use --provisional-budget for a diagnostic without changing the official timeline")
    provisional = max(allocation, track.duration + minimum_tail) if provisional_budget else allocation
    scene_type, module = SCENES[number]
    if isinstance(scene_type, str):
        scene_type = getattr(importlib.import_module(module), scene_type)
    events, holds = [], []

    class ScheduleProbe(scene_type):
        def prepare_narration(self, scene_id):
            if scene_id != number:
                raise ValueError("Scene requested the wrong voiceover")
            self.voiceover_settings = replace(settings, enabled=False, subtitles=False)
            if not provisional_budget:
                # Keep the normal render's cache and global-budget validation.
                return super().prepare_narration(scene_id)
            self.scene_id = number
            self.voiceover_track = track
            self._narration_origin = self.time
            self.video_duration = provisional
            self._speech_words = [word for cue in track.cues for word in cue["words"]]
            self.sync_events = []
            return track

        def _add_captions(self, cues):
            # Caption layout is a separate real-preview check. No glyph rendering
            # is required to exercise the exact same speech-driven animation clock.
            return None

        def play(self, *animations, **kwargs):
            start = self.time
            result = super().play(*animations, **kwargs)
            kinds = [type(animation).__name__ for animation in animations]
            events.append({"start": start, "end": self.time,
                           "kind": "wait" if kinds == ["Wait"] else "animation",
                           "animations": kinds})
            return result

        def _hold_to(self, nominal):
            start = self.time
            deadline = self.narration_time(nominal)
            super()._hold_to(nominal)
            holds.append({"nominal_boundary": nominal, "speech_boundary": deadline,
                          "start": start, "end": self.time,
                          "wait_seconds": max(0, self.time - start)})

    cache = ROOT / "media/english"
    tex = cache / f"Tex/scene{number:02d}"
    text = cache / f"texts/scene{number:02d}"
    tex.mkdir(parents=True, exist_ok=True)
    text.mkdir(parents=True, exist_ok=True)
    with tempconfig({
        "dry_run": True, "write_to_movie": False, "save_last_frame": False,
        "media_dir": str(cache), "tex_dir": str(tex), "text_dir": str(text),
        "pixel_width": 854, "pixel_height": 480, "frame_rate": 15,
        "frame_width": 128 / 9, "frame_height": 8,
        "disable_caching": True, "verbosity": "WARNING", "progress_bar": "none",
    }):
        scene = ScheduleProbe(skip_animations=True)
        scene.voiceover_settings = settings
        error = None
        try:
            scene.render()
        except (ValueError, FileNotFoundError, IndexError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        motion_end = max((event["end"] for event in events if event["kind"] == "animation"), default=0)
        words = [word for cue in track.cues for word in cue["words"]]
        return {
            "scene": number, "status": "failed" if error else "schedule passed",
            "error": error, "voice": settings.voice, "rate": settings.rate,
            "audio_seconds": track.duration, "target_seconds": track.expected_duration,
            "allocated_video_seconds": allocation, "provisional_video_seconds": provisional,
            "audio_over_allocation_seconds": max(0, track.duration - allocation),
            "requested_minimum_tail_seconds": minimum_tail if provisional_budget else None,
            "extra_allocation_required_seconds": max(0, provisional - allocation),
            "elapsed_seconds": scene.time, "video_seconds": provisional,
            "provisional_budget": provisional_budget, "schedule_error": error,
            "last_word_end_seconds": words[-1]["end"],
            "last_motion_end_seconds": motion_end,
            "static_after_audio_seconds": max(0, provisional - max(track.duration, motion_end)),
            "holds_longer_than_four_seconds": [hold for hold in holds if hold["wait_seconds"] > 4],
            "holds": holds, "events": events, "sync_events": scene.sync_events,
            "limits": "Schedule-only diagnostic. No audiovisual playback, pronunciation or subtitle-layout validation.",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, nargs="+", choices=SCENES, default=sorted(SCENES))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--minimum-tail", type=float, default=0.6)
    parser.add_argument("--provisional-budget", action="store_true",
                        help="Diagnose scheduling with audio + tail when the official scene budget is too short")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/timeline_check.json")
    args = parser.parse_args()
    if args.minimum_tail < 0:
        parser.error("minimum tail must be nonnegative")
    settings = VoiceoverSettings.load(args.config)
    rows = []
    for number in args.scene:
        try:
            row = inspect_scene(number, settings, minimum_tail=args.minimum_tail,
                                provisional_budget=args.provisional_budget)
        except Exception as exc:
            row = {"scene": number, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                   "schedule_error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        print(f"Scene {number:02d}: {row.get('schedule_error') or 'schedule passed'}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows,
                                     ensure_ascii=False, indent=2), encoding="utf-8")
    if any(row["schedule_error"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
