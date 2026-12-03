"""Generate/reuse standalone scene audio, timed subtitles and a timing report."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.narration import load_narrations
from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover, timing_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, nargs="+", help="Scene numbers (default: all 13)")
    parser.add_argument("--config", type=Path, help="Voiceover JSON configuration")
    parser.add_argument("--paragraphs", action="store_true",
                        help="Create missing audio using one TTS request per original paragraph")
    args = parser.parse_args()
    settings = replace(VoiceoverSettings.load(args.config), enabled=True)
    narrations = load_narrations(settings.spec_path)
    ids = args.scene or sorted(narrations)
    if any(scene_id not in narrations for scene_id in ids):
        parser.error("Scene number is not present in the specification")
    # Sequential requests avoid overwhelming the online service; every completed
    # scene is cached immediately and can survive an interrupted batch.
    errors = {}
    for scene_id in ids:
        try:
            cached = ensure_voiceover(scene_id, replace(settings, enabled=False))
            track = ensure_voiceover(scene_id, settings, paragraph_requests=args.paragraphs)
            print(f"Scene {scene_id:02d}: {track.duration:.3f}s (planned {track.expected_duration:.0f}s) | {track.audio_path}", flush=True)
            if not cached.audio_path and scene_id != ids[-1]:
                time.sleep(2)
        except Exception as exc:
            errors[scene_id] = f"{type(exc).__name__}: {exc}"
            print(f"Scene {scene_id:02d}: FAILED: {errors[scene_id]}", file=sys.stderr, flush=True)
    # Include all currently available tracks, even after preparing a subset.
    offline = replace(settings, enabled=False)
    tracks = {scene_id: track for scene_id in narrations
              if (track := ensure_voiceover(scene_id, offline)).audio_path is not None}
    report = timing_report(tracks, settings)
    report["complete"] = len(tracks) == len(narrations)
    report["errors"] = {scene_id: message for scene_id, message in errors.items() if scene_id not in tracks}
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.cache_dir / "timing_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Timing report: {report_path}")
    print(f"Total prepared audio: {report['actual_total_seconds']:.3f}s / planned {report['expected_total_seconds']:.0f}s")
    if report["exceeds_10_minutes"]:
        print("NOTE: Actual narration exceeds the specification's 10-minute course target.")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
