"""Generate/reuse standalone scene audio, timed subtitles and a timing report."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.narration import load_narrations
from mixup_visuals.video_timeline import active_scene_ids
from mixup_visuals.voiceover import (VoiceoverSettings, ensure_voiceover, timing_report,
                                    prepare_cached_voiceover)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, nargs="+", help="Scene numbers (default: active video sequence)")
    parser.add_argument("--config", type=Path, help="Voiceover JSON configuration")
    parser.add_argument("--paragraphs", action="store_true",
                        help="Create missing audio using one TTS request per original paragraph")
    parser.add_argument("--survey", action="store_true", help="Measure representative scenes at five common rates")
    parser.add_argument("--rates", nargs="+", help="Survey candidate common rates (default: +0%% +5%% +10%% +15%% +20%%)")
    parser.add_argument("--retries", type=int, choices=(0, 1), default=1,
                        help="Preparation application retries after service close 1006 (default: 1)")
    parser.add_argument("--diagnose", action="store_true", help="Diagnose service access with the same Andrew voice, without final cache entries")
    args = parser.parse_args()
    if args.survey:
        from survey_english_rates import main as survey_main
        forwarded = []
        if args.scene:
            forwarded += ["--scene", *map(str, args.scene)]
        if args.rates:
            forwarded += ["--rates", *args.rates]
        if args.config:
            forwarded += ["--config", str(args.config)]
        forwarded += ["--retries", str(args.retries)]
        survey_main(forwarded)
        return
    if args.diagnose:
        from diagnose_english_tts import main as diagnose_main
        diagnose_main(args.config)
        return
    settings = replace(VoiceoverSettings.load(args.config), enabled=True)
    all_narrations = load_narrations(settings.spec_path)
    narrations = {number: all_narrations[number] for number in active_scene_ids()}
    ids = args.scene or sorted(narrations)
    if any(scene_id not in narrations for scene_id in ids):
        parser.error("Scene number is not present in the specification")
    # Sequential requests avoid overwhelming the online service; every completed
    # scene is cached immediately and can survive an interrupted batch.
    errors = {}
    attempt_errors = []
    for scene_id in ids:
        def failed_attempt(exc, attempt, retrying):
            entry = {"scene": scene_id, "attempt": attempt, "retrying": retrying,
                     "error": f"{type(exc).__name__}: {exc}"}
            attempt_errors.append(entry)
            print(f"Scene {scene_id:02d}: attempt {attempt} failed: {entry['error']}",
                  file=sys.stderr, flush=True)

        try:
            track, _ = prepare_cached_voiceover(scene_id, settings,
                                               paragraph_requests=args.paragraphs,
                                               retries=args.retries, on_error=failed_attempt)
            print(f"Scene {scene_id:02d}: {track.duration:.3f}s (planned {track.expected_duration:.0f}s) | {track.audio_path}", flush=True)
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
    report["attempt_errors"] = attempt_errors
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    report_path = settings.cache_dir / "timing_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Timing report: {report_path}")
    print(f"Total prepared audio: {report['actual_total_seconds']:.3f}s / planned {report['expected_total_seconds']:.0f}s")
    if report["exceeds_10_minutes"]:
        print("NOTE: Actual narration exceeds the specification's 10-minute course target.")
    if report["exceeds_target_audio_budget"]:
        print("ERROR: Narration exceeds the current video timeline budget.")
        raise SystemExit(1)
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
