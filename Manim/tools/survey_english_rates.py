"""Measure common Edge TTS rates on representative scenes; keep all audio cached.

This is an explicit preparation command. It does not change voiceover.json or
retime existing audio. A chosen rate must be applied once in the shared config.
"""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.narration import load_narrations
from mixup_visuals.voiceover import (VoiceoverSettings, cache_key,
                                    prepare_cached_voiceover, REQUEST_PAUSE_SECONDS,
                                    SERVICE_RETRY_DELAY_SECONDS)


def _key(row):
    return row["rate"], row["scene"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", type=int, default=[1, 6, 10])
    parser.add_argument("--rates", nargs="+", default=["+0%", "+5%", "+10%", "+15%", "+20%"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--retries", type=int, choices=(0, 1), default=1,
                        help="One optional application retry after 10s for service close 1006 (default: 1)")
    args = parser.parse_args(argv)
    settings = replace(VoiceoverSettings.load(args.config), enabled=True)
    narrations = load_narrations(settings.spec_path)
    path = settings.cache_dir / "rate_survey.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    identity = {name: getattr(settings, name) for name in ("voice", "language", "pitch", "volume")}
    if previous and any(previous.get(name) != value for name, value in identity.items()):
        raise ValueError(f"Existing rate survey has a different voice/language/prosody: {path}")
    rows = {}
    for row in previous.get("measurements", []):
        if row["scene"] not in narrations:
            continue
        expected = cache_key(narrations[row["scene"]], replace(settings, rate=row["rate"]))
        recorded = row.get("cache_key", Path(row["audio_path"]).parent.name)
        if recorded == expected:
            rows[_key(row)] = row
    errors = {_key(row): row for row in previous.get("errors", [])}
    history = previous.get("attempt_errors", previous.get("errors", [])).copy()
    rates = list(dict.fromkeys([*previous.get("candidate_rates", []), *args.rates]))
    scenes = list(dict.fromkeys([*previous.get("representative_scenes", []), *args.scene]))

    def save():
        payload = {**identity, "representative_scenes": scenes, "candidate_rates": rates,
                   "measurements": list(rows.values()), "errors": list(errors.values()),
                   "attempt_errors": history,
                   "complete": all((rate, scene) in rows for rate in rates for scene in scenes),
                   "throttle_seconds_after_new_recording": REQUEST_PAUSE_SECONDS,
                   "application_retries_on_service_1006": args.retries,
                   "retry_delay_seconds": SERVICE_RETRY_DELAY_SECONDS,
                   "selection": previous.get("selection", "Apply one reviewed common rate in voiceover.json, then prepare the active video scenes.")}
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    for rate in args.rates:
        candidate = replace(settings, rate=rate)
        for scene_id in args.scene:
            narration = narrations[scene_id]
            def failed_attempt(exc, attempt, retrying):
                error = {"scene": scene_id, "rate": rate,
                         "error": f"{type(exc).__name__}: {exc}",
                         "attempt": attempt, "retrying": retrying,
                         "recorded_at_utc": datetime.now(timezone.utc).isoformat()}
                errors[(rate, scene_id)] = error
                history.append(dict(error))
                save()
                print(error, file=sys.stderr, flush=True)

            try:
                track, _ = prepare_cached_voiceover(scene_id, candidate,
                                                    retries=args.retries, on_error=failed_attempt)
            except Exception as exc:
                raise SystemExit(1) from exc
            row = {"scene": scene_id, "rate": rate, "audio_seconds": track.duration,
                       "target_seconds": narration.expected_duration,
                       "headroom_seconds": narration.expected_duration - track.duration,
                       "words_per_minute": len(narration.text.split()) * 60 / track.duration,
                       "audio_path": str(track.audio_path),
                       "cache_key": cache_key(narration, candidate),
                       "word_timing_source": "edge-tts-WordBoundary",
                       "listening_review": "not performed"}
            rows[(rate, scene_id)] = row
            errors.pop((rate, scene_id), None)
            save()
            print(f"{rate} Scene {scene_id:02d}: {track.duration:.3f}s / "
                  f"{narration.expected_duration:.0f}s, {row['words_per_minute']:.1f} WPM", flush=True)


if __name__ == "__main__":
    main()
