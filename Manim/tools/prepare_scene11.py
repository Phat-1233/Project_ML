"""Refresh Scene 11's measured metadata from existing audio; never render.

Create missing audio first with tools/prepare_voiceover.py --scene 11.
This command validates the script against the curves, reuses the signed cache,
and updates only Scene 11 plus downstream absolute offsets and aggregate timing.
"""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.figure2_paper import evidence_narration, load_figure2_data, midpoint_comparison
from mixup_visuals.narration import load_narrations
from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, TIMELINE_PATH, load_video_timeline, video_segments
from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover, timing_report
from scene11_evidence import Scene11Evidence, evidence_beats


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    settings = VoiceoverSettings.load()
    series, provenance = load_figure2_data()
    narration = load_narrations(settings.spec_path)[11]
    if narration.text != evidence_narration(series):
        raise ValueError("Scene11 narration must match the data-derived evidence_narration before preparing audio")
    track = ensure_voiceover(11, settings, allow_synthesis=False)
    if track.audio_path is None:
        raise FileNotFoundError("Prepare the final Scene11 voiceover before updating its timeline")
    if not math.isfinite(track.duration) or track.duration <= 0:
        raise ValueError("Scene11 WAV duration must be positive and finite")
    manifest = json.loads(track.audio_path.with_name("manifest.json").read_text(encoding="utf-8"))
    resolver = Scene11Evidence.__new__(Scene11Evidence)
    resolver.scene_id, resolver.sync_events = 11, []
    resolver._speech_words = [word for cue in track.cues for word in cue["words"]]
    sync = []
    beats = evidence_beats(series)
    if len(beats) != len(Scene11Evidence.BEAT_EFFECTS):
        raise ValueError("Every Scene11 speech anchor needs exactly one effect description")
    for beat, (phrase, effect) in enumerate(zip(beats, Scene11Evidence.BEAT_EFFECTS), 1):
        start, end = resolver.phrase_span(phrase)
        sync.append({
            "scene": 11, "beat": beat, "effect": effect, "english_phrase": phrase,
            "occurrence": 1, "timestamp_seconds": start, "phrase_end_seconds": end,
            "timestamp_source": "final Edge TTS WordBoundary events; signed word_timing.json",
            "audio_sha256": manifest["files"]["narration.wav"],
            "status": "measured; no render or listening review",
        })
    timeline = load_video_timeline()
    # Keep both charts after the recording, then cut on the shared frame grid.
    allocation = math.ceil((track.duration + Scene11Evidence.FINAL_HOLD_SECONDS) * 15) / 15
    for field in ("handoff_start_seconds", "handoff_animation_seconds", "pre_handoff_hold_seconds"):
        timeline["scenes"]["11"].pop(field, None)
    timeline["scenes"]["11"].update(
        video_seconds=allocation, audio_seconds=track.duration,
        final_frame_hold_seconds=Scene11Evidence.FINAL_HOLD_SECONDS,
        final_hold_seconds=allocation-track.duration,
        audio_sync_status="original dual-chart narration and alignment retained; frozen final results then direct cut to Scene12; no outgoing handoff",
    )
    offset = 0
    for key, seconds in video_segments(timeline):
        entry = timeline["chapter_transitions"][key] if isinstance(key, str) else timeline["scenes"][str(key)]
        entry["start_seconds"] = offset
        offset += seconds
        entry["end_seconds"] = offset
    timeline["target_total_seconds"] = offset
    timeline["allocation_reason"] += (
        " "
        f"Scene11 shows both Figure 2 charts simultaneously in {allocation}s; the accepted "
        f"{track.duration:.3f}s narration is followed by a {Scene11Evidence.FINAL_HOLD_SECONDS}s final-frame hold and direct cut. "
        "All other scene durations/audio are preserved; downstream absolute offsets follow Scene11."
    )
    write_json(ROOT / "scripts/english_sync_11.json", sync)
    write_json(TIMELINE_PATH, timeline)
    load_video_timeline()

    offline = replace(settings, enabled=False)
    tracks = {number: ensure_voiceover(number, offline, allow_synthesis=False) for number in ACTIVE_SCENE_IDS}
    tracks = {number: item for number, item in tracks.items() if item.audio_path}
    report = timing_report(tracks, settings)
    report.update(complete=len(tracks) == len(ACTIVE_SCENE_IDS), errors={}, attempt_errors=[])
    write_json(settings.cache_dir / "timing_report.json", report)

    output = ROOT / "reports/scene11_dual_chart_proposal"
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "source_pdf_sha256": provenance["source_pdf_sha256"],
        "source_csv_sha256": provenance["csv_sha256"],
        "source_type": provenance["source_type"],
        "lambda": 0.5,
        "metrics": {
            metric: {**asdict(stats := midpoint_comparison(series, metric)),
                     "absolute_reduction": stats.absolute_reduction,
                     "relative_reduction_pct": stats.relative_reduction_pct}
            for metric in ("miss_rate_pct", "grad_norm")
        },
        "narration": narration.text, "audio_path": str(track.audio_path),
        "audio_seconds": track.duration, "video_seconds": allocation,
        "final_hold_seconds": allocation-track.duration,
        "requested_final_hold_seconds": Scene11Evidence.FINAL_HOLD_SECONDS,
        "cut_to_scene": 12,
        "simultaneous_curve_start_seconds": sync[0]["timestamp_seconds"],
        "simultaneous_curve_fade_seconds": 0.6,
        "curve_observation_seconds": allocation-sync[0]["timestamp_seconds"],
        "fully_visible_curve_seconds": allocation-sync[0]["timestamp_seconds"]-0.6,
        "curve_observation_fraction": (allocation-sync[0]["timestamp_seconds"])/allocation,
        "fully_visible_curve_fraction": (allocation-sync[0]["timestamp_seconds"]-0.6)/allocation,
        "sync": sync, "visual_review": "not performed", "listening_review": "not performed",
    }
    write_json(output / "data_and_timing.json", summary)
    print(f"Scene11: {track.duration:.3f}s WAV; {allocation}s video; total {offset}s. No render performed.")


if __name__ == "__main__":
    main()
