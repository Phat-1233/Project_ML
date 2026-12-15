"""Validate Scene00 assets, final audio and preservation without rendering."""

import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.introduction_data import EXPERIMENT, digest, load_intro_assets, selected_predictions
from mixup_visuals.narration import load_narrations
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.video_timeline import load_video_timeline
from mixup_visuals.voiceover import CACHE_VERSION, VoiceoverSettings, cache_key, ensure_voiceover
from scene00_introduction import TRIGGERS


def main():
    settings = VoiceoverSettings.load()
    timeline = load_video_timeline()
    manifest = load_intro_assets()
    source_path = EXPERIMENT / "candidates.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if digest(source_path) != manifest["candidates_sha256"] or selected_predictions(source) != manifest["pairs"]:
        raise ValueError("Scene00 evidence no longer matches the supplied experiment")
    track = ensure_voiceover(0, settings, allow_synthesis=False)
    narration = load_narrations(settings.spec_path)[0]
    # Phrase resolution needs only final cues; no Scene/renderer is constructed.
    probe = NarratedScene.__new__(NarratedScene)
    probe.scene_id = 0
    probe._speech_words = [word for cue in track.cues for word in cue["words"]]
    probe.sync_events = []
    triggers = []
    for phrase in TRIGGERS:
        start, end = probe.phrase_span(phrase, occurrence=1)
        triggers.append({"scene": 0, "english": phrase, "occurrence": 1,
                         "start": start, "end": end, "source": "final_english_word_alignment"})
    allocation = timeline["scenes"]["0"]["video_seconds"]
    if track.duration > allocation or allocation != narration.expected_duration:
        raise ValueError("Scene00 audio does not fit its official allocation")
    if narration.leading_silence_seconds != 1 or triggers[0]["start"] < 1:
        raise ValueError("Scene00 must wait one second before its first spoken word")
    baseline = json.loads((ROOT / "reports/scene00_opening_preservation_baseline.json").read_text(encoding="utf-8"))
    allowed = {
        "README.md", "scene00_introduction.py", "mixup_visuals/introduction_data.py",
        "mixup_visuals/introduction_visuals.py", "mixup_visuals/narration.py", "mixup_visuals/voiceover.py",
        "scripts/Mixup_Scene_Specification_EN.md", "scripts/english_timeline.json",
        "scripts/english_sync_00.json", "assets/cifar100/manifest.json",
        "assets/voiceover_en/timing_report.json", "tests/test_introduction.py", "tests/test_voiceover_lead_in.py",
        "tools/check_introduction.py", "tools/prepare_intro_assets.py",
    }
    preserved = {name: checksum for name, checksum in baseline["files"].items() if name not in allowed}
    changed = [name for name, checksum in preserved.items()
               if not (ROOT / name).is_file() or digest(ROOT / name) != checksum]
    if changed:
        raise ValueError(f"Existing files changed outside Scene00 integration scope: {changed}")
    specification = settings.spec_path.read_text(encoding="utf-8")
    def normalize(block):
        return re.sub(r"\d\d:\d\d[–—]\d\d:\d\d", "ABSOLUTE_TIME", block)
    for number, old in baseline["scene_specifications"].items():
        block = re.search(r"^## Scene " + f"{int(number):02d}" +
                          r".*?(?=^## Scene |^# Ghi chú|\Z)", specification, re.M | re.S).group()
        if normalize(block) != normalize(old):
            raise ValueError(f"Existing Scene{number} specification changed beyond absolute offsets")
    for number, old in baseline["timeline"]["scenes"].items():
        if number == "0":
            continue
        row = timeline["scenes"][number]
        if any(row[key] != value for key, value in old.items()
               if key not in ("start_seconds", "end_seconds")):
            raise ValueError(f"Existing Scene{number} allocation changed")
        offset = allocation - baseline["timeline"]["scenes"]["0"]["video_seconds"]
        if any(row[key] != old[key] + offset for key in ("start_seconds", "end_seconds")):
            raise ValueError(f"Existing Scene{number} absolute offsets shifted incorrectly")
    narrations = load_narrations(settings.spec_path)
    if any(cache_key(narrations[int(number)], settings) != key
           for number, key in baseline["cache_keys"].items() if number != "0"):
        raise ValueError("An existing scene's voiceover cache identity changed")
    directory = track.audio_path.parent
    sync = {
        "audio_sha256": digest(track.audio_path), "cache_key": cache_key(narration, settings),
        "narration_sha256": hashlib.sha256(narration.text.encode("utf-8")).hexdigest(),
        "pipeline_version": CACHE_VERSION, "triggers": triggers,
        "leading_silence_seconds": narration.leading_silence_seconds,
    }
    (ROOT / "scripts/english_sync_00.json").write_text(
        json.dumps(sync, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "status": "passed", "scope": "Offline data/cache/source validation only; no render or listening review.",
        "audio_path": str(track.audio_path), "audio_seconds": track.duration,
        "leading_silence_seconds": narration.leading_silence_seconds,
        "speech_seconds": track.duration - narration.leading_silence_seconds,
        "video_seconds": allocation, "video_total_seconds": timeline["target_total_seconds"],
        "source_directory": str(EXPERIMENT), "pairs": manifest["pairs"],
        "source_image_checks": manifest["checks"], "triggers": triggers,
        "unchanged_existing_files": len(preserved), "changed_existing_files": changed,
        "unchanged_existing_scene_specifications_except_absolute_times": len(baseline["scene_specifications"]),
        "cache_metadata_sha256": {path.name: digest(path) for path in directory.iterdir() if path.is_file()},
        "limitations": ["Training identities rely on the supplied experiment metadata, as requested; full dataset not downloaded.",
                        "Supplied reference sheet is candidates.png; candidates.webp was not supplied.",
                        "Visual preview and audio listening are pending the user's render."],
    }
    (ROOT / "reports/scene00_opening_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Scene00 passed: {track.duration:.3f}s audio, {allocation}s video, "
          f"{timeline['target_total_seconds']}s total; {len(preserved)} existing files unchanged.")


if __name__ == "__main__":
    main()
