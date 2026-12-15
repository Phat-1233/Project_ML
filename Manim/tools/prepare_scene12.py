"""Prepare only Scene 12 speech and record evidence; never train or render."""

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.narration import load_narrations
from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, video_segments
from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover, prepare_cached_voiceover

REPORTS = ROOT / "reports/scene12"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def video_timestamp(seconds):
    """Keep fractional scene allocations when filling specification times."""
    minutes, remainder = divmod(round(seconds, 3), 60)
    clock_seconds = f"{remainder:06.3f}".rstrip("0").rstrip(".")
    return f"{int(minutes):02d}:{clock_seconds}"


def snapshot():
    """Capture the current dirty working tree, including every unrelated cache."""
    settings = VoiceoverSettings.load()
    files = {}
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT).as_posix()
        if (not path.is_file() or any(part in {"media", "__pycache__", "reports"}
                                     for part in path.relative_to(ROOT).parts)):
            continue
        files[relative] = digest(path)
    narrations = load_narrations(settings.spec_path)
    baseline = {
        "files": files,
        "narrations": {str(number): item.text for number, item in narrations.items()},
        "timeline": json.loads((ROOT / "scripts/english_timeline.json").read_text(encoding="utf-8")),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    destination = REPORTS / "before_changes.json"
    if destination.exists():
        raise FileExistsError(f"Keep the original baseline: {destination}")
    destination.write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_audio():
    settings = replace(VoiceoverSettings.load(), enabled=True)
    track, created = prepare_cached_voiceover(12, settings)
    print(json.dumps({"audio_seconds": track.duration, "created": created,
                      "path": str(track.audio_path)}, indent=2), flush=True)


def finalize():
    """Choose allocation only after measuring the final WAV and word alignment."""
    from mixup_visuals.corrupted_labels import data_provenance, load_corrupted_results
    from scene12_memorization import Scene12Memorization

    settings = VoiceoverSettings.load()
    track = ensure_voiceover(12, settings, allow_synthesis=False)
    # Preserve the completed result card, then cut directly to Conclusion.
    result_hold = Scene12Memorization.RESULT_HOLD_SECONDS
    allocation = math.ceil((track.duration + result_hold) * 15) / 15
    path = ROOT / "scripts/english_timeline.json"
    timeline = json.loads(path.read_text(encoding="utf-8"))
    baseline = json.loads((REPORTS / "before_changes.json").read_text(encoding="utf-8"))
    for field in ("handoff_start_seconds", "handoff_animation_seconds", "pre_handoff_hold_seconds"):
        timeline["scenes"]["12"].pop(field, None)
    timeline["scenes"]["12"].update({
        "video_seconds": allocation,
        "audio_seconds": track.duration,
        "result_hold_seconds": result_hold,
        "final_frame_hold_seconds": result_hold,
        "final_hold_seconds": allocation - track.duration,
        "audio_sync_status": "original WAV and alignment retained; frozen final result card then direct cut to Scene13; no outgoing handoff",
    })
    ordered = timeline["scenes"]
    offset = 0
    for key, seconds in video_segments(timeline):
        item = timeline["chapter_transitions"][key] if isinstance(key, str) else ordered[str(key)]
        item["start_seconds"] = offset
        offset += seconds
        item["end_seconds"] = offset
    timeline["target_total_seconds"] = offset
    timeline["reserved_scenes"].pop("12", None)
    timeline["allocation_reason"] += f" Scene12 allocation is its unchanged WAV plus {result_hold}s result-card hold, rounded to the shared 15/30fps grid; direct cut to Conclusion without an outgoing handoff."
    path.write_text(json.dumps(timeline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    spec = settings.spec_path.read_text(encoding="utf-8")
    spec = spec.replace("**Thời lượng:** 30 giây; **Video phân bổ:** pending Scene 12 WAV measurement",
                        f"**Thời lượng:** {allocation} giây; **Video phân bổ:** {allocation}s; WAV {track.duration:.3f}s")
    spec = spec.replace("SCENE12_TOTAL_PENDING", f"{offset:g}s ({video_timestamp(offset)})")
    spec = spec.replace("SCENE12_ALLOCATION_PENDING", f"{allocation}s")
    scene_end = ordered["12"]["end_seconds"]
    spec = spec.replace("SCENE12_END_PENDING", video_timestamp(scene_end))
    spec = spec.replace("VIDEO_END_PENDING", video_timestamp(offset))
    settings.spec_path.write_text(spec, encoding="utf-8")
    words = [word for cue in track.cues for word in cue["words"]]
    probe = Scene12Memorization.__new__(Scene12Memorization)
    probe.scene_id, probe._speech_words, probe.sync_events = 12, words, []
    anchors = []
    effects = (
        "Introduce the unchanged Cat image", "Replace only the Cat label with Dog",
        "Expand to ten correctly labeled schematic samples", "Corrupt eight labels simultaneously",
        "Show balanced method panels and reproduction source", "Reveal ERM corrupted-label error",
        "Introduce the clean-test metric", "Reveal ERM final test error",
        "Reveal Mixup corrupted-label error and interpretation", "Reveal Mixup final test error",
        "Lift the memorization takeaway into the closing card; count ERM final test error on a 0-100% scale",
        "Pulse the cyan not-equal sign; count Mixup final test error on the same 0-100% scale",
        "Emphasize generalization and Mixup; reveal the relative test-error reduction and experimental conditions",
    )
    for beat, (phrase, effect) in enumerate(zip(Scene12Memorization.BEATS, effects, strict=True), 1):
        start, end = probe.phrase_span(phrase)
        anchors.append({"scene": 12, "beat": beat, "effect": effect,
                        "english_phrase": phrase, "occurrence": 1,
                        "timestamp_seconds": start, "phrase_end_seconds": end,
                        "timestamp_source": "final Edge WordBoundary; signed word_timing.json",
                        "audio_sha256": digest(track.audio_path),
                        "status": "measured final audio; no render or listening review"})
    (ROOT / "scripts/english_sync_12.json").write_text(
        json.dumps(anchors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    provenance = data_provenance(load_corrupted_results())
    with zipfile.ZipFile(ROOT.parent / "Source/results/exp 3.4/3.4/exp34_report.xlsx") as workbook:
        names = workbook.namelist()
        sheet_tree = ET.fromstring(workbook.read("xl/workbook.xml"))
        provenance["workbook_sheets"] = [sheet.attrib["name"] for sheet in sheet_tree.iter()
                                         if sheet.tag.endswith("}sheet")]
        provenance["workbook_metadata"] = (workbook.read("docProps/core.xml").decode("utf-8")
                                            if "docProps/core.xml" in names else "No docProps/core.xml supplied")
    (REPORTS / "data_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"audio_seconds": track.duration, "scene_seconds": allocation,
                      "video_total_seconds": offset,
                      "preserved_other_durations": all(
                          timeline["scenes"][key]["video_seconds"] == item["video_seconds"]
                          for key, item in baseline["timeline"]["scenes"].items())}, indent=2))


def audit():
    """Record preservation and test evidence, distinguishing timing from renders."""
    from mixup_visuals.corrupted_labels import load_corrupted_results
    from mixup_visuals.video_timeline import load_video_timeline

    settings = VoiceoverSettings.load()
    track = ensure_voiceover(12, settings, allow_synthesis=False)
    timeline = load_video_timeline()
    baseline = json.loads((REPORTS / "before_changes.json").read_text(encoding="utf-8"))
    narrations = load_narrations(settings.spec_path)
    changed = [relative for relative, checksum in baseline["files"].items()
               if not (ROOT / relative).is_file() or digest(ROOT / relative) != checksum]
    scene_sources = [name for name in baseline["files"]
                     if Path(name).parent == Path(".") and Path(name).name.startswith("scene")]
    audio_files = [name for name in baseline["files"]
                   if name.startswith("assets/voiceover_en/") and name != "assets/voiceover_en/timing_report.json"]
    tests = {}
    final_cases = {}
    for path in sorted(REPORTS.glob("*tests*.xml"), key=lambda path: path.stat().st_mtime_ns):
        tree = ET.parse(path)
        suites = tree.getroot().findall("testsuite")
        tests[path.name] = {
            key: sum(int(suite.get(key, 0)) for suite in suites)
            for key in ("tests", "failures", "errors", "skipped")
        }
        tests[path.name]["failed_cases"] = [case.attrib["name"] for suite in suites
                                             for case in suite.findall("testcase")
                                             if case.find("failure") is not None or case.find("error") is not None]
        for suite in suites:
            for case in suite.findall("testcase"):
                key = f"{case.get('classname')}::{case.get('name')}"
                final_cases[key] = ("failed" if case.find("failure") is not None or case.find("error") is not None
                                    else "skipped" if case.find("skipped") is not None else "passed")
    allocation = timeline["scenes"]["12"]
    report = {
        "scene": 12,
        "modified_existing_files": [name for name in changed if name != "tools/prepare_scene12.py"],
        "new_implementation_files": ["scene12_memorization.py", "mixup_visuals/corrupted_labels.py",
                                     "tools/prepare_scene12.py", "tests/test_scene12_memorization.py",
                                     "scripts/english_sync_12.json", "reports/scene12/"],
        "preservation": {
            "other_scene_code_unchanged": not set(changed).intersection(scene_sources),
            "all_preexisting_voiceover_files_unchanged": not set(changed).intersection(audio_files),
            "preexisting_voiceover_files_checked": len(audio_files),
            "other_narrations_unchanged": all(narrations[int(key)].text == value
                                               for key, value in baseline["narrations"].items()),
            "other_scene_durations_unchanged": all(timeline["scenes"][key]["video_seconds"] == value["video_seconds"]
                                                    for key, value in baseline["timeline"]["scenes"].items()),
        },
        "results": {method: {"training_corrupted_percent": value.training.mean,
                              "final_test_percent": value.test.mean}
                    for method, value in load_corrupted_results().items()},
        "voiceover": {"path": str(track.audio_path.relative_to(ROOT)), "sha256": digest(track.audio_path),
                      "seconds": track.duration, "voice": settings.voice, "language": settings.language,
                      "rate": settings.rate, "pitch": settings.pitch, "volume": settings.volume},
        "scene_allocated_seconds": allocation["video_seconds"],
        "cut_to_scene": 13,
        "final_hold_seconds": allocation["final_hold_seconds"],
        "video_total_allocated_seconds": timeline["target_total_seconds"],
        "rendered_container_seconds": None,
        "tests": tests,
        "final_test_summary": {"unique_cases": len(final_cases),
                               "passed": sum(value == "passed" for value in final_cases.values()),
                               "remaining_failures": [key for key, value in final_cases.items() if value == "failed"]},
        "unavailable_external_fixtures": ["Source/results/visualization_element/candidates.json"]
            if not (ROOT.parent / "Source/results/visualization_element/candidates.json").is_file() else [],
        "no_scene_frame_or_video_rendered": True,
        "visual_and_listening_review": "pending user's separately requested render/preview",
        "limitations": [
            "80% is nominal random relabeling, which can retain a class; the eight wrong schematic labels are illustrative",
            "No run-specific architecture/config, epoch logs, seed IDs, noise masks or aggregation code supplied",
            "Reported dispersion type unverified; omitted from the video",
            "Scene11 retains its Figure2 charts until the cut; Scene12 retains its result card until the cut to Scene13 Conclusion",
            "Timing tests measure the animation clock; no encoded video duration or subjective audiovisual review claimed",
        ],
    }
    (REPORTS / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"preservation": report["preservation"], "tests": tests}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "audio", "finalize", "audit"))
    action = parser.parse_args().action
    {"snapshot": snapshot, "audio": prepare_audio, "finalize": finalize, "audit": audit}[action]()
