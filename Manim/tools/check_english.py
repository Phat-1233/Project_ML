"""Audit final English cache/preview data and write a reproducible migration report.

This validates metadata and encoded durations; it does not claim human listening
or a complete visual playback review. Run after render.py --all --quality preview.
"""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.narration import load_narrations
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover, cache_key, PRONUNCIATIONS
from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, load_video_timeline, video_segments


def original_duration(number, narration, settings, survey):
    """Keep a measured +0% baseline when the final common rate changes."""
    candidate = replace(settings, rate="+0%", enabled=True)
    try:
        track = ensure_voiceover(number, candidate, allow_synthesis=False, load_word_timing=False)
        return track.duration, "validated +0% audio cache"
    except (FileNotFoundError, ValueError, KeyError, OSError):
        pass
    identity = all(survey.get(name) == getattr(settings, name)
                   for name in ("voice", "language", "pitch", "volume"))
    expected = cache_key(narration, candidate)
    for item in survey.get("measurements", []):
        key = item.get("cache_key", Path(item.get("audio_path", "")).parent.name)
        if identity and item.get("scene") == number and item.get("rate") == "+0%" and key == expected:
            return item["audio_seconds"], "identity-matched recorded +0% survey measurement"
    return None, "not measured for current source and pronunciation identity"


def read_video(path, fps):
    import av
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        video_end = float(((stream.start_time or 0) + stream.duration) * stream.time_base)
        audio_end = max((float(((item.start_time or 0) + item.duration) * item.time_base)
                         for item in movie.streams.audio), default=None)
        return {"video_seconds": float(stream.duration * stream.time_base), "frames": stream.frames,
                "frame_count_seconds": stream.frames / fps, "frame_rate": fps,
                "audio_streams": len(movie.streams.audio),
                "video_end_seconds": video_end, "audio_end_seconds": audio_end}


def source_occurrences(text, phrase):
    tokens, target = NarratedScene._tokens(text), NarratedScene._tokens(phrase)
    return sum(tokens[index:index + len(target)] == target
               for index in range(len(tokens) - len(target) + 1)) if target else 0


def silent_preflight_report():
    reviews = {}
    first = ROOT / "media/english_preflight/review_01_05.json"
    latter = ROOT / "reports/silent_motion_review_06_12.json"
    records = json.loads(first.read_text(encoding="utf-8")) if first.exists() else []
    records += json.loads(latter.read_text(encoding="utf-8")).get("scenes", []) if latter.exists() else []
    for item in records:
        match = re.search(r"scene(\d+)", item.get("movie_path", item.get("movie", "")))
        if match:
            reviews[int(match.group(1))] = item
    rows = []
    for path in sorted((ROOT / "media/english_preflight/videos/480p15").glob("*.render.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        if item["scene"] not in ACTIVE_SCENE_IDS:
            continue
        movie = Path(item["movie_path"])
        if not movie.is_file():
            continue
        review = reviews.get(item["scene"], {})
        samples = item.get("visual_review_seconds", review.get("sampled_frames_reviewed", review.get("sampled_seconds", [])))
        rows.append({"scene": item["scene"], "movie_path": str(movie),
                     **read_video(movie, float(item.get("frame_rate", 15))),
                     "sampled_frames_reviewed": samples,
                     "visual_review": "sampled frames reviewed" if samples else "pending",
                     "review_limits": "Silent motion only; no English audio, subtitle or word-trigger synchronization review."})
    return {"kind": "separate silent motion preflight, never final English audiovisual preview", "scenes": rows,
            "rendered_scenes": len(rows), "encoded_total_seconds": sum(item["video_seconds"] for item in rows),
            "frame_count_total_seconds": sum(item["frame_count_seconds"] for item in rows),
            "total_frames": sum(item["frames"] for item in rows),
            "reviewed_sample_count": sum(len(item["sampled_frames_reviewed"]) for item in rows)}


def technical_report():
    task_modules = {"narration", "voiceover", "word_alignment", "captions", "narrated_scene", "english_sync", "evidence_visuals"}
    result = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=normal", "--", "Visualization"],
                            cwd=ROOT.parent, capture_output=True, text=True, encoding="utf-8", check=False)
    files, other = [], []
    preexisting = {"README.md", "mixup_visuals/narrated_scene.py", "scripts/Mixup_Scene_Specification_EN.md",
                   "tests/test_augmentation.py", "tests/test_input_interpolation.py", "tests/test_mixup_intro.py",
                   "tests/test_narrated_scene.py", "tests/test_narration.py", "tests/test_scene04_timing.py", "tests/test_scene05_timing.py"}
    for line in result.stdout.splitlines():
        name = line[3:].replace("\\", "/").removeprefix("Visualization/")
        owned = (name in {".gitignore", "README.md", "voiceover.json", "render.py", "scripts/Mixup_Scene_Specification_EN.md"}
                 or "D" in line[:2]
                 or name.startswith(("tools/", "tests/", "scripts/english_"))
                 or re.fullmatch(r"scene\d{2}_.+\.py", name)
                 or name.startswith("mixup_visuals/") and Path(name).stem in task_modules)
        if owned:
            files.append({"path": "Visualization/" + name,
                          "kind": "deleted" if "D" in line[:2] else "new" if line[:2] == "??" else "modified",
                          "preexisting_uncommitted_edits": name in preexisting or bool(re.fullmatch(r"scene(?:0[1-9]|10)_.+\.py", name))})
        else:
            other.append("Visualization/" + name)
    tests = []
    for path in sorted((ROOT / "media/english").glob("*pytest*.log")):
        summaries = re.findall(r"[^\n]*(?:\d+ passed|\d+ failed)[^\n]*", path.read_text(encoding="utf-8", errors="replace"))
        if summaries:
            tests.append({"path": str(path.relative_to(ROOT)), "summary": summaries[-1].strip(),
                          "modified_at_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()})
    tests.sort(key=lambda item: item["modified_at_utc"], reverse=True)
    return {"files": files, "other_current_dirty_paths_not_attributed_to_task": other,
            "scope_note": "Git status is current state, not proof that all dirty changes were introduced here. Known pre-existing edits are identified and preserved in place.",
            "reused_modules": ["SceneNarration/load_narrations", "VoiceoverSettings/ensure_voiceover/cache_key",
                               "word_alignment source mapping and checksum validation", "split_caption_cues",
                               "NarratedScene audio/captions/phrase_time/play_speech", "english_sync shared beat helpers",
                               "existing visual components, image resources, graphs and formula constructors", "render.py shared workflow"],
            "replaced_policies": ["Narration and subtitles use the exact official English Narration.",
                                  "Old ban on TTS/audio regeneration superseded by authorized English edge-tts generation.",
                                  "Video allocations follow consecutive scenes 00–13, ending with Conclusion.",
                                  "Whole-scene animation stretching replaced by actual phrase anchors and concurrent effects.",
                                  "Per-scene speech rates and post-production retiming prohibited; common config owns voice/rate/pitch/volume.",
                                  "Render requires valid signed cache; metadata repair is an explicit preparation action."],
            "speech_only_pronunciations": PRONUNCIATIONS, "recorded_test_logs": tests,
            "generated_artifacts": ["assets/voiceover_en/ (English audio, alignment, subtitles, survey and service diagnostics)",
                                    "media/english/ (final audiovisual previews and measured render metadata)",
                                    "media/english_preflight/ (separate silent motion review artifacts)",
                                    "reports/English_Migration_Report.md", "reports/English_Migration_Report.json",
                                    "reports/english_quality.json",
                                    "reports/timeline_check.json"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)
    settings = VoiceoverSettings.load()
    timeline = load_video_timeline()
    all_narrations = load_narrations(settings.spec_path)
    narrations = {number: all_narrations[number] for number in ACTIVE_SCENE_IDS}
    target_total = float(timeline["target_total_seconds"])
    survey_path = settings.cache_dir / "rate_survey.json"
    survey = json.loads(survey_path.read_text(encoding="utf-8")) if survey_path.exists() else {}
    inventories = []
    for path in sorted((ROOT / "scripts").glob("english_sync_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        inventories.extend(data.get("triggers", []) if isinstance(data, dict) else data)
    renders = {}
    for path in (ROOT / "media/english/videos/480p15").glob("*.render.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        renders[data["scene"]] = data
    rows, effects, errors = [], [], []
    for trigger in inventories:
        if trigger["scene"] not in narrations:
            continue
        phrase = trigger.get("english", trigger.get("english_phrase"))
        hits = source_occurrences(narrations[trigger["scene"]].text, phrase)
        valid = hits >= trigger.get("occurrence", 1)
        effects.append({**trigger, "english_phrase": phrase,
                        "source_occurrences": hits, "source_phrase_valid": valid,
                        "timestamp_seconds": None, "phrase_end_seconds": None,
                        "status": "English source verified; final audio pending" if valid else "ERROR: missing official English phrase"})
        if not valid:
            errors.append(f"Scene {trigger['scene']:02d}: inventory phrase {phrase!r} occurrence is absent from official English source")
    for number, narration in sorted(narrations.items()):
        baseline_duration, baseline_source = original_duration(number, narration, settings, survey)
        row = {"scene": number, "title": narration.title,
               "narration_word_count": len(narration.text.split()), "narration_paragraph_count": len(narration.paragraphs),
               "narration_sha256": hashlib.sha256(narration.text.encode("utf-8")).hexdigest(),
               "target_seconds": narration.expected_duration,
               "allocated_video_seconds": timeline["scenes"][str(number)]["video_seconds"],
               "original_english_audio_seconds": baseline_duration,
               "original_english_audio_evidence": baseline_source, "final_audio_seconds": None,
               "final_video_seconds": None, "difference_from_target_seconds": None,
               "synchronization_status": "pending audio and preview", "issues": []}
        try:
            track = ensure_voiceover(number, replace(settings, enabled=True), allow_synthesis=False)
            words = [word for cue in track.cues for word in cue.get("words", [])]
            row["final_audio_seconds"] = track.duration
            if not words or [word["text"] for word in words] != narration.text.split():
                raise ValueError("English aligned words do not reproduce exact source Narration")
            if any(not 0 <= word["start"] < word["end"] <= track.duration + 0.1 for word in words):
                raise ValueError("Word timing is outside final audio")
            if any(b["start"] < a["start"] for a, b in zip(words, words[1:])):
                raise ValueError("Word onsets are not monotonic")
            row["audio_path"] = str(track.audio_path.relative_to(ROOT))
            row["words"] = len(words)
            row["subtitle_cues"] = len(track.cues)
            row["last_word_end_seconds"] = words[-1]["end"]
            row["end_observation_seconds"] = row["allocated_video_seconds"] - words[-1]["end"]
            probe = NarratedScene.__new__(NarratedScene)
            probe.scene_id, probe._speech_words, probe.sync_events = number, words, []
            for event in (item for item in effects if item["scene"] == number):
                try:
                    start, end = probe.phrase_span(event["english_phrase"], event.get("occurrence", 1))
                    event.update(timestamp_seconds=start, phrase_end_seconds=end,
                                 status="matched final English word alignment; visual timing review separate")
                except ValueError as exc:
                    event["status"] = str(exc)
                    row["issues"].append(str(exc))
                    errors.append(str(exc))
            row["synchronization_status"] = "English word cues and triggers validated; preview pending"
            if track.duration > row["allocated_video_seconds"] + 0.001:
                issue = f"measured audio {track.duration:.3f}s exceeds video allocation {row['allocated_video_seconds']:.3f}s"
                row["issues"].append(issue)
                errors.append(f"Scene {number:02d}: {issue}")
                row["synchronization_status"] = "audio measured; video timeline allocation requires adjustment"
            if number in renders:
                render = renders[number]
                if render.get("silent_preflight") or not render.get("voiceover_enabled", True):
                    raise ValueError("Silent/muted preview cannot validate final English audiovisual output")
                if not render.get("subtitles_enabled", True):
                    raise ValueError("Final English preview has subtitles disabled")
                for name in ("voice", "rate", "pitch", "volume"):
                    if render[name] != getattr(settings, name):
                        raise ValueError(f"Preview uses stale {name}")
                if Path(render["audio_path"]).resolve() != track.audio_path.resolve():
                    raise ValueError("Preview belongs to a different audio cache")
                measured = read_video(Path(render["movie_path"]), float(render["frame_rate"]))
                if not measured["audio_streams"]:
                    raise ValueError("Final English preview has no audio stream")
                if measured["audio_end_seconds"] > measured["video_end_seconds"] + 1e-6:
                    raise ValueError("Encoded audio ends after the video")
                tolerance = 1 / render["frame_rate"] + 1e-6
                if (abs(measured["video_seconds"] - row["allocated_video_seconds"]) > tolerance
                        or abs(measured["frame_count_seconds"] - row["allocated_video_seconds"]) > tolerance):
                    raise ValueError("Encoded video differs from allocation")
                row["final_video_seconds"] = measured["video_seconds"]
                row["video_frames"] = measured["frames"]
                row["frame_count_seconds"] = measured["frame_count_seconds"]
                row["frame_rate"] = measured["frame_rate"]
                row["coded_audio_end_seconds"] = measured["audio_end_seconds"]
                row["coded_video_end_seconds"] = measured["video_end_seconds"]
                row["coded_audio_clearance_seconds"] = measured["video_end_seconds"] - measured["audio_end_seconds"]
                row["duration_tolerance_seconds"] = tolerance
                row["difference_from_target_seconds"] = measured["video_seconds"] - narration.expected_duration
                row["synchronization_status"] = "metadata/encoded timing passed; visual/listening review recorded separately"
                row["movie_path"] = render["movie_path"]
                row["visual_review"] = render.get("visual_review", "pending")
                row["listening_review"] = render.get("listening_review", "pending")
                row["visual_review_evidence"] = {key: value for key, value in render.items()
                                               if key.startswith("visual_review")}
            else:
                row["issues"].append("Final English preview is missing")
                errors.append(f"Scene {number:02d}: English preview is missing")
        except (FileNotFoundError, ValueError, KeyError, TypeError, OSError) as exc:
            row["issues"].append(str(exc))
            errors.append(f"Scene {number:02d}: {exc}")
            row["synchronization_status"] = "incomplete: " + str(exc).split(". Check ")[0]
        if row["issues"]:
            row["synchronization_status"] = "incomplete: " + "; ".join(row["issues"]).split(". Check ")[0]
        rows.append(row)
    chapter_rows = []
    chapter_allocated = sum(item["video_seconds"] for item in timeline.get("chapter_transitions", {}).values())
    for key, item in timeline.get("chapter_transitions", {}).items():
        from combine_preview import load_source
        path = ROOT / "media/english/videos/480p15" / f"{key}_transition.mp4"
        row = {"chapter": key, "allocated_video_seconds": item["video_seconds"],
               "video_seconds": None, "video_frames": None}
        try:
            source = load_source(path, settings, expected_scene=key,
                                 allocated_seconds=item["video_seconds"], quality="preview")
            row.update(video_seconds=source.frames / 15, video_frames=source.frames)
        except (FileNotFoundError, ValueError, KeyError, TypeError, OSError) as exc:
            row["error"] = str(exc)
            errors.append(f"{key}: {exc}")
        chapter_rows.append(row)
    chapter_video_total = sum(row["video_seconds"] or 0 for row in chapter_rows)
    audio_total = sum(row["final_audio_seconds"] or 0 for row in rows)
    video_total = sum(row["final_video_seconds"] or 0 for row in rows) + chapter_video_total
    video_rows = [row for row in rows if row["final_video_seconds"] is not None]
    total_tolerance = sum(row["duration_tolerance_seconds"] for row in video_rows)
    if len(video_rows) == len(narrations) and abs(video_total - target_total) > total_tolerance:
        errors.append(f"Preview total {video_total:.3f}s differs from {target_total:.3f}s")
    allocated_total = sum(row["allocated_video_seconds"] for row in rows) + chapter_allocated
    if abs(allocated_total - target_total) > 0.001:
        errors.append(f"Video allocation total {allocated_total:.3f}s must equal {target_total:.3f}s")
    selection = survey.get("selection", {})
    selected_rate = survey.get("selected_rate")
    selection_reason = survey.get("selection_reason")
    if isinstance(selection, dict):
        selected_rate = selection.get("rate", selection.get("selected_rate", selected_rate))
        selection_reason = selection.get("reason", selection.get("rationale", selection_reason))
    elif isinstance(selection, str) and not selection.startswith("Apply one reviewed"):
        selection_reason = selection_reason or selection
    if selected_rate is None:
        errors.append("Final common rate selection is pending; configured rate remains provisional")
    elif selected_rate != settings.rate:
        errors.append("Survey-selected rate differs from shared voiceover.json")
    valid_survey_rows = []
    for item in survey.get("measurements", []):
        number = item.get("scene")
        if number in narrations and item.get("rate"):
            expected = cache_key(narrations[number], replace(settings, rate=item["rate"]))
            recorded = item.get("cache_key", Path(item.get("audio_path", "")).parent.name)
            if recorded == expected and all(survey.get(key) == getattr(settings, key) for key in ("voice", "language", "pitch", "volume")):
                valid_survey_rows.append(item)
    diagnostics_path = settings.cache_dir / "diagnostics/service_access.json"
    schedules_path = report_dir / "timeline_check.json"
    combined_path = ROOT / "media/english/mixup_english_preview.combine.json"
    transition_path = report_dir / "final_transition_review.json"
    combined = json.loads(combined_path.read_text(encoding="utf-8")) if combined_path.exists() else None
    if combined:
        if any(combined.get(name) != getattr(settings, name)
               for name in ("voice", "rate", "language", "pitch", "volume")):
            errors.append("Combined preview has a stale voice configuration")
        probe = combined.get("probe", {})
        if (combined.get("mode") != "final active-scene preview" or
                [item["scene"] for item in combined.get("sources", [])] != [key for key, _ in video_segments(timeline)] or
                probe.get("video_frames") != round(target_total * 15) or
                abs(probe.get("video_seconds", 0) - target_total) > 1e-6 or
                abs(probe.get("audio_seconds", 0) - target_total) > 1 / 48000):
            errors.append("Combined preview does not satisfy the active scene sequence and timeline budget")
        from combine_preview import parse_srt
        combined_cues = parse_srt(ROOT / "media/english/mixup_english_preview.srt")
        displayed_words = " ".join(cue["text"] for cue in combined_cues).split()
        official_words = " ".join(item.text.replace("*", "") for _, item in sorted(narrations.items())).split()
        if displayed_words != official_words:
            errors.append("Combined subtitles do not reproduce the active official narrations in order")
    asr_diagnostics = []
    for row in rows:
        if row.get("audio_path"):
            asr_path = (ROOT / row["audio_path"]).with_name("asr_diagnostic.json")
            if asr_path.exists():
                data = json.loads(asr_path.read_text(encoding="utf-8"))
                if data.get("audio_sha256") != hashlib.sha256(asr_path.with_name("narration.wav").read_bytes()).hexdigest():
                    errors.append(f"Scene {row['scene']:02d}: ASR diagnostic belongs to another recording")
                asr_diagnostics.append({"path": asr_path.relative_to(ROOT).as_posix(), **data})
    report = {"configuration": {name: getattr(settings, name) for name in ("voice", "language", "rate", "pitch", "volume")},
              "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "config_path": "Visualization/voiceover.json", "rate_survey": survey,
              "rate_selection": {"configured_common_rate": settings.rate, "selected_common_rate": selected_rate,
                                 "reason": selection_reason or "Survey/listening review incomplete; configured rate is provisional.",
                                 "candidate_rates": survey.get("candidate_rates", ["+0%", "+5%", "+10%", "+15%", "+20%"]),
                                 "valid_measurements": valid_survey_rows},
              "narration_source": str(settings.spec_path.relative_to(ROOT)),
              "narration_total_words": sum(row["narration_word_count"] for row in rows),
              "original_english_audio_total_seconds": sum(row["original_english_audio_seconds"] or 0 for row in rows),
              "original_english_audio_scenes": sum(row["original_english_audio_seconds"] is not None for row in rows),
              "prepared_audio_scenes": sum(row["final_audio_seconds"] is not None for row in rows),
              "final_english_preview_scenes": len(video_rows), "allocated_video_total_seconds": allocated_total,
              "encoded_total_tolerance_seconds": total_tolerance,
              "frame_count_video_total_seconds": sum(row["frame_count_seconds"] for row in video_rows) + chapter_video_total,
              "chapter_transitions": chapter_rows, "chapter_transition_total_seconds": chapter_allocated,
              "target_total_seconds": target_total, "active_scene_count": len(narrations),
              "measured_audio_total_seconds": audio_total,
              "measured_video_total_seconds": video_total,
              "technical_complete": not errors and len(video_rows) == len(narrations),
              "combined_preview": combined,
              "transition_review": json.loads(transition_path.read_text(encoding="utf-8")) if transition_path.exists() else None,
              "asr_diagnostics": asr_diagnostics,
              "final_visual_review_reports": [path.relative_to(ROOT).as_posix() for path in sorted(report_dir.glob("final_visual_review_*.json"))],
              "silent_preflight": silent_preflight_report(), "technical_changes": technical_report(),
              "service_diagnostics": json.loads(diagnostics_path.read_text(encoding="utf-8")) if diagnostics_path.exists() else {},
              "network_attempt_errors": survey.get("attempt_errors", survey.get("errors", [])),
              "timeline_schedule_checks": json.loads(schedules_path.read_text(encoding="utf-8")) if schedules_path.exists() else [],
              "scenes": rows, "effects": effects, "errors": errors,
              "review_limits": ["Metadata validation does not establish natural prosody or pronunciation.",
                                "Visual review is limited to the frames explicitly recorded; complete playback/listening remains separate.",
                                "Offline ASR checks of names and numbers are diagnostic and do not replace listening."]}
    (report_dir / "english_quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (report_dir / "English_Migration_Report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, report_dir / "English_Migration_Report.md")
    print(f"Audio {audio_total:.3f}s; measured video {video_total:.3f}s; {len(effects)} phrase triggers")
    print(f"Report: {report_dir / 'English_Migration_Report.md'}")
    for error in errors:
        print(error)
    if args.require_complete and errors:
        raise SystemExit(1)


def write_markdown(report, path):
    cfg = report["configuration"]
    rate = report["rate_selection"]
    scene_count = len(report["scenes"])
    lines = ["# English voiceover migration report", "",
             "Status: **technical audio/preview checks complete**." if report["technical_complete"] else "Status: **incomplete; remaining work is listed explicitly**.",
             f"Prepared final-config audio: **{report['prepared_audio_scenes']}/{scene_count}**. Final English audiovisual previews: **{report['final_english_preview_scenes']}/{scene_count}**.",
             "", "## Shared configuration", "",
             ", ".join(f"{key}: `{value}`" for key, value in cfg.items()) + ".",
             "Configuration: `Visualization/voiceover.json`. Survey details and measured samples: `assets/voiceover_en/rate_survey.json`.", "",
             f"Final selected common rate: **{rate['selected_common_rate'] or 'pending'}**. Configured common rate: `{rate['configured_common_rate']}`.",
             "Reason: " + rate["reason"],
             "Candidate rates: " + ", ".join(f"`{value}`" for value in rate["candidate_rates"]) + ".",
             "Rates with measured current-identity audio: " + (", ".join(sorted({item["rate"] for item in rate["valid_measurements"]}, key=lambda value: int(value.rstrip("%")))) or "none") + ".",
             "Listening/naturalness are not inferred from measured speed.", "",
             "| Representative scene | Rate | Actual audio | Target | Words/min | Listening review |",
             "|---|---|---:|---:|---:|---|"]
    for sample in rate["valid_measurements"]:
        lines.append(f"| {sample['scene']:02d} | {sample['rate']} | {sample['audio_seconds']:.3f}s | {sample['target_seconds']:.0f}s | {sample.get('words_per_minute', 0):.1f} | {sample.get('listening_review', 'not performed')} |")
    lines += ["", "## Official narration length before audio", "",
              "| Scene | Source words | Paragraphs | Target | Allocated video |",
              "|---|---:|---:|---:|---:|"]
    for row in report["scenes"]:
        lines.append(f"| {row['scene']:02d} | {row['narration_word_count']} | {row['narration_paragraph_count']} | {row['target_seconds']:.0f}s | {row['allocated_video_seconds']:.3f}s |")
    lines += ["", f"Total official narration: **{report['narration_total_words']} words**. Exact narration hashes are retained in JSON.",
             "", "## Measured durations", "",
             "| Scene | Target | Original English (+0%) | Final audio | Final video (frames/fps) | Video delta | Synchronization |",
             "|---|---:|---:|---:|---:|---:|---|"]
    def number(value):
        return "unmeasured" if value is None else f"{value:.3f}s"
    for row in report["scenes"]:
        video_duration = row.get("frame_count_seconds", row["final_video_seconds"])
        difference = None if video_duration is None else video_duration - row["target_seconds"]
        values = [f"{row['scene']:02d}", number(row["target_seconds"]), number(row["original_english_audio_seconds"]),
                  number(row["final_audio_seconds"]), number(video_duration),
                  number(difference), row["synchronization_status"]]
        lines.append("| " + " | ".join(values) + " |")
    lines += ["", f"Measured audio ({report['prepared_audio_scenes']}/{scene_count}): **{report['measured_audio_total_seconds']:.3f}s**. Video by encoded frame count ({report['final_english_preview_scenes']}/{scene_count}): **{report['frame_count_video_total_seconds']:.3f}s**. Target: **{report['target_total_seconds']:.3f}s**.",
              f"Standalone video stream duration fields total {report['measured_video_total_seconds']:.3f}s because of fractional-millisecond container rounding; the table uses the actual frame counts divided by 15fps.",
              f"Allocated video total: **{report['allocated_video_total_seconds']:.3f}s**, including **{report.get('chapter_transition_total_seconds', 0):.3f}s** of visual-only chapter transitions.",
              "Original English duration uses a validated +0% cache or an identity-matched recorded survey, even after the final rate changes.",
              f"Measured +0% original-English subtotal ({report['original_english_audio_scenes']}/{scene_count}): **{report['original_english_audio_total_seconds']:.3f}s**.",
              "Encoded duration is checked within one frame per scene and the sum of those tolerances for the total; frame counts are checked separately. Fractional-millisecond container rounding is permitted.",
              "", "## Effect synchronization", "",
              "All effects are listed with their final English word timestamps. Visual review evidence is recorded separately; no nominal timestamp substitutes for a missing English phrase.", "",
              "| Scene | Effect | English phrase (occurrence) | Timestamp | Status |",
              "|---|---|---|---:|---|"]
    for event in report["effects"]:
        values = [str(event["scene"]), event["effect"],
                  f"{event['english_phrase']} ({event.get('occurrence', 1)})",
                  number(event["timestamp_seconds"]), event["status"]]
        lines.append("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in values) + " |")
    combined = report.get("combined_preview")
    if combined:
        probe = combined["probe"]
        lines += ["", "## Complete English preview", "",
                  "File: `Visualization/media/english/mixup_english_preview.mp4`, with matching `.srt`, `.vtt` and `.combine.json`.",
                  f"Measured **{probe['video_frames']} frames**, **{probe['frame_rate']:.0f}fps**, **{probe['width']}×{probe['height']}**; video **{probe['video_seconds']:.3f}s** and audio **{probe['audio_seconds']:.3f}s**.",
                  "H264 picture packets are copied. Rendered audio is padded to each video allocation and encoded as one continuous AAC track; speech pace is unchanged."]
    lines += ["", "## Final English visual review", "",
              "The recorded evidence covers decoded frames from the final English previews, including captions and phrase-triggered effects. It does not claim complete playback or listening.", "",
              "| Scene | Visual review | Listening review |", "|---|---|---|"]
    for row in report["scenes"]:
        lines.append(f"| {row['scene']:02d} | {row.get('visual_review', 'pending')} | {row.get('listening_review', 'not performed')} |")
    lines.append("")
    for evidence in report.get("final_visual_review_reports", []):
        lines.append(f"- Precise sample times and findings: `Visualization/{evidence}`.")
    if report.get("transition_review"):
        lines += ["", report["transition_review"]["review"],
                  "Exact cut times, frame sheets and limitations: `Visualization/reports/final_transition_review.json`."]
    if report.get("asr_diagnostics"):
        lines += ["", "Final-audio ASR diagnostics for names, numbers and content coverage (not listening approval):", ""]
        for item in report["asr_diagnostics"]:
            lines.append(f"- Scene {item['scene']:02d}: `{item['path']}`; bound to the final recording by SHA-256.")
    silent = report["silent_preflight"]
    lines += ["", "## Separate silent motion preflight", "",
              "These are **not final English audiovisual previews**. They do not validate English voiceover, subtitles or word-trigger synchronization.",
              f"Rendered: **{silent['rendered_scenes']}/{scene_count}**; encoded total **{silent['encoded_total_seconds']:.3f}s**; frame-count total **{silent['frame_count_total_seconds']:.3f}s** ({silent['total_frames']} frames). Sampled frames reviewed: **{silent['reviewed_sample_count']}**.", "",
              "| Scene | Encoded duration | Frames | Audio streams | Sampled frames reviewed |",
              "|---|---:|---:|---:|---:|"]
    for row in silent["scenes"]:
        lines.append(f"| {row['scene']:02d} | {row['video_seconds']:.3f}s | {row['frames']} | {row['audio_streams']} | {len(row['sampled_frames_reviewed'])} |")
    changes = report["technical_changes"]
    lines += ["", "## Technical changes", "", changes["scope_note"], "",
              "| File | Status | Already uncommitted before task |", "|---|---|---|"]
    for item in changes["files"]:
        lines.append(f"| `{item['path']}` | {item['kind']} | {'yes' if item['preexisting_uncommitted_edits'] else 'not recorded'} |")
    lines += ["", "Reused/shared modules and functions:", ""]
    lines.extend("- " + item for item in changes["reused_modules"])
    lines += ["", "Replaced policies:", ""]
    lines.extend("- " + item for item in changes["replaced_policies"])
    lines += ["", "Speech-only pronunciation normalization preserves the original narration/subtitle tokens:", "",
              ", ".join(f"`{word}` → `{spoken}`" for word, spoken in changes["speech_only_pronunciations"].items()) + ".",
              "", "Generated artifacts:", ""]
    lines.extend("- `Visualization/" + item + "`" for item in changes["generated_artifacts"])
    lines += ["", "## Validation and limits", ""]
    for index, item in enumerate(changes["recorded_test_logs"]):
        label = "Latest recorded test log" if index == 0 else "Earlier historical test log"
        lines.append(f"- {label} `{item['path']}` ({item['modified_at_utc']}): {item['summary']}")
    lines += ["", "Required remaining work and review limits:", ""]
    lines.extend("- " + message for message in report["errors"] + report["review_limits"])
    if not report["errors"]:
        lines.append("- No technical errors recorded. Listening/full-playback review remains separate unless explicitly recorded.")
    if report["network_attempt_errors"]:
        lines += ["", "Recorded TTS/network failures (historical attempts, possibly superseded by later successful cache):", "",
                  "| Scene | Rate | Attempt | Error |", "|---|---|---:|---|"]
        for item in report["network_attempt_errors"]:
            values = [item.get("scene", "diagnostic"), item.get("rate", ""), item.get("attempt", ""), item.get("error", "")]
            lines.append("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in values) + " |")
    if report["service_diagnostics"]:
        lines += ["", "Additional service diagnostics: `assets/voiceover_en/diagnostics/service_access.json`, embedded in the JSON report."]
    lines += ["", "## Commands", "", "```powershell",
              "# Survey representatives at all five candidate rates; valid cache is reused:",
              r".\.venv\Scripts\python.exe Visualization\tools\survey_english_rates.py",
              "# After recording the selected common rate in voiceover.json:",
              r".\.venv\Scripts\python.exe Visualization\tools\prepare_voiceover.py",
              "# Explicit metadata repair from existing audio/boundaries, without TTS:",
              r".\.venv\Scripts\python.exe Visualization\tools\prepare_captions.py --force",
              "# Execute real English schedules before preview encoding:",
              r".\.venv\Scripts\python.exe Visualization\tools\check_english_timeline.py",
              "# Final English audiovisual previews:",
              r".\.venv\Scripts\python.exe Visualization\render.py --all --quality preview",
              "# Separate silent motion preflight when audio is unavailable:",
              r".\.venv\Scripts\python.exe Visualization\render.py --all --quality preview --silent-preflight",
              r".\.venv\Scripts\python.exe Visualization\tools\check_english.py --require-complete",
              r".\.venv\Scripts\python.exe Visualization\tools\combine_preview.py",
              r".\.venv\Scripts\python.exe -m pytest Visualization\tests -q",
              "# After preview approval only:",
              r".\.venv\Scripts\python.exe Visualization\render.py --all --quality production", "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
