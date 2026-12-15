"""Check the append-only Scene00 transition without invoking any renderer."""

import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.narration import load_narrations
from mixup_visuals.introduction_data import ASSETS, load_intro_assets
from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, load_video_timeline
from mixup_visuals.voiceover import CACHE_VERSION, VoiceoverSettings, cache_key, ensure_voiceover
from scene00_introduction import TRIGGERS

ADDITION = ("To understand this behavior, let's first look at what we want a machine "
            "learning model to achieve, and how we train it to achieve that goal.")
MESSAGE = "What do we want a model to learn?"
BASELINE = ROOT / "reports/scene00_transition_preservation_baseline.json"
PAIR_BASELINE = ROOT / "reports/scene00_pair03_preservation_baseline.json"
ALLOWED = {
    "README.md", "scene00_introduction.py", "mixup_visuals/introduction_visuals.py",
    "mixup_visuals/voiceover_append.py", "scripts/Mixup_Scene_Specification_EN.md",
    "scripts/english_timeline.json", "scripts/english_sync_00.json",
    "assets/voiceover_en/timing_report.json", "tests/test_introduction.py",
    "tests/test_voiceover_append.py",
    "mixup_visuals/introduction_data.py", "assets/cifar100/manifest.json",
    "tools/check_scene00_transition.py", "reports/scene00_transition_validation.json",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pcm(path):
    with wave.open(str(path), "rb") as audio:
        return (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()), audio.readframes(audio.getnframes())


def method(source, class_name, method_name):
    cls = next(node for node in ast.parse(source).body
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    return next(node for node in cls.body
                if isinstance(node, ast.FunctionDef) and node.name == method_name)


def statements(nodes):
    return [ast.dump(node) for node in nodes]


def validate():
    baseline = read_json(BASELINE)
    settings = VoiceoverSettings.load()
    check((settings.voice, settings.language, settings.rate, settings.pitch, settings.volume) ==
          ("en-US-AndrewMultilingualNeural", "en-US", "+10%", "+0Hz", "+0%"), "Shared TTS settings changed")
    # Keep historical speech/layout evidence, but compare file preservation to
    # the snapshot taken before the latest authorized asset edit. The user's
    # intervening preview renders must not be confused with this tool's edits.
    preservation = read_json(PAIR_BASELINE)
    preserved = {name: sha for name, sha in preservation["files"].items() if name not in ALLOWED}
    changed = [name for name, sha in preserved.items()
               if not (ROOT / name).is_file() or digest(ROOT / name) != sha]
    check(not changed, f"Files changed outside transition scope: {changed}")
    # The user subsequently replaced only pair #11 with #3. Validate that
    # approved change against the archived manifest instead of freezing it out.
    original_asset_sha = baseline["files"]["assets/cifar100/manifest.json"]
    original_assets = ASSETS / f"manifest.{original_asset_sha[:12]}.json"
    check(digest(original_assets) == original_asset_sha, "Original asset manifest archive changed")
    old_assets = read_json(original_assets)
    assets = load_intro_assets()
    check([row["pair"] for row in assets["pairs"]] == [1, 8, 3, 7], "Unexpected Scene00 pair selection")
    check(all(assets["pairs"][index] == old_assets["pairs"][index] for index in (0, 1, 3)),
          "An image pair changed outside the approved #11 to #3 replacement")
    # Existing assets, audio caches, videos and metadata are all in the baseline.
    scene_source = (ROOT / "scene00_introduction.py").read_text(encoding="utf-8")
    before = method(baseline["scene00_source"], "Scene00Introduction", "construct")
    after = method(scene_source, "Scene00Introduction", "construct")
    check(statements(before.body[:-1]) == statements(after.body[:-1]),
          "Scene00 animations changed before the new ending")
    layout_source = (ROOT / "mixup_visuals/introduction_visuals.py").read_text(encoding="utf-8")
    before = method(baseline["layout_source"], "IntroductionLayout", "__init__")
    after = method(layout_source, "IntroductionLayout", "__init__")
    check(statements(before.body) == statements(after.body[:-1]), "An existing Scene00 layout changed")
    check(ast.dump(method(baseline["layout_source"], "IntroductionLayout", "expansion_animations")) ==
          ast.dump(method(layout_source, "IntroductionLayout", "expansion_animations")),
          "Scene00 expansion animations changed")

    narrations = load_narrations(settings.spec_path)
    narration = narrations[0]
    check(narration.paragraphs[-2:] == ("Why does this happen?", ADDITION), "Transition narration changed")
    check(MESSAGE not in narration.text, "Visual-only message entered narration")
    original_narration = replace(narration, paragraphs=narration.paragraphs[:-1])
    check(cache_key(original_narration, settings) == baseline["cache_keys"]["0"], "Original narration changed")
    original_path = Path(baseline["original_audio"])
    track = ensure_voiceover(0, settings, allow_synthesis=False)
    manifest = read_json(track.audio_path.with_name("manifest.json"))
    composition = manifest["composition"]
    check(manifest["request_mode"] == "append-only", "Final audio must be append-only")
    check(composition["original_sha256"] == digest(original_path), "Original recording checksum changed")
    parameters, original_pcm = pcm(original_path)
    final_parameters, final_pcm = pcm(track.audio_path)
    addition_path = Path(composition["addition_audio"])
    extra_parameters, extra_pcm = pcm(addition_path)
    check(parameters == final_parameters == extra_parameters == (1, 2, 24000), "PCM format changed")
    frame_bytes = parameters[0] * parameters[1]
    start_bytes = round(composition["addition_start_seconds"] * parameters[2]) * frame_bytes
    check(final_pcm[:len(original_pcm)] == original_pcm, "Original PCM samples changed")
    check(final_pcm[len(original_pcm):start_bytes] == b"\x00" * (start_bytes - len(original_pcm)), "Join gap is not PCM silence")
    check(final_pcm[start_bytes:] == extra_pcm, "Appended PCM was altered or time-stretched")
    old_events = read_json(original_path.with_name("boundaries.json"))
    events = read_json(track.audio_path.with_name("boundaries.json"))
    extra_events = read_json(addition_path.with_name("boundaries.json"))
    offset_ticks = round(start_bytes / frame_bytes * 10_000_000 / parameters[2])
    check(events[:len(old_events)] == old_events, "Existing word boundaries changed")
    check(events[len(old_events):] == [{**event, "offset": event["offset"] + offset_ticks}
                                     for event in extra_events], "Appended word offset is incorrect")
    old_words = read_json(original_path.with_name("word_timing.json"))["sentences"]
    new_words = read_json(track.audio_path.with_name("word_timing.json"))["sentences"]
    check(new_words[:len(old_words)] == old_words, "Existing word alignment changed")
    old_cues = read_json(original_path.with_name("cues.json"))
    check(read_json(track.audio_path.with_name("cues.json"))[:len(old_cues)] == old_cues, "Existing sentence cues changed")
    for suffix in ("srt", "vtt"):
        old = original_path.with_name(f"subtitles.{suffix}").read_bytes()
        new = track.audio_path.with_name(f"subtitles.{suffix}").read_bytes()
        check(new.startswith(old), f"Existing {suffix.upper()} prefix changed")
        check(MESSAGE not in new.decode("utf-8"), "Visual-only message entered subtitles")

    timeline = load_video_timeline()
    delta = timeline["scenes"]["0"]["video_seconds"] - baseline["timeline"]["scenes"]["0"]["video_seconds"]
    check(timeline["target_total_seconds"] == baseline["timeline"]["target_total_seconds"] + delta <= 600,
          "Incorrect total video duration")
    check(track.duration <= timeline["scenes"]["0"]["video_seconds"] == narration.expected_duration,
          "Audio does not fit Scene00 allocation")
    spec = settings.spec_path.read_text(encoding="utf-8")
    normalize = lambda text: re.sub(r"\d\d:\d\d[–—]\d\d:\d\d", "ABSOLUTE_TIME", text)
    for number, block in baseline["scene_specifications"].items():
        if number == "0":
            continue
        current = re.search(r"^## Scene " + f"{int(number):02d}" +
                            r".*?(?=^## Scene |^# Ghi chú|\Z)", spec, re.M | re.S).group()
        check(normalize(block) == normalize(current), f"Scene{number} specification changed")
        check(cache_key(narrations[int(number)], settings) == baseline["cache_keys"][number],
              f"Scene{number} cache key changed")
    for number in ACTIVE_SCENE_IDS[1:]:
        old = baseline["timeline"]["scenes"][str(number)]
        new = timeline["scenes"][str(number)]
        check(new == {key: value + delta if key in ("start_seconds", "end_seconds") else value
                      for key, value in old.items()}, f"Scene{number} local allocation or absolute offset changed")
        ensure_voiceover(number, settings, allow_synthesis=False)

    probe = NarratedScene.__new__(NarratedScene)
    probe.scene_id = 0
    probe.sync_events = []
    probe._speech_words = [word for cue in track.cues for word in cue["words"]]
    triggers = []
    for phrase in TRIGGERS:
        start, end = probe.phrase_span(phrase, occurrence=1)
        triggers.append({"scene": 0, "english": phrase, "occurrence": 1, "start": start, "end": end,
                         "source": "final_english_word_alignment"})
    sync = {"audio_sha256": digest(track.audio_path), "cache_key": cache_key(narration, settings),
            "narration_sha256": hashlib.sha256(narration.text.encode("utf-8")).hexdigest(),
            "pipeline_version": CACHE_VERSION, "triggers": triggers,
            "leading_silence_seconds": narration.leading_silence_seconds}
    (ROOT / "scripts/english_sync_00.json").write_text(json.dumps(sync, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "status": "passed", "render_performed": False, "listening_review": "pending user review",
        "original_pcm_preserved": True, "appended_pcm_preserved": True,
        "existing_word_alignment_and_subtitles_preserved": True,
        "scene00_prior_animations_and_two_layouts_preserved": True,
        "approved_pair_replacement": {"previous": 11, "current": 3, "position": "upper right"},
        "original_audio_seconds": baseline["original_audio_seconds"],
        "appended_audio_seconds": composition["addition_duration_seconds"],
        "addition_start_seconds": composition["addition_start_seconds"],
        "join_silence_seconds": composition["silence_frames"] / parameters[2],
        "question_to_addition_word_gap_seconds": triggers[9]["start"] - triggers[8]["end"],
        "audio_seconds": track.duration, "audio_path": str(track.audio_path),
        "scene00_before_seconds": baseline["timeline"]["scenes"]["0"]["video_seconds"],
        "scene00_after_seconds": timeline["scenes"]["0"]["video_seconds"],
        "timeline_shift_seconds": delta, "video_total_seconds": timeline["target_total_seconds"],
        "voice": settings.voice, "rate": settings.rate,
        "unchanged_existing_files": len(preserved), "changed_existing_files": changed,
        "other_scene_specifications_preserved": 13, "other_active_audio_caches_validated": 12,
        "triggers": triggers,
        "modified_files": sorted(name for name, sha in baseline["files"].items() if digest(ROOT / name) != sha),
        "limitations": ["No audio playback or visual render; subjective join and visual review remain for the user."],
    }
    destination = ROOT / "reports/scene00_transition_validation.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Scene00 transition passed: {track.duration:.3f}s audio, "
          f"{report['scene00_after_seconds']}s video, {report['video_total_seconds']}s total; "
          f"{len(preserved)} existing files preserved. No render.")
    return report


if __name__ == "__main__":
    validate()
