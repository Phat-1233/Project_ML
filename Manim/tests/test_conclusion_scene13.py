"""Conclusion numbering changes preserve the approved scene and soundtrack."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig
from mixup_visuals.narration import load_narrations
from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, RESERVED_SCENE_IDS, load_video_timeline
from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover
from render import SCENES
from scene13_conclusion import Scene13Conclusion
from test_scene10_timing import _install_animation_clock, _visible_text


BASELINE_PATH = ROOT / "reports/conclusion_scene13/before_changes.json"


def _baseline():
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def original_conclusion_source():
    """Reverse only the approved identity edits, preserving all other bytes."""
    return ((ROOT / "scene13_conclusion.py").read_bytes()
            .replace(b"Scene 13", b"Scene 14")
            .replace(b"Scene13Conclusion", b"Scene14Conclusion")
            .replace(b"prepare_narration(13)", b"prepare_narration(14)"))


def test_conclusion_is_the_final_consecutive_scene_in_every_active_source():
    baseline = _baseline()
    settings = VoiceoverSettings.load()
    narrations = load_narrations(settings.spec_path)
    timeline = load_video_timeline()
    source = settings.spec_path.read_text(encoding="utf-8")
    assert ACTIVE_SCENE_IDS == tuple(range(14))
    assert RESERVED_SCENE_IDS == ()
    assert list(narrations) == list(SCENES) == list(range(14))
    assert list(timeline["scenes"]) == [str(number) for number in range(14)]
    assert SCENES[13] == ("Scene13Conclusion", "scene13_conclusion")
    assert "## Scene 13 — 5.5. Kết luận" in source
    assert "## Scene 14" not in source
    assert "## Planned Scene 13" not in source
    assert not (ROOT / "scene14_conclusion.py").exists()
    assert hashlib.sha256(original_conclusion_source()).hexdigest() == baseline["files"][
        "Visualization/scene14_conclusion.py"]
    for old_number, old in baseline["narrations"].items():
        number = 13 if old_number == "14" else int(old_number)
        assert narrations[number].text == old["text"]
        assert narrations[number].expected_duration == old["expected_duration"]
        assert timeline["scenes"][str(number)] == baseline["timeline"]["scenes"][old_number]
    assert timeline["target_total_seconds"] == baseline["timeline"]["target_total_seconds"] == 584.2


def test_conclusion_reuses_every_original_audio_and_subtitle_byte(monkeypatch):
    from mixup_visuals import voiceover
    monkeypatch.setattr(voiceover, "_synthesize", lambda *_args, **_kwargs: pytest.fail("No TTS is authorized"))
    settings = VoiceoverSettings.load()
    baseline = _baseline()
    for old_number, old in baseline["narrations"].items():
        number = 13 if old_number == "14" else int(old_number)
        track = ensure_voiceover(number, settings, allow_synthesis=False)
        assert track.duration == old["duration"]
        assert track.audio_path.parent.name == old["cache_key"]
        for name, checksum in old["files"].items():
            if old_number == "14" and name == "manifest.json":
                previous = json.loads(Path(old["audio_path"]).with_name(name).read_text(encoding="utf-8"))
                migrated = json.loads(track.audio_path.with_name(name).read_text(encoding="utf-8"))
                assert migrated["scene_id"] == 13
                assert migrated["renumbered_from_scene_id"] == 14
                assert {key: value for key, value in migrated.items()
                        if key not in {"scene_id", "renumbered_from_scene_id"}} == {
                            key: value for key, value in previous.items()
                            if key not in {"scene_id", "renumbered_from_scene_id"}}
            else:
                assert hashlib.sha256(track.audio_path.with_name(name).read_bytes()).hexdigest() == checksum
        # The previous directory is retained as historical evidence.
        for name, checksum in old["files"].items():
            assert hashlib.sha256(Path(old["audio_path"]).with_name(name).read_bytes()).hexdigest() == checksum
    track = ensure_voiceover(13, settings, allow_synthesis=False)
    assert track.audio_path.parent.parent.name == "scene13"
    assert track.duration == 31.128
    inventory = json.loads((ROOT / "scripts/english_sync_13.json").read_text(encoding="utf-8"))
    resolver = Scene13Conclusion.__new__(Scene13Conclusion)
    resolver.scene_id, resolver.sync_events = 13, []
    resolver._speech_words = [word for cue in track.cues for word in cue["words"]]
    assert len(inventory) == len(Scene13Conclusion.NOMINAL_TIMES) - 2
    for anchor in inventory:
        assert anchor["scene"] == 13
        onset, end = resolver.phrase_span(anchor["english_phrase"])
        assert 0 <= onset < end <= track.duration
        assert anchor["storyboard_seconds"] in Scene13Conclusion.NOMINAL_TIMES[1:-1]
    retained = json.loads((ROOT / "scripts/english_sync_06_12.json").read_text(encoding="utf-8"))
    restored = retained + [{**anchor, "scene": 14} for anchor in inventory]
    # The pre-rename inventory uses CRLF. Restoring only its split and IDs
    # reconstructs the exact previous file, including every semantic field.
    original_inventory = (json.dumps(restored, ensure_ascii=False, indent=2) + "\n").replace("\n", "\r\n").encode("utf-8")
    assert hashlib.sha256(original_inventory).hexdigest() == baseline["files"][
        "Visualization/scripts/english_sync_06_12.json"]
    for path in (ROOT / "scripts").glob("english_sync_*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        anchors = payload["triggers"] if isinstance(payload, dict) else payload
        assert all(anchor["scene"] in ACTIVE_SCENE_IDS for anchor in anchors)


@pytest.mark.parametrize("fps", [15, 30])
def test_renamed_conclusion_uses_its_real_track_and_completes_the_end_card(monkeypatch, tmp_path, fps):
    settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=False)
    with tempconfig({"media_dir": str(tmp_path), "text_dir": str(tmp_path / "texts"),
                     "tex_dir": str(tmp_path / "Tex"), "frame_rate": fps,
                     "dry_run": True, "write_to_movie": False, "save_last_frame": False,
                     "frame_width": 128/9, "frame_height": 8}):
        scene = Scene13Conclusion()
        scene.voiceover_settings = settings
        _install_animation_clock(monkeypatch, scene, fps)
        scene.construct()
        assert scene.scene_id == 13
        assert scene.video_duration == 32
        assert scene.voiceover_track.duration == 31.128
        assert scene.voiceover_track.audio_path.parent.parent.name == "scene13"
        assert scene.time == pytest.approx(32, abs=0.5/fps)
        assert len(scene.sync_events) == 6
        inventory = json.loads((ROOT / "scripts/english_sync_13.json").read_text(encoding="utf-8"))
        for anchor in inventory:
            index = Scene13Conclusion.NOMINAL_TIMES.index(anchor["storyboard_seconds"])
            assert scene._actual_times[index] == scene.phrase_time(anchor["english_phrase"])
        assert {"MIXUP", "Beyond Empirical Risk Minimization", "ICLR 2018 · arXiv:1710.09412"} <= _visible_text(scene)


def test_renumbering_keeps_unrelated_sources_data_and_historical_artifacts_byte_identical():
    baseline = _baseline()
    allowed = {
        "Visualization/README.md", "Visualization/render.py",
        "Visualization/scene11_evidence.py", "Visualization/mixup_visuals/introduction_data.py",
        "Visualization/mixup_visuals/video_timeline.py", "Visualization/mixup_visuals/corrupted_labels.py",
        "Visualization/scripts/Mixup_Scene_Specification_EN.md", "Visualization/scripts/english_timeline.json",
        "Visualization/scripts/english_sync_06_12.json", "Visualization/assets/voiceover_en/timing_report.json",
        "Visualization/tools/prepare_scene12.py", "Visualization/tools/check_english.py",
        "Visualization/tests/test_video_timeline.py", "Visualization/tests/test_introduction.py",
        "Visualization/tests/test_voiceover_lead_in.py", "Visualization/tests/test_scene12_memorization.py",
        "Visualization/tests/test_english_voiceover.py", "Visualization/tests/test_english_scenes_06_12.py",
        "Visualization/tests/test_scene11_paper.py",
        "Visualization/tests/test_combine_preview.py",
    }
    for name, checksum in baseline["files"].items():
        if name == "Visualization/scene14_conclusion.py":
            data = original_conclusion_source()
        elif name not in allowed:
            data = (ROOT.parent / name).read_bytes()
        else:
            continue
        assert hashlib.sha256(data).hexdigest() == checksum, name


def test_followup_fixes_preserve_other_current_files_narrations_and_audio():
    """The explicitly requested repairs keep the remaining approved state."""
    baseline = json.loads((ROOT / "reports/scene13_followup_fixes/before_changes.json").read_text(encoding="utf-8"))
    allowed = {
        "Visualization/scene11_evidence.py", "Visualization/mixup_visuals/introduction_data.py",
        "Visualization/README.md", "Visualization/scripts/Mixup_Scene_Specification_EN.md",
        "Visualization/tools/prepare_scene12.py",
        "Visualization/tests/test_conclusion_scene13.py",
        "Visualization/tests/test_scene11_paper.py", "Visualization/tests/test_scene12_memorization.py",
        "Visualization/reports/conclusion_scene13/Implementation_Report.md",
    }
    for name, checksum in baseline["files"].items():
        if name not in allowed:
            assert hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest() == checksum, name
    settings = VoiceoverSettings.load()
    narrations = load_narrations(settings.spec_path)
    assert load_video_timeline() == baseline["timeline"]
    for number, old in baseline["narrations"].items():
        assert narrations[int(number)].text == old["text"]
        track = ensure_voiceover(int(number), settings, allow_synthesis=False)
        assert track.duration == old["duration"]
        for name, checksum in old["files"].items():
            assert hashlib.sha256(track.audio_path.with_name(name).read_bytes()).hexdigest() == checksum
