"""Exercise cache and timing behavior with a local stand-in for Edge's stream."""

from dataclasses import replace
import html
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.narration import SceneNarration, load_narrations, split_sentences
from mixup_visuals import voiceover
from mixup_visuals.word_alignment import save_word_cues


SPEC = """## Scene 01 — Một

**Mốc video:** 00:00–00:04 · **Thời lượng:** 4 giây

### Narration

Trong học máy, mục tiêu là tổng quát hóa. Giá trị lambda bằng 0.7.

*Câu chuyển tiếp nguyên văn:*

Mẫu A & B có giữ nguyên lời đọc không?

### Visual elements

Không đọc phần này.

## Scene 02 — Hai

**Mốc video:** 00:04–00:06 · **Thời lượng:** 2 giây

### Narration

Lời đọc của scene hai.

### Visual elements

Không đọc phần này.
"""


@pytest.fixture
def settings(tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text(SPEC, encoding="utf-8")
    return voiceover.VoiceoverSettings(spec_path=spec, cache_dir=tmp_path / "voiceover")


@pytest.fixture
def local_tts(monkeypatch):
    state = {"calls": [], "fail_stream": False, "wrong_text": False}

    class Communicate:
        def __init__(self, text, voice, **kwargs):
            self.text = text
            state["calls"].append({"text": text, "voice": voice, **kwargs})

        async def stream(self):
            yield {"type": "audio", "data": b"stand-in MP3 bytes"}
            if state["fail_stream"]:
                raise ConnectionError("Interrupted TTS stream")
            for index, sentence in enumerate(split_sentences(self.text)):
                words = sentence.split()
                for word_index, word in enumerate(words):
                    yield {
                        "type": "WordBoundary",
                        "offset": index * 8_000_000 + 1_000_000 + round(word_index * 7_000_000 / len(words)),
                        "duration": round(7_000_000 / len(words)),
                        "text": html.escape(word) if not state["wrong_text"] else "Different words.",
                    }

    def decode(source, target):
        assert source.read_bytes() == b"stand-in MP3 bytes"
        duration = len(split_sentences(state["calls"][-1]["text"])) * 0.8 + 0.2
        frames = round(duration * 24000)
        with wave.open(str(target), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(24000)
            output.writeframes(b"\0\0" * frames)
        return frames / 24000

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(
        Communicate=Communicate, __version__="test-local",
    ))
    monkeypatch.setattr(voiceover, "_decode_wav", decode)
    return state


def test_generates_exact_text_with_requested_voice_and_boundary_timing(settings, local_tts):
    track = voiceover.ensure_voiceover(1, settings)
    original = load_narrations(settings.spec_path)[1]
    assert local_tts["calls"] == [{
        "text": voiceover.tts_text(original.text), "voice": "en-US-AndrewMultilingualNeural",
        "rate": "+0%", "pitch": "+0Hz", "volume": "+0%", "boundary": "WordBoundary",
    }]
    assert track.audio_path.exists()
    assert track.duration == pytest.approx(2.6)
    assert [cue["text"] for cue in track.cues] == split_sentences(original.text)
    assert [paragraph["text"] for paragraph in track.paragraphs] == list(original.paragraphs)
    assert track.sentences[1]["start"] == pytest.approx(0.9)
    assert track.paragraphs[1]["start"] == pytest.approx(1.7)
    directory = track.audio_path.parent
    assert (directory / "narration.txt").read_text(encoding="utf-8") == original.text
    srt = (directory / "subtitles.srt").read_text(encoding="utf-8")
    vtt = (directory / "subtitles.vtt").read_text(encoding="utf-8")
    assert "00:00:00,100 --> 00:00:00,800" in srt
    assert "Mẫu A & B có giữ nguyên lời đọc không?" in srt
    assert "&amp;" not in srt
    assert vtt.startswith("WEBVTT\n")
    assert "00:00:00.100 --> 00:00:00.800" in vtt


def test_unchanged_narration_reuses_audio_even_when_visual_timing_changes(settings, local_tts):
    first = voiceover.ensure_voiceover(1, settings)
    first_stat = first.audio_path.stat().st_mtime_ns
    settings.spec_path.write_text(SPEC.replace("**Thời lượng:** 4 giây", "**Thời lượng:** 14 giây"), encoding="utf-8")
    second = voiceover.ensure_voiceover(1, replace(settings, subtitles=False))
    assert len(local_tts["calls"]) == 1
    assert second.audio_path == first.audio_path
    assert second.audio_path.stat().st_mtime_ns == first_stat
    assert second.expected_duration == 14


def test_changed_narration_generates_new_audio_and_preserves_old_recording(settings, local_tts):
    first = voiceover.ensure_voiceover(1, settings)
    first_bytes = first.audio_path.read_bytes()
    settings.spec_path.write_text(SPEC.replace("mục tiêu là", "mục tiêu chính là"), encoding="utf-8")
    second = voiceover.ensure_voiceover(1, settings)
    assert len(local_tts["calls"]) == 2
    assert second.audio_path != first.audio_path
    assert first.audio_path.read_bytes() == first_bytes
    assert "mục tiêu chính là" in second.sentences[0]["text"]


def test_independent_scenes_get_separate_audio_and_correct_text(settings, local_tts):
    first = voiceover.ensure_voiceover(1, settings)
    second = voiceover.ensure_voiceover(2, settings)
    assert "scene01" in first.audio_path.parts
    assert "scene02" in second.audio_path.parts
    assert first.audio_path != second.audio_path
    assert second.cues[0]["text"] == "Lời đọc của scene hai."
    assert local_tts["calls"][1]["text"] == "Lời đọc của scene hai."


def test_paragraph_requests_join_audio_and_offset_cues_by_decoded_samples(settings, local_tts):
    original = load_narrations(settings.spec_path)[1]
    track = voiceover.ensure_voiceover(1, settings, paragraph_requests=True)
    assert [call["text"] for call in local_tts["calls"]] == [voiceover.tts_text(part) for part in original.paragraphs]
    # First paragraph has two sentences: 1.8s of decoded samples, although its
    # final speech boundary ends at 1.6s. Preserve the 0.2s tail when joining.
    assert track.paragraphs[1]["start"] == pytest.approx(1.9)
    assert track.sentences[2]["start"] == pytest.approx(1.9)
    assert track.duration == pytest.approx(2.8)
    assert [cue["text"] for cue in track.cues] == split_sentences(original.text)
    with wave.open(str(track.audio_path), "rb") as audio:
        assert audio.getnframes() == 67200
        assert audio.getframerate() == 24000
    directory = track.audio_path.parent
    assert (directory / "narration.mp3").read_bytes() == b"stand-in MP3 bytes" * 2
    assert (directory / "narration.txt").read_text(encoding="utf-8") == original.text
    assert not list(directory.glob("part-*"))
    assert json.loads((directory / "manifest.json").read_text(encoding="utf-8"))["request_mode"] == "paragraphs"
    assert "00:00:01,900" in (directory / "subtitles.srt").read_text(encoding="utf-8")
    # Both request modes reuse the finished recording without another request.
    for paragraph_requests in (False, True):
        cached = voiceover.ensure_voiceover(1, settings, paragraph_requests=paragraph_requests)
        assert cached.audio_path == track.audio_path
        assert cached.cues == track.cues
    assert len(local_tts["calls"]) == 2


def test_paragraph_flag_reuses_existing_full_scene_recording(settings, local_tts):
    original = voiceover.ensure_voiceover(1, settings)
    cached = voiceover.ensure_voiceover(1, settings, paragraph_requests=True)
    assert cached.audio_path == original.audio_path
    assert cached.duration == original.duration
    assert len(local_tts["calls"]) == 1


def test_missing_subtitle_sidecars_require_explicit_repair_without_tts(settings, local_tts):
    first = voiceover.ensure_voiceover(1, settings)
    srt_path = first.audio_path.parent / "subtitles.srt"
    vtt_path = first.audio_path.parent / "subtitles.vtt"
    original_srt = srt_path.read_text(encoding="utf-8")
    srt_path.unlink()
    vtt_path.write_text("corrupt subtitles", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="subtitles.srt"):
        voiceover.ensure_voiceover(1, settings, allow_synthesis=False)
    voiceover.repair_english_metadata(load_narrations(settings.spec_path)[1], first.audio_path)
    second = voiceover.ensure_voiceover(1, settings, allow_synthesis=False)
    assert len(local_tts["calls"]) == 1
    assert second.cues == first.cues
    assert srt_path.read_text(encoding="utf-8") == original_srt
    assert vtt_path.read_text(encoding="utf-8").startswith("WEBVTT\n")


def test_rendering_reads_subtitles_without_attempting_to_write(settings, local_tts, monkeypatch):
    voiceover.ensure_voiceover(1, settings)

    def cannot_write(cues, directory):
        raise PermissionError("Subtitle directory is not writable")

    monkeypatch.setattr(voiceover, "write_subtitles", cannot_write)
    voiceover.ensure_voiceover(1, settings, allow_synthesis=False)
    assert len(local_tts["calls"]) == 1


def test_word_metadata_reuses_audio_and_keeps_sentence_animation_times(settings, local_tts):
    original = voiceover.ensure_voiceover(1, settings)
    audio_before = original.audio_path.read_bytes()
    word_cues = []
    for cue in original.sentences:
        tokens = cue["text"].split()
        step = (cue["end"] - cue["start"]) / len(tokens)
        word_cues.append({**cue, "words": [
            {"text": token, "start": cue["start"] + i * step,
             "end": cue["start"] + (i + 1) * step}
            for i, token in enumerate(tokens)
        ]})
    save_word_cues(original.audio_path, original.sentences, word_cues, model_name="test")
    voiceover.commit_metadata_manifest(original.audio_path.parent)
    updated = voiceover.ensure_voiceover(1, settings, allow_synthesis=False)
    assert updated.sentences == original.sentences
    assert updated.paragraphs == original.paragraphs
    assert all(cue["words"] for cue in updated.cues)
    assert original.audio_path.read_bytes() == audio_before
    assert len(local_tts["calls"]) == 1
    # Invalid optional timing must not cause a TTS call or audio replacement.
    original.audio_path.with_name("word_timing.json").write_text("broken", encoding="utf-8")
    with pytest.raises(ValueError, match="prepare_captions.py"):
        voiceover.ensure_voiceover(1, settings)
    assert original.audio_path.read_bytes() == audio_before
    assert len(local_tts["calls"]) == 1


@pytest.mark.parametrize("damaged", ["narration.wav", "boundaries.json", "manifest.json"])
def test_corrupt_cache_is_regenerated_instead_of_reusing_invalid_audio(settings, local_tts, damaged):
    first = voiceover.ensure_voiceover(1, settings)
    (first.audio_path.parent / damaged).write_bytes(b"corrupt")
    second = voiceover.ensure_voiceover(1, settings)
    assert len(local_tts["calls"]) == 2
    assert second.audio_path == first.audio_path
    assert second.cues
    assert json.loads((second.audio_path.parent / "manifest.json").read_text(encoding="utf-8"))["scene_id"] == 1


def test_disabled_voiceover_uses_valid_cached_timing_but_never_generates(settings, local_tts):
    first = voiceover.ensure_voiceover(1, settings)
    disabled = replace(settings, enabled=False)
    cached = voiceover.ensure_voiceover(1, disabled)
    uncached = voiceover.ensure_voiceover(2, disabled)
    assert len(local_tts["calls"]) == 1
    assert cached.audio_path == first.audio_path
    assert cached.cues == first.cues
    assert uncached.audio_path is None
    assert uncached.duration == uncached.expected_duration == 2
    assert uncached.cues == uncached.paragraphs == uncached.sentences == []


def test_rendering_missing_audio_reports_its_path_without_synthesis(settings, local_tts):
    with pytest.raises(FileNotFoundError, match="scene02.*narration.wav"):
        voiceover.ensure_voiceover(2, settings, allow_synthesis=False)
    assert local_tts["calls"] == []
    assert not settings.cache_dir.exists()


def test_rendering_reuses_audio_and_rejects_corruption_without_replacing_it(settings, local_tts):
    first = voiceover.ensure_voiceover(1, settings)
    cached = voiceover.ensure_voiceover(1, settings, allow_synthesis=False)
    assert cached.audio_path == first.audio_path
    first.audio_path.write_bytes(b"damaged existing recording")
    with pytest.raises(FileNotFoundError, match="existing voiceover is missing or invalid"):
        voiceover.ensure_voiceover(1, settings, allow_synthesis=False)
    assert first.audio_path.read_bytes() == b"damaged existing recording"
    assert len(local_tts["calls"]) == 1


@pytest.mark.parametrize("invalid_files", [[], None, "invalid"])
def test_malformed_manifest_schema_is_treated_as_a_cache_miss(settings, local_tts, invalid_files):
    first = voiceover.ensure_voiceover(1, settings)
    manifest_path = first.audio_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = invalid_files
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    second = voiceover.ensure_voiceover(1, settings)
    assert second.audio_path.exists()
    assert len(local_tts["calls"]) == 2


@pytest.mark.parametrize("failure,exception", [("fail_stream", ConnectionError), ("wrong_text", ValueError)])
def test_failed_generation_never_leaves_usable_cache(settings, local_tts, failure, exception):
    local_tts[failure] = True
    with pytest.raises(exception):
        voiceover.ensure_voiceover(1, settings)
    assert not list(settings.cache_dir.rglob("manifest.json"))
    assert not list(settings.cache_dir.rglob(".tts-*"))
    local_tts[failure] = False
    assert voiceover.ensure_voiceover(1, settings).audio_path.exists()
    assert len(local_tts["calls"]) == 2


def test_boundary_alignment_preserves_literal_script_and_clips_overlapping_subtitles():
    original = SceneNarration(1, "Test", (r"Hệ số bằng 1\.", "Mẫu A & B."), 5)
    boundaries = [
        {"text": r"Hệ số bằng 1\.", "offset": 1_000_000, "duration": 12_000_000},
        {"text": "Mẫu A &amp; B.", "offset": 10_000_000, "duration": 10_000_000},
    ]
    cues, paragraphs, sentences = voiceover.align_boundaries(original, boundaries, 2.1)
    assert [cue["text"] for cue in cues] == list(original.paragraphs)
    assert cues[0]["end"] == cues[1]["start"] == 1
    assert sentences[0]["end"] == 1.3
    assert paragraphs[1]["start"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        voiceover.align_boundaries(original, boundaries[:1], 2.1)


def test_settings_paths_resolve_from_config_and_voice_cannot_change(tmp_path, monkeypatch):
    config_dir = tmp_path / "configuration"
    config_dir.mkdir()
    config_path = config_dir / "voiceover.json"
    config_path.write_text(json.dumps({
        "enabled": False, "subtitles": True,
        "cache_dir": "audio", "spec_path": "../spec.md",
    }), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    loaded = voiceover.VoiceoverSettings.load(config_path)
    assert loaded.cache_dir == (config_dir / "audio").resolve()
    assert loaded.spec_path == (tmp_path / "spec.md").resolve()
    assert not loaded.enabled
    assert loaded.voice == "en-US-AndrewMultilingualNeural"
    with pytest.raises(ValueError, match="Andrew voice"):
        replace(loaded, voice="vi-VN-NamMinhNeural")
    with pytest.raises(ValueError, match="JSON booleans"):
        replace(loaded, enabled="false")


@pytest.mark.parametrize("via_environment", [False, True])
def test_explicit_missing_config_does_not_fall_back_to_enabled_defaults(tmp_path, monkeypatch, via_environment):
    missing = tmp_path / "missing-voiceover.json"
    monkeypatch.delenv("MIXUP_VOICEOVER_CONFIG", raising=False)
    if via_environment:
        monkeypatch.setenv("MIXUP_VOICEOVER_CONFIG", str(missing))
    with pytest.raises(FileNotFoundError):
        voiceover.VoiceoverSettings.load(None if via_environment else missing)


def test_timing_report_marks_significant_deltas_and_accumulates_starts(settings):
    tracks = {
        1: voiceover.SceneVoiceover(None, 8, [], [], [], 4),
        2: voiceover.SceneVoiceover(None, 2.5, [], [], [], 2),
    }
    report = voiceover.timing_report(tracks, settings)
    assert report["expected_total_seconds"] == 6
    assert report["actual_total_seconds"] == 10.5
    assert report["scenes"][0]["significant"]
    assert report["scenes"][0]["note"]
    assert not report["scenes"][1]["significant"]
    assert report["scenes"][1]["actual_start_seconds"] == 8
    assert not report["exceeds_10_minutes"]


def test_partial_report_does_not_invent_start_times_for_missing_scene_audio(settings):
    track = voiceover.SceneVoiceover(None, 3, [], [], [], 2)
    report = voiceover.timing_report({2: track}, settings)
    assert report["missing_scenes"] == [1]
    assert report["spec_total_seconds"] == 6
    assert report["scenes"][0]["expected_start_seconds"] == 4
    assert report["scenes"][0]["actual_start_seconds"] is None
    assert report["scenes"][0]["prepared_sequence_start_seconds"] == 0
