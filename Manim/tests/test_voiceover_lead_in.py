"""Verify opt-in silence, PCM preservation and real word timing without a network."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.narration import SceneNarration, load_narrations
from mixup_visuals import voiceover


@pytest.mark.parametrize("lead_seconds", [1, 2])
def test_opt_in_lead_in_preserves_every_speech_sample_and_shifts_all_metadata(tmp_path, monkeypatch, lead_seconds):
    spec = tmp_path / "english.md"
    spec.write_text("## Scene 00 — Test\n**Thời lượng:** 10 giây\n"
                    f"**Audio lead-in:** {lead_seconds}s\n### Narration\n"
                    "Here are eight images.\n### Visual elements\n", encoding="utf-8")
    settings = voiceover.VoiceoverSettings(spec_path=spec, cache_dir=tmp_path / "cache")
    source = np.arange(5 * 24000, dtype=np.int16).tobytes()
    calls = []

    class Communicate:
        def __init__(self, text, voice, **kwargs):
            self.text = text
            calls.append({"text": text, "voice": voice, **kwargs})

        async def stream(self):
            yield {"type": "audio", "data": b"source MP3 stand-in"}
            for index, token in enumerate(self.text.split()):
                yield {"type": "WordBoundary", "text": token, "offset": 1_000_000 + index * 3_000_000,
                       "duration": 2_000_000}

    def decode(source_path, target):
        with wave.open(str(target), "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            audio.writeframes(source)
        return 5

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=Communicate, __version__="test"))
    monkeypatch.setattr(voiceover, "_decode_wav", decode)
    track = voiceover.ensure_voiceover(0, settings)
    assert track.duration == 5 + lead_seconds
    assert len(calls) == 1 and calls[0]["boundary"] == "WordBoundary"
    with wave.open(str(track.audio_path), "rb") as audio:
        assert audio.getnframes() == (5 + lead_seconds) * 24000
        assert audio.readframes(lead_seconds * 24000) == b"\x00" * lead_seconds * 24000 * 2
        assert audio.readframes(5 * 24000) == source
    words = [word for cue in track.cues for word in cue["words"]]
    assert [word["start"] for word in words] == pytest.approx([lead_seconds + t for t in (.1, .4, .7, 1)])
    assert [word["end"] for word in words] == pytest.approx([lead_seconds + t for t in (.3, .6, .9, 1.2)])
    assert f"00:00:0{lead_seconds},100" in track.audio_path.with_name("subtitles.srt").read_text()
    assert f"00:00:0{lead_seconds}.100" in track.audio_path.with_name("subtitles.vtt").read_text()
    manifest_path = track.audio_path.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["leading_silence"]["speech_pcm_sha256"] == hashlib.sha256(source).hexdigest()
    assert voiceover.ensure_voiceover(0, settings, allow_synthesis=False).cues == track.cues
    assert len(calls) == 1

    # Even updating a file checksum cannot disguise a damaged declared lead-in.
    with wave.open(str(track.audio_path), "rb") as audio:
        params, pcm = audio.getparams(), bytearray(audio.readframes(audio.getnframes()))
    pcm[0] = 1
    with wave.open(str(track.audio_path), "wb") as audio:
        audio.setparams(params); audio.writeframes(pcm)
    manifest["files"]["narration.wav"] = hashlib.sha256(track.audio_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(FileNotFoundError, match="missing or invalid"):
        voiceover.ensure_voiceover(0, settings, allow_synthesis=False)
    assert len(calls) == 1


def test_silence_is_part_of_identity_but_other_scene_keys_remain_exactly_unchanged():
    settings = voiceover.VoiceoverSettings.load()
    narrations = load_narrations(settings.spec_path)
    baseline = json.loads((ROOT / "reports/scene00_grid_preservation_baseline.json").read_text(encoding="utf-8"))
    for number, key in baseline["cache_keys"].items():
        # Scenes10/11's newer narrations have their own cache checks. The old
        # Conclusion is Scene13; Scene12 has separate memorization audio.
        if number not in {"0", "10", "11"}:
            new_number = 13 if number == "12" else int(number)
            assert voiceover.cache_key(narrations[new_number], settings) == key
    intro = narrations[0]
    assert voiceover.cache_key(intro, settings) != voiceover.cache_key(
        replace(intro, leading_silence_seconds=0), settings)
    assert voiceover.cache_key(intro, settings) != voiceover.cache_key(
        replace(intro, leading_silence_seconds=2), settings)
    assert voiceover.cache_key(intro, settings) == voiceover.cache_key(
        replace(intro, leading_silence_seconds=1), settings)


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan")])
def test_invalid_silence_is_rejected(value):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        SceneNarration(0, "Test", ("Here.",), 10, leading_silence_seconds=value)


def test_lead_in_metadata_is_read_without_entering_narration_or_subtitles(tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text("## Scene 00 — Test\n**Thời lượng:** 10 giây\n**Audio lead-in:** 2s\n"
                    "### Narration\nHere are eight images.\n### Visual elements\n", encoding="utf-8")
    narration = load_narrations(spec)[0]
    assert narration.leading_silence_seconds == 2
    assert narration.text == "Here are eight images."
    spec.write_text(spec.read_text(encoding="utf-8").replace("2s", "-1s"), encoding="utf-8")
    with pytest.raises(ValueError, match="nonnegative seconds"):
        load_narrations(spec)
