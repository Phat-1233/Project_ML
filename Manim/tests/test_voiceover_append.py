"""Append-only preparation preserves original speech samples and word cues."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import wave

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals import voiceover
from mixup_visuals.narration import load_narrations
from mixup_visuals.voiceover_append import append_cached_voiceover


def prepare_original(tmp_path, monkeypatch, *, lead_in=0):
    calls = []

    class Communicate:
        def __init__(self, text, voice, **kwargs):
            self.text = text
            calls.append(text)

        async def stream(self):
            yield {"type": "audio", "data": self.text.encode()}
            for index, token in enumerate(re.findall(r"\w+", self.text)):
                yield {"type": "WordBoundary", "text": token,
                       "offset": 1_000_000 + index * 1_000_000, "duration": 800_000}

    def decode(source, target):
        with wave.open(str(target), "wb") as output:
            output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            output.writeframes(b"\x12\x34" * 48000)
        return 2

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=Communicate, __version__="test"))
    monkeypatch.setattr(voiceover, "_decode_wav", decode)
    spec = tmp_path / "spec.md"
    spec.write_text("## Scene 06 — Labels\n**Thời lượng:** 10 giây\n"
                    f"**Audio lead-in:** {lead_in}s\n### Narration\n"
                    "Preserve original speech.\n\nNew random sampling.\n\nControl mixup strength.\n"
                    "### Visual elements\n", encoding="utf-8")
    settings = voiceover.VoiceoverSettings(spec_path=spec, cache_dir=tmp_path / "audio")
    narration = load_narrations(spec)[6]
    original = replace(narration, paragraphs=narration.paragraphs[:-2])
    directory = settings.cache_dir / "scene06" / voiceover.cache_key(original, settings)
    base = asyncio.run(voiceover._synthesize(original, settings, directory))
    return settings, base, calls


def test_append_synthesizes_only_new_paragraphs_and_preserves_original_pcm_and_cues(tmp_path, monkeypatch):
    settings, base, calls = prepare_original(tmp_path, monkeypatch)
    before = {path.name: path.read_bytes() for path in base.audio_path.parent.iterdir()}
    calls.clear()
    track = append_cached_voiceover(6, settings, paragraph_count=2, start_seconds=3)
    assert calls == ["New random sampling.", "Control mixup strength."]
    assert track.duration == 7
    assert track.cues[:len(base.cues)] == base.cues
    assert track.paragraphs[:len(base.paragraphs)] == base.paragraphs
    assert track.paragraphs[-2]["start"] == 3.1
    assert track.paragraphs[-1]["start"] == 5.1
    with wave.open(str(base.audio_path), "rb") as original, wave.open(str(track.audio_path), "rb") as combined:
        assert combined.readframes(original.getnframes()) == original.readframes(original.getnframes())
        assert combined.readframes(24000) == b"\x00\x00" * 24000
    assert {path.name: path.read_bytes() for path in base.audio_path.parent.iterdir()} == before
    manifest = json.loads(track.audio_path.with_name("manifest.json").read_text(encoding="utf-8"))
    assert manifest["request_mode"] == "append-only"
    assert manifest["composition"]["original_frames_preserved"] == 48000
    assert voiceover.ensure_voiceover(6, settings, allow_synthesis=False) == track
    assert append_cached_voiceover(6, settings, paragraph_count=2, start_seconds=3) == track
    assert len(calls) == 2


def test_append_rejects_overlap_and_missing_original_without_synthesizing(tmp_path, monkeypatch):
    settings, base, calls = prepare_original(tmp_path, monkeypatch)
    calls.clear()
    with pytest.raises(ValueError, match="overlap or trim"):
        append_cached_voiceover(6, settings, paragraph_count=2, start_seconds=1)
    assert calls == []
    base.audio_path.with_name("manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="never regenerates"):
        append_cached_voiceover(6, settings, paragraph_count=2, start_seconds=3)
    assert calls == []


def test_append_preserves_and_validates_an_existing_signed_lead_in(tmp_path, monkeypatch):
    settings, base, calls = prepare_original(tmp_path, monkeypatch, lead_in=1)
    before = {p.name: p.read_bytes() for p in base.audio_path.parent.iterdir()}
    calls.clear()
    track = append_cached_voiceover(6, settings, paragraph_count=2, start_seconds=4)
    assert track.duration == 8
    assert calls == ["New random sampling.", "Control mixup strength."]
    assert track.cues[:len(base.cues)] == base.cues
    assert voiceover.ensure_voiceover(6, settings, allow_synthesis=False) == track
    with wave.open(str(base.audio_path), "rb") as original, wave.open(str(track.audio_path), "rb") as combined:
        assert combined.readframes(original.getnframes()) == original.readframes(original.getnframes())
    assert {p.name: p.read_bytes() for p in base.audio_path.parent.iterdir()} == before
    manifest = json.loads(track.audio_path.with_name("manifest.json").read_text(encoding="utf-8"))
    assert manifest["leading_silence"]["frames"] == 24000
    assert manifest["leading_silence"]["speech_frames_preserved"] == 7 * 24000
