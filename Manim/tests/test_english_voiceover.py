"""English source preservation and measured-word cache integrity regressions."""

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
from mixup_visuals.narration import SceneNarration, load_narrations
from mixup_visuals import voiceover
from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS


def events(text):
    return [{"type": "WordBoundary", "text": token,
             "offset": 1_000_000 + i * 3_000_000, "duration": 2_000_000}
            for i, token in enumerate(re.findall(r"[\w]+(?:[.'-][\w]+)*", text))]


def test_english_source_includes_all_transitions_without_editorial_labels():
    spec = ROOT / "scripts/Mixup_Scene_Specification_EN.md"
    narrations = load_narrations(spec)
    source = spec.read_text(encoding="utf-8")
    assert set(narrations) == set(range(14))
    assert set(ACTIVE_SCENE_IDS) == set(narrations)
    assert all(item.expected_duration > 0 for item in narrations.values())
    assert all("*Transition:*" not in item.text for item in narrations.values())
    assert narrations[2].paragraphs[-1] == (
        "So how can we help the model generalize beyond the training samples?"
    )
    assert narrations[4].paragraphs[-1] == "So how exactly are these new examples created?"
    assert narrations[6].paragraphs[-3:] == (
        "But why choose 0.7? Does Mixup always use the same mixing ratio?",
        "In practice, lambda is not fixed. Instead, it is randomly sampled from a Beta distribution.",
        "By adjusting the hyperparameter alpha, we can control the strength of interpolation between data samples.",
    )
    assert "*mixup: Beyond Empirical Risk Minimization*" in narrations[4].text
    for number, narration in narrations.items():
        body = re.search(rf"^## Scene {number:02d} .*?^### Narration\s*\n(.*?)^### Visual elements",
                         source, flags=re.MULTILINE | re.DOTALL).group(1)
        expected = body.replace("*Transition:*", "").replace("*Câu chuyển tiếp nguyên văn:*", "")
        assert narration.text.split() == expected.split()


def test_expanded_pronunciations_map_real_word_union_to_exact_source_tokens():
    narration = SceneNarration(11, "Names", ("CIFAR-10 uses PreAct ResNet-18 and RGB. ERM predicts 0.7.",), 20)
    boundaries = events(voiceover.tts_text(narration.text))
    cues, paragraphs, sentences, aligned = voiceover.align_word_boundaries(narration, boundaries, 20)
    words = [word for cue in aligned for word in cue["words"]]
    assert [word["text"] for word in words] == narration.text.split()
    assert words[0] == {"text": "CIFAR-10", "start": 0.1, "end": 0.9}
    assert next(word for word in words if word["text"] == "RGB.")["end"] > 0
    assert paragraphs[0]["text"] == narration.text
    assert " ".join(cue["text"] for cue in cues) == narration.text
    assert sentences == cues
    with pytest.raises(ValueError, match="differs"):
        voiceover.align_word_boundaries(narration, [{**boundaries[0], "text": "Unexpected"}, *boundaries[1:]], 20)
    with pytest.raises(ValueError, match="incomplete"):
        voiceover.align_word_boundaries(narration, boundaries[:-1], 20)


def test_word_cache_reuses_audio_and_fails_closed_on_missing_or_mismatched_alignment(tmp_path, monkeypatch):
    spec = tmp_path / "english.md"
    spec.write_text("## Scene 01 — Example\n**Thời lượng:** 35 giây\n### Narration\n"
                    "CIFAR-10 uses RGB.\n### Visual elements\nDo not speak.\n", encoding="utf-8")
    settings = voiceover.VoiceoverSettings(spec_path=spec, cache_dir=tmp_path / "english")
    calls = []

    class Communicate:
        def __init__(self, text, voice, **kwargs):
            self.text = text
            calls.append({"text": text, "voice": voice, **kwargs})

        async def stream(self):
            yield {"type": "audio", "data": b"mp3"}
            for event in events(self.text):
                yield event

    def decode(source, target):
        with wave.open(str(target), "wb") as output:
            output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            output.writeframes(b"\x00\x00" * 24000 * 5)
        return 5

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=Communicate, __version__="test"))
    monkeypatch.setattr(voiceover, "_decode_wav", decode)
    track = voiceover.ensure_voiceover(1, settings)
    assert len(calls) == 1
    assert calls[0]["boundary"] == "WordBoundary"
    assert calls[0]["text"] == "see far ten uses R G B."
    assert all(cue["words"] for cue in track.cues)
    assert voiceover.ensure_voiceover(1, settings, allow_synthesis=False).cues == track.cues
    alignment = track.audio_path.with_name("word_timing.json")
    metadata = json.loads(alignment.read_text(encoding="utf-8"))
    assert metadata["source"] == "edge-tts-WordBoundary"
    assert metadata["language"] == "en-US"
    metadata["audio_sha256"] = "other-audio"
    alignment.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="different audio"):
        voiceover.ensure_voiceover(1, settings, allow_synthesis=False)
    alignment.unlink()
    with pytest.raises(FileNotFoundError, match="Missing English word alignment"):
        voiceover.ensure_voiceover(1, settings, allow_synthesis=False)
    assert len(calls) == 1


def test_english_cache_identity_includes_pronunciation_and_every_speech_setting():
    settings = voiceover.VoiceoverSettings()
    narration = SceneNarration(1, "Title", ("ERM on CIFAR-10.",), 35)
    base = voiceover.cache_key(narration, settings)
    assert voiceover.cache_key(narration, replace(settings, rate="+5%")) != base
    assert voiceover.cache_key(replace(narration, paragraphs=("ERM on CIFAR-100.",)), settings) != base
    assert settings.cache_dir.name == "voiceover_en"
    assert settings.spec_path.name == "Mixup_Scene_Specification_EN.md"
    with pytest.raises(ValueError, match="en-US"):
        replace(settings, language="vi-VN")


@pytest.mark.parametrize("name", ["subtitles.srt", "subtitles.vtt", "cues.json"])
def test_derived_sidecar_corruption_fails_without_mutating_audio(tmp_path, monkeypatch, name):
    # Reuse the real cache builder test's compact local service stand-in.
    spec = tmp_path / "english.md"
    spec.write_text("## Scene 01 — Test\n**Thời lượng:** 35 giây\n### Narration\n"
                    "Mixup learns between samples.\n### Visual elements\n", encoding="utf-8")
    settings = voiceover.VoiceoverSettings(spec_path=spec, cache_dir=tmp_path / "english")
    calls = []

    class Communicate:
        def __init__(self, text, voice, **kwargs):
            self.text = text
            calls.append(text)

        async def stream(self):
            yield {"type": "audio", "data": b"mp3"}
            for event in events(self.text):
                yield event

    def decode(source, target):
        with wave.open(str(target), "wb") as output:
            output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            output.writeframes(b"\x00\x00" * 24000 * 5)
        return 5

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=Communicate, __version__="test"))
    monkeypatch.setattr(voiceover, "_decode_wav", decode)
    track = voiceover.ensure_voiceover(1, settings)
    before = track.audio_path.read_bytes()
    sidecar = track.audio_path.with_name(name)
    sidecar.write_text("damaged", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt English metadata"):
        voiceover.ensure_voiceover(1, settings)
    assert sidecar.read_text(encoding="utf-8") == "damaged"
    assert track.audio_path.read_bytes() == before
    voiceover.repair_english_metadata(load_narrations(spec)[1], track.audio_path)
    assert voiceover.ensure_voiceover(1, settings, allow_synthesis=False).cues == track.cues
    assert calls == ["Mixup learns between samples."]
