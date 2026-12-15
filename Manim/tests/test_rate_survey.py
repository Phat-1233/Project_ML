"""Survey resume must reuse recordings and retain intermittent service failures."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import survey_english_rates as survey
from mixup_visuals.voiceover import SceneVoiceover, cache_key
from mixup_visuals import voiceover
from mixup_visuals.narration import load_narrations


def test_resume_preserves_measurements_and_failure_history_without_repeating_cached_requests(tmp_path, monkeypatch):
    spec = tmp_path / "english.md"
    spec.write_text("## Scene 01 — One\n**Thời lượng:** 35 giây\n### Narration\nFirst scene.\n### Visual elements\n"
                    "## Scene 06 — Six\n**Thời lượng:** 50 giây\n### Narration\nSixth scene.\n### Visual elements\n",
                    encoding="utf-8")
    config = tmp_path / "voiceover.json"
    config.write_text(json.dumps({"spec_path": "english.md", "cache_dir": "audio"}), encoding="utf-8")
    narrations = load_narrations(spec)
    cache = {}
    calls = []
    delays = []
    state = {"fail": True}

    class ConnectionClosedBeforeAudio(Exception):
        close_code = 1006

    def ensure(scene_id, settings, **kwargs):
        key = (scene_id, settings.rate)
        narration = narrations[scene_id]
        if key in cache:
            return cache[key]
        if not settings.enabled:
            return SceneVoiceover(None, narration.expected_duration, [], [], [], narration.expected_duration)
        calls.append(key)
        if key == (6, "+5%") and state["fail"]:
            raise ConnectionClosedBeforeAudio("service close 1006")
        audio_path = settings.cache_dir / f"scene{scene_id:02d}" / cache_key(narration, settings) / "narration.wav"
        cache[key] = SceneVoiceover(audio_path, 30, [], [], [], narration.expected_duration)
        return cache[key]

    monkeypatch.setattr(voiceover, "ensure_voiceover", ensure)
    monkeypatch.setattr(voiceover.time, "sleep", delays.append)
    args = ["--config", str(config), "--scene", "1", "6", "--rates", "+0%", "+5%"]
    with pytest.raises(SystemExit, match="1"):
        survey.main(args)
    path = tmp_path / "audio" / "rate_survey.json"
    first = json.loads(path.read_text(encoding="utf-8"))
    assert len(first["measurements"]) == 3
    assert len(first["attempt_errors"]) == 2
    assert len(first["errors"]) == 1
    assert not first["complete"]
    assert delays == [3, 3, 3, 10]
    state["fail"] = False
    survey.main(args)
    final = json.loads(path.read_text(encoding="utf-8"))
    assert len(final["measurements"]) == 4
    assert len(final["attempt_errors"]) == 2
    assert final["errors"] == []
    assert final["complete"]
    assert calls.count((1, "+0%")) == calls.count((6, "+0%")) == calls.count((1, "+5%")) == 1
    assert calls.count((6, "+5%")) == 3
    assert delays == [3, 3, 3, 10, 3]


def test_shared_preparation_retries_one_service_drop_then_throttles_new_audio_only(tmp_path, monkeypatch):
    settings = voiceover.VoiceoverSettings(cache_dir=tmp_path / "english")
    track = SceneVoiceover(tmp_path / "audio.wav", 20, [], [], [], 35)
    calls, delays, failures = [], [], []
    state = {"cached": False}

    class ConnectionClosedBeforeAudio(Exception):
        close_code = 1006

    def ensure(scene_id, settings, **kwargs):
        if state["cached"]:
            return track
        if not settings.enabled:
            return SceneVoiceover(None, 35, [], [], [], 35)
        calls.append(scene_id)
        if len(calls) == 1:
            raise ConnectionClosedBeforeAudio("service close 1006")
        state["cached"] = True
        return track

    monkeypatch.setattr(voiceover, "ensure_voiceover", ensure)
    monkeypatch.setattr(voiceover.time, "sleep", delays.append)
    result, generated = voiceover.prepare_cached_voiceover(
        1, settings, on_error=lambda exc, attempt, retrying: failures.append((attempt, retrying)))
    assert result is track and generated
    assert calls == [1, 1]
    assert delays == [10, 3]
    assert failures == [(1, True)]
    result, generated = voiceover.prepare_cached_voiceover(1, settings)
    assert result is track and not generated
    assert calls == [1, 1]
    assert delays == [10, 3]


def test_shared_preparation_does_not_retry_unrelated_failures(tmp_path, monkeypatch):
    settings = voiceover.VoiceoverSettings(cache_dir=tmp_path / "english")
    calls, delays = [], []

    def ensure(scene_id, settings, **kwargs):
        if not settings.enabled:
            return SceneVoiceover(None, 35, [], [], [], 35)
        calls.append(scene_id)
        raise ValueError("Word boundaries differ from official narration")

    monkeypatch.setattr(voiceover, "ensure_voiceover", ensure)
    monkeypatch.setattr(voiceover.time, "sleep", delays.append)
    with pytest.raises(ValueError, match="official narration"):
        voiceover.prepare_cached_voiceover(1, settings)
    assert calls == [1]
    assert delays == []
