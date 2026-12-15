"""Final English phrase timing must replace every historic trigger."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.english_sync import configure_english_timeline, hold_phrase
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.narration import load_narrations


def test_all_migrated_early_scene_effect_phrases_exist_in_official_narration():
    narrations = load_narrations(ROOT / "scripts/Mixup_Scene_Specification_EN.md")
    inventory = json.loads((ROOT / "scripts/english_sync_01_05.json").read_text(encoding="utf-8"))
    for effect in inventory["triggers"]:
        tokens = NarratedScene._tokens(narrations[effect["scene"]].text)
        phrase = NarratedScene._tokens(effect["english"])
        hits = sum(tokens[index:index + len(phrase)] == phrase
                   for index in range(len(tokens) - len(phrase) + 1))
        assert hits >= effect["occurrence"], effect


def test_english_timeline_ends_at_video_allocation_even_with_shorter_audio():
    scene = SimpleNamespace(voiceover_track=SimpleNamespace(audio_path=Path("english.wav"), duration=29),
                            video_duration=35, phrase_time=Mock(side_effect=[6.2, 22.9]),
                            configure_timeline=Mock())
    configure_english_timeline(scene, [0, 5, 22, 35], ["unseen data", "This principle"])
    scene.configure_timeline.assert_called_once_with([0, 5, 22, 35], [0, 6.2, 22.9, 35])


def test_missing_final_english_trigger_cannot_use_nominal_hint():
    scene = NarratedScene.__new__(NarratedScene)
    scene.scene_id = 4
    scene.sync_events = []
    scene._speech_words = [{"text": "dog", "start": 1.3, "end": 1.7}]
    scene.voiceover_track = SimpleNamespace(audio_path=Path("english.wav"))
    scene._hold_to = Mock()
    with pytest.raises(ValueError, match="not found"):
        hold_phrase(scene, "a cat image", 1.15)
    scene._hold_to.assert_not_called()


def test_silent_layout_can_use_nominal_hint_without_acoustic_claim():
    scene = SimpleNamespace(voiceover_track=SimpleNamespace(audio_path=None), _hold_to=Mock())
    hold_phrase(scene, "a cat image", 1.15)
    scene._hold_to.assert_called_once_with(1.15)
