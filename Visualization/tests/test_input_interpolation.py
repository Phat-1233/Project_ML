"""Scene 05 must follow its own speech while keeping silent previews usable."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.voiceover import SceneVoiceover, VoiceoverSettings
from scene05_input_interpolation import Scene05InputInterpolation


PARAGRAPH_STARTS = (0.1, 14.15, 19.9125, 26.025, 34.425, 37.325, 45.5125, 51.2875)
SENTENCE_STARTS = (0.1, 8.9, *PARAGRAPH_STARTS[1:])


def bare_scene(track, *, enabled=True):
    scene = Scene05InputInterpolation.__new__(Scene05InputInterpolation)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.voiceover_settings = VoiceoverSettings(enabled=enabled)
    scene.prepare_narration = Mock(return_value=track)
    scene._add_captions = Mock()
    for method in (
        "_add_chrome", "_introduce_inputs", "_name_inputs", "_combine_inputs",
        "_introduce_lambda", "_write_formula", "_set_weight", "_show_contributions",
        "_explain_pixels", "_transition",
    ):
        setattr(scene, method, Mock())
    return scene


@pytest.mark.parametrize("enabled,cached", [(True, True), (False, True), (False, False)])
def test_scene05_follows_speech_even_when_cached_voiceover_is_muted(enabled, cached):
    track = SceneVoiceover(
        Path("scene05.wav") if cached else None, 55.776 if cached else 45,
        [{"start": 0.1, "end": 8.9, "text": "Input interpolation."}] if cached else [],
        [{"start": start} for start in PARAGRAPH_STARTS] if cached else [],
        [{"start": start} for start in SENTENCE_STARTS] if cached else [], 45,
    )
    scene = bare_scene(track, enabled=enabled)

    scene.construct()

    scene.prepare_narration.assert_called_once_with(5)
    scene._add_captions.assert_called_once_with(track.cues)
    expected = (0, 8.9, *PARAGRAPH_STARTS[1:], 55.776)
    assert scene._actual_times == (expected if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(20) == (34.425 if cached else 20)
    assert scene.narration_time(22) == (37.325 if cached else 22)
    assert scene.narration_time(30) == (45.5125 if cached else 30)
    assert scene.narration_time(45) == track.duration


@pytest.mark.parametrize("paragraphs,sentences", [(7, 9), (8, 8), (0, 0)])
def test_scene05_rejects_incomplete_speech_boundaries_before_drawing(paragraphs, sentences):
    scene = bare_scene(SceneVoiceover(
        Path("scene05.wav"), 55.776, [],
        [{"start": start} for start in PARAGRAPH_STARTS[:paragraphs]],
        [{"start": start} for start in SENTENCE_STARTS[:sentences]], 45,
    ))

    with pytest.raises(ValueError, match="eight paragraph and nine sentence timestamps"):
        scene.construct()

    scene._add_chrome.assert_not_called()
    scene._add_captions.assert_not_called()


def test_scene05_is_available_through_the_shared_render_command():
    from render import SCENES

    assert SCENES[5] == (Scene05InputInterpolation, "scene05_input_interpolation")
