"""Scene 05 must follow its own speech while keeping silent previews usable."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Scene, tempconfig

from mixup_visuals.mixup_intro import INPUT_LAYOUT, MixupDiagram
from mixup_visuals.voiceover import SceneVoiceover, VoiceoverSettings
from scene05_input_interpolation import Scene05InputInterpolation
from english_scene_fixture import english_track, bind_english_track


PARAGRAPH_STARTS = (0.1, 11.99, 17.7525, 23.865, 32.265, 35.165, 43.3525, 49.1275)
SENTENCE_STARTS = (0.1, 6.74, *PARAGRAPH_STARTS[1:])
ACTUAL_TIMES = (0, 4.6, 7.4, 11.3, 15.7, 20.2, 22.3, 30.6, 42.1, 45)


def bare_scene(track, *, enabled=True):
    scene = Scene05InputInterpolation.__new__(Scene05InputInterpolation)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.voiceover_settings = VoiceoverSettings(enabled=enabled)
    scene.prepare_narration = Mock(return_value=track)
    bind_english_track(scene, track)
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
    track = english_track(5, zip(("We'll call them", "Instead of feeding", "Mixup uses", "We multiply",
                                  "Suppose lambda", "The new image", "We apply this calculation", "The result"),
                                 ACTUAL_TIMES[1:-1]), cached=cached)
    scene = bare_scene(track, enabled=enabled)

    scene.construct()

    scene.prepare_narration.assert_called_once_with(5)
    scene._add_captions.assert_called_once_with(track.cues)
    assert scene._actual_times == (ACTUAL_TIMES if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(20) == (20.2 if cached else 20)
    assert scene.narration_time(22) == (22.3 if cached else 22)
    assert scene.narration_time(30) == (30.6 if cached else 30)
    assert scene.narration_time(45) == scene.video_duration


@pytest.mark.parametrize("paragraphs,sentences", [(7, 9), (8, 8), (0, 0)])
def test_scene05_rejects_incomplete_speech_boundaries_before_drawing(paragraphs, sentences):
    scene = bare_scene(SceneVoiceover(
        Path("scene05.wav"), 53.616, [],
        [{"start": start} for start in PARAGRAPH_STARTS[:paragraphs]],
        [{"start": start} for start in SENTENCE_STARTS[:sentences]], 45,
    ))

    with pytest.raises(ValueError, match="English trigger.*not found"):
        scene.construct()

    scene._add_chrome.assert_not_called()
    scene._add_captions.assert_not_called()


def test_scene05_is_available_through_the_shared_render_command():
    from render import SCENES

    assert SCENES[5] == (Scene05InputInterpolation, "scene05_input_interpolation")


@pytest.mark.parametrize("fps", [15, 30])
def test_each_input_card_pulses_at_its_english_name_without_rgb_changes(
    monkeypatch, tmp_path, fps,
):
    scene = Scene05InputInterpolation.__new__(Scene05InputInterpolation)
    scene.renderer = SimpleNamespace(time=0)
    scene._narration_origin = 0
    scene.configure_timeline(scene.NOMINAL_TIMES, ACTUAL_TIMES)
    spans = (("a cat image", 1.48, 2.16), ("a dog image", 2.58, 3.36))
    words = [{"text": token, "start": onset + index * (end - onset) / len(phrase.split()),
              "end": onset + (index + 1) * (end - onset) / len(phrase.split())}
             for phrase, onset, end in spans for index, token in enumerate(phrase.split())]
    scene.voiceover_track = SimpleNamespace(cues=[{"words": words}], audio_path=Path("english.wav"))
    scene._speech_words = words
    scene.sync_events = []
    scene.wait = lambda duration, **kwargs: setattr(
        scene.renderer, "time", scene.time + duration,
    )
    plays = []

    def animate_cards(_, *animations, **kwargs):
        plays.append((scene.time, kwargs["run_time"]))
        cards = (animations[0].mobject,)
        assert cards[0] in (scene.diagram.cat, scene.diagram.dog)
        pixels = [card[1].get_pixel_array().copy() for card in cards]
        glyphs = [next(part for part in card[2].family_members_with_points()
                       if part.get_fill_opacity() > 0) for card in cards]
        styles = [(card[0].get_stroke_opacity(), glyph.get_fill_opacity())
                  for card, glyph in zip(cards, glyphs)]
        for animation in animations:
            animation.begin()
        for alpha in (0, 0.25, 0.5, 0.75, 1):
            for animation in animations:
                animation.interpolate(alpha)
            for card, glyph, original, (stroke_alpha, glyph_alpha) in zip(
                cards, glyphs, pixels, styles,
            ):
                np.testing.assert_array_equal(card[1].get_pixel_array()[:, :, :3],
                                              original[:, :, :3])
                if alpha == 0.5:
                    assert card[1].get_pixel_array()[:, :, 3].max() < 100
                    assert card[0].get_stroke_opacity() < stroke_alpha
                    assert glyph.get_fill_opacity() < glyph_alpha
        for animation in animations:
            animation.finish()
        for card, glyph, original, (stroke_alpha, glyph_alpha) in zip(
            cards, glyphs, pixels, styles,
        ):
            np.testing.assert_array_equal(card[1].get_pixel_array(), original)
            assert card[0].get_stroke_opacity() == stroke_alpha
            assert glyph.get_fill_opacity() == glyph_alpha
        scene.renderer.time += kwargs["run_time"]

    monkeypatch.setattr(Scene, "play", animate_cards)
    with tempconfig({"media_dir": str(tmp_path), "frame_rate": fps}):
        scene.diagram = MixupDiagram(0.7, layout=INPUT_LAYOUT)
        scene._introduce_inputs()

    assert len(plays) == 2
    for (actual_start, duration), (_, onset, end) in zip(plays, spans):
        assert actual_start == pytest.approx(onset, abs=0.5 / fps)
        assert actual_start + duration == pytest.approx(end, abs=1 / fps)
    assert scene.time == pytest.approx(ACTUAL_TIMES[1], abs=0.5 / fps)


def test_contribution_labels_clear_cards_and_arrows_then_names_return_to_handoff(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        scene = Scene05InputInterpolation()
        scene._add_chrome()
        scene.formula = scene._formula("0.7", "0.3")
        scene.lambda_note = scene._formula("0.7", "0.3").scale(0.5)
        scene._hold_to = Mock()
        scene.voiceover_track = SimpleNamespace(audio_path=None)
        scene._compact_inputs = Mock()

        def finish_play(*pending, **kwargs):
            animations = scene.compile_animations(*pending, **kwargs)
            for animation in animations:
                animation._setup_scene(scene)
                animation.begin()
                animation.interpolate(1)
                animation.finish()
                animation.clean_up_from_scene(scene)
            scene.update_mobjects(0)

        scene.play = finish_play
        scene._show_contributions()

        cards = (scene.diagram.cat, scene.diagram.result, scene.diagram.dog)
        for text in scene.contributions:
            for card in cards:
                assert (text.get_right()[0] + 0.1 < card.get_left()[0]
                        or card.get_right()[0] + 0.1 < text.get_left()[0]
                        or text.get_top()[1] + 0.1 < card.get_bottom()[1]
                        or card.get_top()[1] + 0.1 < text.get_bottom()[1])
            assert text.get_bottom()[1] > (
                scene.diagram.input_arrows.get_top()[1] + 0.1
            )
        for arrow, source, result_edge in zip(
            scene.diagram.input_arrows, (scene.diagram.cat[0], scene.diagram.dog[0]),
            (scene.diagram.frame.get_left(), scene.diagram.frame.get_right()),
        ):
            source_edge = source.get_right() if source.get_x() < 0 else source.get_left()
            assert np.linalg.norm(arrow.get_start() - source_edge) == pytest.approx(0.18)
            assert np.linalg.norm(arrow.get_end() - result_edge) == pytest.approx(0.18)

        Scene05InputInterpolation._compact_inputs(scene)

    assert [name.get_x() for name in scene.input_names] == pytest.approx([-3.8, 3.8])
    visible_family = scene.get_mobject_family_members()
    assert all(name not in visible_family for name in scene.input_names)
