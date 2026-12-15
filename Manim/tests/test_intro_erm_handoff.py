"""Scene 00 -> 01 object/clock checks. Never render or capture a frame."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Circle, ManimColor, Scene, tempconfig
from manim.animation.animation import prepare_animation
from manim.camera.camera import Camera
from manim.renderer.cairo_renderer import CairoRenderer
from mixup_visuals.introduction_data import load_intro_assets
from mixup_visuals.introduction_visuals import IntroductionLayout, intro_erm_handoff
from mixup_visuals.theme import ACCENT, BACKGROUND, FOREGROUND
from mixup_visuals.voiceover import VoiceoverSettings
from mixup_visuals.video_timeline import load_video_timeline
from scene00_introduction import Scene00Introduction, TRIGGERS
from scene01_erm import Scene01ERM
import scene01_erm as erm_module


@pytest.fixture
def clock_only(monkeypatch):
    events = []

    def forbidden(*args, **kwargs):
        pytest.fail("Rendering, frame capture and previews are prohibited for this change")

    monkeypatch.setattr(Scene, "render", forbidden)
    monkeypatch.setattr(Camera, "capture_mobjects", forbidden)
    monkeypatch.setattr(CairoRenderer, "render", forbidden)
    monkeypatch.setattr(Scene, "add_sound", lambda *args, **kwargs: None)

    def play(scene, *pending, **kwargs):
        animations = [prepare_animation(item) for item in pending]
        duration = kwargs.get("run_time", max(a.run_time for a in animations))
        start = scene.time
        # Use the same ownership/restructuring and animation lifecycle as play,
        # replacing only the renderer/frame loop with a clock increment.
        scene.add_mobjects_from_animations(animations)
        for animation in animations:
            animation._setup_scene(scene)
            animation.begin()
        for animation in animations:
            animation.interpolate(1)
            animation.finish()
            animation.clean_up_from_scene(scene)
        from manim import config
        scene.renderer.time += round(duration * config.frame_rate) / config.frame_rate
        scene.update_mobjects(0)
        events.append((scene, start, scene.time, tuple(type(a).__name__ for a in animations)))

    monkeypatch.setattr(Scene, "play", play)
    return events


def glyph_snapshot(message):
    # Glyph handles remain valid even if Scene temporarily restructures owners.
    return [(glyph.points.copy(), glyph.get_fill_color().to_hex())
            for glyph in (*message.other_words, *message.model_word)]


def test_shared_question_changes_only_the_model_color_and_preserves_intro_geometry(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        layout = IntroductionLayout(load_intro_assets())
        plain, highlighted = layout.transition_message, intro_erm_handoff()
        assert plain.original_text == highlighted.original_text == "What do we want a model to learn?"
        assert len(plain.model_word) == 5
        assert len(plain.other_words) == 21
        np.testing.assert_array_equal(plain.get_all_points(), highlighted.get_all_points())
        assert plain.get_center() == pytest.approx(highlighted.get_center())
        assert all(g.get_fill_color().to_hex() == FOREGROUND for g in plain)
        assert all(g.get_fill_color().to_hex() == ACCENT for g in highlighted.model_word)
        assert all(g.get_fill_color().to_hex() == FOREGROUND for g in highlighted.other_words)
        assert highlighted.get_bottom()[1] > -3
        assert highlighted.get_top()[1] < 3


@pytest.mark.parametrize("fps", [15, 30])
@pytest.mark.parametrize("silent", [False, True])
def test_continuous_handoff_restores_original_layout_and_later_speech_beats(
        tmp_path, monkeypatch, clock_only, fps, silent):
    settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=not silent)
    graph_calls = []
    factory = erm_module.neural_network

    def build_once():
        graph = factory()
        graph_calls.append(graph)
        return graph

    monkeypatch.setattr(erm_module, "neural_network", build_once)
    with tempconfig({"media_dir": str(tmp_path), "tex_dir": str(ROOT.parent / ".tmp_intro_erm_transition_validation/Tex"),
                     "dry_run": True, "write_to_movie": False, "save_last_frame": False,
                     "frame_rate": fps, "frame_width": 128 / 9, "frame_height": 8}):
        intro = Scene00Introduction()
        intro.voiceover_settings, intro.silent_preflight = settings, silent
        highlights = []
        original_intro_play = intro.play_speech

        def intro_play(*args, **kwargs):
            start = intro.time
            result = original_intro_play(*args, **kwargs)
            if hasattr(intro, "layout") and any(
                    g.get_fill_color().to_hex() == ACCENT for g in intro.layout.transition_message.model_word):
                highlights.append((start, intro.time))
            return result

        intro.play_speech = intro_play
        intro.construct()
        assert intro.time == pytest.approx(28)
        assert highlights[0][0] == pytest.approx(25.681833, abs=.5 / fps)
        assert all(g.get_fill_color().to_hex() == ACCENT for g in intro.layout.transition_message.model_word)
        assert all(g.get_fill_color().to_hex() == FOREGROUND for g in intro.layout.transition_message.other_words)
        outgoing = glyph_snapshot(intro.layout.transition_message)
        assert all(cue["end"] < 28 - 1 / fps for cue in intro.voiceover_track.cues)

        erm = Scene01ERM()
        erm.voiceover_settings, erm.silent_preflight = settings, silent
        initial_chrome = erm._add_chrome
        expected = {}
        observed_holds = {}

        def check_first_frame():
            initial_chrome()
            assert erm.time == 0
            incoming = glyph_snapshot(erm.handoff_question)
            for (old_points, old_color), (new_points, new_color) in zip(outgoing, incoming):
                np.testing.assert_allclose(new_points, old_points, atol=1e-12)
                assert new_color == old_color
            assert ManimColor(erm.camera.background_color).to_hex() == BACKGROUND
            family = erm.get_mobject_family_members()
            assert erm.header not in family and erm.source not in family
            assert erm.handoff_question in family

        erm._add_chrome = check_first_frame
        original_reveal = erm._reveal_model

        def check_reveal(training):
            # Everything is already laid out exactly as before this change.
            objects = (erm.network, training, erm.input_arrow, erm.layer_labels, erm.network_label)
            expected["points"] = [obj.get_all_points().copy() for obj in objects]
            expected["network"] = erm.network
            expected["node_ids"] = {id(node) for layer in erm.layers for node in layer}
            expected["edge_ids"] = {id(edge) for edge in erm.edges}
            question_ids = {id(g) for g in erm.handoff_question.get_family()}
            original_reveal(training)
            assert erm.time == pytest.approx(round(2.409083 * fps) / fps)
            assert erm.network is expected["network"]
            for obj, points in zip(objects, expected["points"]):
                np.testing.assert_allclose(obj.get_all_points(), points, atol=1e-10)
            family = erm.get_mobject_family_members()
            assert not question_ids.intersection(id(g) for g in family)
            # Text also owns zero-size Circle/Dot anchors for whitespace.
            assert len([node for node in family if isinstance(node, Circle) and node.width > .1]) == 9
            assert erm.network in erm.mobjects
            assert len([g for g in family if id(g) in expected["edge_ids"]]) == 20
            for node_id in expected["node_ids"]:
                assert sum(node_id in {id(g) for g in owner.get_family()} for owner in erm.mobjects) == 1
            assert erm.header in family and erm.source in family
            assert training.get_bottom()[1] > -2.5
            assert erm.network.get_top()[1] < erm.header.get_bottom()[1]
            assert erm.network.get_bottom()[1] > -3

        erm._reveal_model = check_reveal
        hold = erm._hold_to

        def track_hold(nominal):
            hold(nominal)
            observed_holds[nominal] = erm.time

        erm._hold_to = track_hold
        erm.construct()
        assert len(graph_calls) == 1
        assert erm.time == pytest.approx(31)
        timeline = load_video_timeline()
        assert timeline["scenes"]["0"]["end_seconds"] == timeline["scenes"]["1"]["start_seconds"]
        assert timeline["scenes"]["0"]["video_seconds"] == 28
        assert timeline["scenes"]["1"]["video_seconds"] == 31
        if not silent:
            for nominal, expected_time in ((5, 4.272708), (10, 8.102291), (16, 13.465916),
                                           (22, 19.534083), (30, 26.5), (32, 31)):
                assert observed_holds[nominal] == pytest.approx(expected_time, abs=.5 / fps)
            assert erm.voiceover_track.cues[0]["start"] > 0
        events = [event for event in clock_only if event[0] is erm]
        assert events[0][1] == 0
        assert events[0][2] == pytest.approx(round(.829541 * fps) / fps)
        assert events[1][2] == pytest.approx(round(1.738625 * fps) / fps)
        assert events[2][2] == pytest.approx(round(2.409083 * fps) / fps)


def test_muted_reveal_uses_packaged_measured_spans_without_audio_cache(tmp_path, clock_only, monkeypatch):
    from mixup_visuals import voiceover

    def no_cache(*args, **kwargs):
        pytest.fail("Silent reveal must use the packaged timing without reading audio cache")

    monkeypatch.setattr(voiceover, "_read_cache", no_cache)
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        scene = Scene01ERM()
        scene.silent_preflight = True
        scene.voiceover_settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=False,
                                           cache_dir=tmp_path / "missing_alignment")
        scene.prepare_narration(1)
        assert scene._opening_reveal_spans() == {
            "machine learning": (0.147708, 0.829541),
            "our goal": (1.204541, 1.738625),
            "models": (2.409083, 2.784083),
        }
        assert not scene.voiceover_settings.cache_dir.exists()
        assert scene._speech_words == [] and scene.sync_events == []
