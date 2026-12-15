"""Reference geometry, native vector layers, real audio timing and final hold."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import ImageMobject, Line, tempconfig
from mixup_visuals.outro import (
    LETTERING_PATH, MixupOutroCard, OUTRO_BACKGROUND, OUTRO_CYAN,
    OUTRO_MINT, OUTRO_PINK, ReferenceLettering, reference_point,
)
from mixup_visuals.video_timeline import load_video_timeline
from mixup_visuals.voiceover import VoiceoverSettings
from scene13_conclusion import Scene13Conclusion
from test_scene10_timing import _install_animation_clock


def test_outro_uses_native_geometry_and_the_reference_lettering_without_a_bitmap():
    card = MixupOutroCard()
    assert not any(isinstance(obj, ImageMobject) for obj in card.all.get_family())
    assert card.background.get_fill_color().to_hex() == OUTRO_BACKGROUND
    assert card.title.get_fill_color().to_hex() == OUTRO_CYAN
    assert len(card.curves) == 2 and len(card.points) == 3 and len(card.endpoints) == 2
    assert card.endpoints[0].get_fill_color().to_hex() == OUTRO_MINT
    assert card.endpoints[1].get_fill_color().to_hex() == OUTRO_PINK
    np.testing.assert_allclose(card.endpoints[0].get_center(), reference_point(299, 797))
    np.testing.assert_allclose(card.endpoints[1].get_center(), reference_point(1620, 385))
    for curve in card.curves:
        np.testing.assert_allclose(curve.get_start(), card.endpoints[0].get_center())
        np.testing.assert_allclose(curve.get_end(), card.endpoints[1].get_center())
        assert curve.get_stroke_opacity() == .30
    assert card.veil.get_fill_opacity() == .90
    assert not hasattr(card, 'grid')
    assert not any(isinstance(obj, Line) for obj in card.all.get_family())
    assert (card.background.z_index < card.curves.z_index
            < card.points.z_index < card.veil.z_index < card.title.z_index)
    assert card.progress.height == pytest.approx(18 / 135)
    assert card.progress.get_bottom()[1] == pytest.approx(-4)
    assert card.progress.width == pytest.approx(128 / 9)


def test_lettering_keeps_reference_positions_scale_spacing_and_safe_bounds():
    card = MixupOutroCard()
    expected = {
        'title': ('MIXUP', [576, 360, 1344, 511]),
        'subtitle': ('Beyond Empirical Risk Minimization', [435, 580, 1485, 642]),
        'kicker': ('MACHINE LEARNING • VISUAL EXPLAINED', [99, 84, 1169, 114]),
        'footer': ('RESEARCH PAPER EXPLAINED • ICLR 2018', [478, 920, 1442, 950]),
    }
    for name, (text, bounds) in expected.items():
        obj = getattr(card, name)
        assert isinstance(obj, ReferenceLettering)
        assert obj.reference_text == text
        measured = [obj.get_left()[0] * 135 + 960, 540 - obj.get_top()[1] * 135,
                    obj.get_right()[0] * 135 + 960, 540 - obj.get_bottom()[1] * 135]
        np.testing.assert_allclose(measured, bounds, atol=1.5)
        assert obj.get_left()[0] > -128 / 18 and obj.get_right()[0] < 128 / 18
        assert obj.get_top()[1] < 4 and obj.get_bottom()[1] > -4
    assert card.title.get_bottom()[1] > card.subtitle.get_top()[1]
    assert card.subtitle.get_bottom()[1] > card.footer.get_top()[1]


@pytest.mark.parametrize('fps', [15, 30])
def test_full_scene_preserves_audio_and_prefix_then_finishes_on_a_complete_outro(monkeypatch, tmp_path, fps):
    from mixup_visuals import voiceover
    monkeypatch.setattr(voiceover, '_synthesize', lambda *a, **k: pytest.fail('No TTS is authorized'))
    with tempconfig({'media_dir': str(tmp_path), 'tex_dir': str(tmp_path / 'Tex'),
                     'text_dir': str(tmp_path / 'texts'),
                     'frame_width': 128 / 9, 'frame_height': 8, 'frame_rate': fps,
                     'dry_run': True, 'write_to_movie': False, 'save_last_frame': False}):
        scene = Scene13Conclusion()
        scene.voiceover_settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=True)
        events = _install_animation_clock(monkeypatch, scene, fps)
        lettering_complete = {}
        lettering_started = {}
        original_play = scene.play_speech

        def observe_lettering(*animations, **kwargs):
            start = scene.time
            original_play(*animations, **kwargs)
            if hasattr(scene, 'outro'):
                # Check the actual animated card at every play, including entry
                # and the final hold; a hidden grid layer is not sufficient.
                assert not any(isinstance(obj, Line) for obj in scene.outro.all.get_family())
                for obj in scene.get_mobject_family_members():
                    if isinstance(obj, ReferenceLettering) and obj.get_fill_opacity() == 1:
                        lettering_started.setdefault(obj.reference_text, start)
                        lettering_complete.setdefault(obj.reference_text, scene.time)
                visible = {obj.reference_text for obj in scene.get_mobject_family_members()
                           if isinstance(obj, ReferenceLettering) and obj.get_fill_opacity() > 0}
                if scene.time < scene.outro_timing.curves - .5 / fps:
                    assert 'MIXUP' not in visible
                if scene.time < scene.outro_timing.data - .5 / fps:
                    assert visible <= {'MIXUP'}

        monkeypatch.setattr(scene, 'play_speech', observe_lettering)
        prefix_end = []
        show = scene._show_outro

        def check_outgoing(outgoing):
            prefix_end.append(scene.time)
            assert scene.time == pytest.approx(24)
            assert scene.cat in outgoing.get_family() and scene.dog in outgoing.get_family()
            show(outgoing)
            assert not set(id(obj) for obj in outgoing.get_family()).intersection(
                id(obj) for obj in scene.get_mobject_family_members())

        scene._show_outro = check_outgoing
        scene.construct()
        assert prefix_end == [24]
        assert scene.time == pytest.approx(32.2)
        assert scene.voiceover_track.duration == 31.128
        timing = scene.outro_timing
        assert (timing.start, timing.curves, timing.data, timing.speech_end) == (
            24, 26.875, 29.431833, 30.806833)
        assert timing.audio_end == 31.128 and timing.complete == timing.end == 32.2
        for onset in (24, 24.6, timing.curves, timing.data, 31.128):
            assert any(abs(event['start'] - onset) <= .5 / fps + 1e-8 for event in events)
        assert lettering_started['MIXUP'] == pytest.approx(timing.curves, abs=.5 / fps)
        assert lettering_complete['MIXUP'] < timing.data
        for obj in (scene.outro.subtitle, scene.outro.kicker, scene.outro.footer):
            assert lettering_started[obj.reference_text] == pytest.approx(timing.data, abs=.5 / fps)
        assert max(lettering_complete.values()) <= timing.data + .65 + 1 / fps + 1e-8
        assert events[-1]['start'] == pytest.approx(31.128, abs=.5 / fps + 1e-8)
        assert events[-1]['end'] == pytest.approx(32.2)
        assert scene.time == pytest.approx(events[-1]['end'])
        card = scene.outro
        expected = MixupOutroCard()
        for name in ('title', 'subtitle', 'kicker', 'footer', 'progress'):
            np.testing.assert_allclose(getattr(card, name).get_all_points(),
                                       getattr(expected, name).get_all_points(), atol=1e-10)
        assert card.all in scene.mobjects
        assert card.title.get_fill_opacity() == 1 and card.subtitle.get_fill_opacity() == 1
        assert card.progress.width == pytest.approx(card.progress_track.width)
        family = scene.get_mobject_family_members()
        assert not any(isinstance(obj, ImageMobject) for obj in family)


def test_outro_keeps_the_current_timeline_and_main_registry():
    from render import SCENES
    timeline = load_video_timeline()
    assert timeline['scenes']['13']['video_seconds'] == 32.2
    assert timeline['scenes']['13']['start_seconds'] == timeline['scenes']['12']['end_seconds']
    assert timeline['scenes']['13']['end_seconds'] - timeline['scenes']['13']['start_seconds'] == pytest.approx(32.2)
    assert timeline['target_total_seconds'] == timeline['scenes']['13']['end_seconds']
    assert SCENES[13] == ('Scene13Conclusion', 'scene13_conclusion')
    assert timeline['scenes']['13']['final_hold_seconds'] == 0


def test_vector_asset_records_the_supplied_reference_without_runtime_dependency():
    payload = json.loads(LETTERING_PATH.read_text(encoding='utf-8'))
    assert payload['canvas'] == [1920, 1080]
    assert len(payload['labels']['title']['outlines_px']) == 6  # includes the counter of P
    reference = Path('C:/Users/malgn/Downloads/mixup_outro.png')
    if reference.is_file():
        assert hashlib.sha256(reference.read_bytes()).hexdigest() == payload['reference_sha256']


def test_rendered_frame_matches_reference_except_for_the_requested_full_progress_bar():
    reference = Path('C:/Users/malgn/Downloads/mixup_outro.png')
    final = ROOT / 'reports/scene13_outro/outro_final.png'
    if not reference.is_file() or not final.is_file():
        pytest.skip('Visual artifacts are local; render the outro before the pixel comparison')
    from PIL import Image
    first = np.asarray(Image.open(reference).convert('RGB'), dtype=float)
    second = np.asarray(Image.open(final).convert('RGB'), dtype=float)
    assert first.shape == second.shape == (1080, 1920, 3)
    # Ignore transparent rounded corners and the intentional 100%-filled bar.
    difference = abs(first[5:1060, 5:1915] - second[5:1060, 5:1915])
    assert difference.mean() < 2
    assert (difference.max(axis=2) <= 8).mean() > .97
    np.testing.assert_array_equal(second[1072, 960], [81, 201, 237])
