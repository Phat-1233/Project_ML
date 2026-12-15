"""Reveal the interpolation diagram in the order described by the voiceover."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Scene, tempconfig

from mixup_visuals.interpolation import mixup_pixels
from scene05_input_interpolation import Scene05InputInterpolation


ACTUAL_TIMES = (0, 6.74, 11.99, 17.7525, 23.865, 32.265, 35.165,
                43.3525, 49.1275, 53.616)


@pytest.mark.parametrize("fps", [15, 30])
@pytest.mark.parametrize("word_timing", [True, False])
def test_arrows_precede_the_fading_result_and_follow_the_spoken_combination(
    monkeypatch, tmp_path, fps, word_timing,
):
    with tempconfig({"media_dir": str(tmp_path), "frame_rate": fps, "dry_run": True}):
        scene = Scene05InputInterpolation()
        scene._narration_origin = 0
        scene.configure_timeline(scene.NOMINAL_TIMES, ACTUAL_TIMES)
        phrase = "we'll blend them".split()
        words = [{"text": token + ("," if index == len(phrase) - 1 else ""),
                  "start": 14.65 + index * 0.1, "end": 14.75 + index * 0.1}
                 for index, token in enumerate(phrase)]
        scene.voiceover_track = SimpleNamespace(cues=[{"words": words}] if word_timing else [],
                                                audio_path=Path("english.wav") if word_timing else None)
        scene._speech_words = words if word_timing else []
        scene.sync_events = []
        scene._add_chrome()

        initial_family = scene.get_mobject_family_members()
        assert scene.diagram.cat in initial_family
        assert scene.diagram.dog in initial_family
        assert scene.diagram.input_arrows not in initial_family
        assert scene.diagram.result not in initial_family
        assert scene.diagram.image not in initial_family
        assert scene.output_name not in initial_family
        source_rgb = [card[1].get_pixel_array()[:, :, :3].copy()
                      for card in (scene.diagram.cat, scene.diagram.dog)]
        entrances = {}
        samples = {"arrows": [], "result": [], "headline": []}

        def advance_clock(duration, **kwargs):
            scene.renderer.time += duration

        scene.wait = advance_clock

        def play_with_real_interpolation(_, *pending, **kwargs):
            before = scene.get_mobject_family_members()
            animations = scene.compile_animations(*pending, **kwargs)
            for animation in animations:
                animation._setup_scene(scene)
                animation.begin()
            after = scene.get_mobject_family_members()
            newly_visible = []
            for name, mobject in (("arrows", scene.diagram.input_arrows),
                                  ("result", scene.diagram.image),
                                  ("output_name", scene.output_name),
                                  ("headline", scene.headline)):
                if mobject not in before and mobject in after:
                    entrances[name] = scene.time
                    newly_visible.append(name)
            for alpha in (0, 0.5, 1):
                for animation in animations:
                    animation.interpolate(alpha)
                scene.update_mobjects(0)
                for card, original_rgb in zip((scene.diagram.cat, scene.diagram.dog), source_rgb):
                    np.testing.assert_array_equal(card[1].get_pixel_array()[:, :, :3], original_rgb)
                if "arrows" in newly_visible:
                    samples["arrows"].append(scene.diagram.input_arrows[0].get_stroke_opacity())
                    assert scene.diagram.image not in scene.get_mobject_family_members()
                if "result" in newly_visible:
                    # The image updater must preserve the opacity of the entrance.
                    scene.diagram._update_image(scene.diagram.image)
                    samples["result"].append(scene.diagram.image.get_pixel_array()[:, :, 3].max())
                    np.testing.assert_array_equal(
                        scene.diagram.image.get_pixel_array()[:, :, :3],
                        mixup_pixels(*source_rgb, scene.diagram.weight.get_value()),
                    )
                if "headline" in newly_visible:
                    glyph = scene.headline.family_members_with_points()[0]
                    samples["headline"].append(glyph.get_fill_opacity())
            for animation in animations:
                animation.finish()
                animation.clean_up_from_scene(scene)
            scene.renderer.time += kwargs["run_time"]

        monkeypatch.setattr(Scene, "play", play_with_real_interpolation)
        scene._hold_to(7)
        scene._combine_inputs()

    assert entrances["arrows"] == pytest.approx(11.99, abs=0.5 / fps)
    expected_result_time = 14.65 if word_timing else scene.narration_time(8.8)
    assert entrances["result"] == pytest.approx(expected_result_time, abs=1 / fps)
    assert entrances["output_name"] == entrances["result"]
    assert entrances["headline"] == entrances["result"]
    assert entrances["arrows"] < entrances["result"]
    for name, maximum in (("arrows", 1), ("result", 255), ("headline", 1)):
        start, middle, end = samples[name]
        assert start == 0
        assert 0 < middle < maximum
        assert end == maximum
    assert scene.diagram.weight.get_value() == pytest.approx(0.5)
    assert scene.time == pytest.approx(ACTUAL_TIMES[3], abs=0.5 / fps)
