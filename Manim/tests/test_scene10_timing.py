"""Exercise Scene 10's measured schedule without rendering frames or audio."""

from dataclasses import replace
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Scene, Text, tempconfig

from mixup_visuals.experiment_results import ARCHITECTURES, SOURCE_TEXT, load_experiment_results
from mixup_visuals.narration import load_narrations
from mixup_visuals.theme import label
from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover
from scene10_experiments import Scene10Experiments


def _visible_text(scene):
    return {
        item.original_text for item in scene.get_mobject_family_members()
        if isinstance(item, Text) and any(
            glyph.get_fill_opacity() > 0 for glyph in item.family_members_with_points()
        )
    }


def _install_animation_clock(monkeypatch, scene, fps):
    """Run animation state changes and frame accounting, bypassing rendering."""
    events = []

    def finish_play(_, *pending, **kwargs):
        start = scene.time
        animations = scene.compile_animations(*pending, **kwargs)
        # Scene.play normally regroups pre-existing children under an animation's
        # parent before FadeOut removes it; preserve that lifecycle here too.
        scene.add_mobjects_from_animations(animations)
        targets = [(type(animation).__name__, getattr(animation.mobject, "text", None))
                   for animation in animations]
        for animation in animations:
            animation._setup_scene(scene)
            animation.begin()
        for alpha in (0, 0.5, 1):
            for animation in animations:
                animation.interpolate(alpha)
            scene.update_mobjects(0)
        for animation in animations:
            animation.finish()
            animation.clean_up_from_scene(scene)
        seconds = kwargs.get("run_time", max((a.run_time for a in animations), default=0))
        scene.renderer.time += round(seconds * fps) / fps
        events.append({"start": start, "end": scene.time,
                       "targets": targets, "visible": _visible_text(scene)})

    def advance_wait(seconds, **kwargs):
        scene.renderer.time += round(seconds * fps) / fps
        scene.update_mobjects(0)

    monkeypatch.setattr(Scene, "play", finish_play)
    monkeypatch.setattr(scene, "wait", advance_wait)
    monkeypatch.setattr(Scene, "render", lambda *_: pytest.fail("No render is permitted"))
    return events


@pytest.mark.parametrize("fps", [15, 30])
def test_complete_scene_uses_final_words_and_preserves_chart_source(monkeypatch, tmp_path, fps):
    shared_settings = VoiceoverSettings.load()
    settings = replace(shared_settings, enabled=False, subtitles=False)
    # A valid final cache is required; this never synthesizes or repairs assets.
    track = ensure_voiceover(10, shared_settings, allow_synthesis=False)
    with tempconfig({"media_dir": str(tmp_path), "text_dir": str(tmp_path / "texts"),
                     "tex_dir": str(tmp_path / "Tex"), "frame_rate": fps,
                     "dry_run": True, "write_to_movie": False,
                     "save_last_frame": False, "frame_width": 128 / 9,
                     "frame_height": 8}):
        scene = Scene10Experiments()
        scene.voiceover_settings = settings
        events = _install_animation_clock(monkeypatch, scene, fps)
        waits = []
        advance_wait = scene.wait

        def capture_wait(seconds, **kwargs):
            before = _visible_text(scene)
            start = scene.time
            advance_wait(seconds, **kwargs)
            waits.append((start, scene.time, kwargs.get("frozen_frame"), before, _visible_text(scene)))

        monkeypatch.setattr(scene, "wait", capture_wait)
        scene.construct()

    assert scene.time == pytest.approx(scene.video_duration, abs=0.5 / fps)
    assert scene.video_duration > track.duration
    # Numerical pulses follow the four actual spoken quantities, including the
    # later WideResNet pair rather than the first occurrence of its model name.
    for value, phrase in (("5.34%", "5.34"), ("4.25%", "4.25 percent"),
                          ("4.64%", "4.64"), ("3.32%", "3.32 percent")):
        pulses = [event for event in events if ("Indicate", value) in event["targets"]]
        assert len(pulses) == 1
        assert pulses[0]["start"] == pytest.approx(scene.phrase_time(phrase), abs=0.5 / fps)

    c100 = {"24.39%", "21.72%", "22.24%", "18.62%"}
    all_results = c100 | {"5.34%", "4.25%", "4.64%", "3.32%"}
    assert any(c100 <= event["visible"] for event in events)
    assert any(all_results <= event["visible"] for event in events)
    for event in events:
        if all_results & event["visible"]:
            assert SOURCE_TEXT in event["visible"], event
    assert "Lower test error in all four settings" in set().union(
        *(event["visible"] for event in events))
    # The last results remain intact through the hold; no outgoing fade or
    # header transformation runs after the final spoken word.
    final_text = _visible_text(scene)
    assert all_results <= final_text
    assert SOURCE_TEXT in final_text
    assert "Lower test error in all four settings" in final_text
    paper_end = scene.phrase_span("paper.")[1]
    assert scene.FINAL_HOLD_SECONDS <= scene.time - paper_end < scene.FINAL_HOLD_SECONDS + 1 / 15
    assert all(event["end"] <= paper_end for event in events)
    start, end, frozen, before, after = waits[-1]
    assert start == pytest.approx(paper_end, abs=0.5 / fps)
    assert end == pytest.approx(scene.video_duration)
    assert frozen is True
    assert before == after == final_text
    # Text transforms retain old metadata; compare the actual header geometry.
    from manim import LEFT, UP
    expected_header = label("5.1   CIFAR-10 AND CIFAR-100 CLASSIFICATION", 20)
    expected_header.to_corner(UP + LEFT, buff=0.45)
    assert scene.header.get_center() == pytest.approx(expected_header.get_center())
    assert scene.header.width == pytest.approx(expected_header.width)
    assert scene.header.height == pytest.approx(expected_header.height)


def test_scene10_cache_subtitles_reproduce_the_exact_new_narration():
    settings = VoiceoverSettings.load()
    track = ensure_voiceover(10, settings, allow_synthesis=False)
    narration = load_narrations(settings.spec_path)[10]
    words = [word for cue in track.cues for word in cue["words"]]
    assert [word["text"] for word in words] == narration.text.split()
    assert all(0 <= word["start"] < word["end"] <= track.duration for word in words)
    assert all(b["start"] >= a["start"] for a, b in zip(words, words[1:]))
    assert "DenseNet" not in narration.text
    assert "Although the exact numbers differ" in narration.text


def test_spoken_cifar10_numbers_match_current_reproduction_csv():
    narration = load_narrations(VoiceoverSettings.load().spec_path)[10]
    spoken = re.search(r"On CIFAR-10,.*?(?=We observed)", narration.text, re.DOTALL)
    assert spoken is not None, "The CIFAR-10 narration sentence is missing"
    numbers = re.findall(r"\b\d+\.\d+\b", spoken.group())
    results = load_experiment_results()
    expected = [f"{results.record('CIFAR-10', architecture, method).mean_err:.2f}"
                for architecture in ARCHITECTURES for method in ("erm", "mixup")]
    assert numbers == expected, (
        "CIFAR-10 results changed: update Scene10 narration, regenerate only its "
        "voiceover/alignment/subtitles, and resolve the new measured timing."
    )
