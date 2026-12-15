"""Scene00 evidence, geometry and final-audio scheduling, without rendering."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Scene, tempconfig
from manim.animation.animation import prepare_animation
from mixup_visuals.introduction_data import (
    ASSETS, EXPERIMENT, confidence_text, load_intro_assets, midpoint_pixels, selected_predictions,
)
from mixup_visuals.introduction_visuals import (
    CAPTION_Y, CONFIDENCE_FONT_SIZE, INTRO_CORRECT, INTRO_WARNING,
    LABEL_FONT_SIZE, IntroductionLayout,
)
from mixup_visuals.narration import load_narrations
from mixup_visuals.theme import FOREGROUND, label
from mixup_visuals.voiceover import VoiceoverSettings, cache_key, ensure_voiceover
from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, load_video_timeline
from scene00_introduction import Scene00Introduction, TRIGGERS


def test_selected_erm_predictions_match_team_evidence_and_requested_order():
    source = json.loads((EXPERIMENT / "candidates.json").read_text())
    rows = selected_predictions(source)
    assert [(r["left"]["training_index"], r["right"]["training_index"]) for r in rows] == [
        (7758, 27735), (28909, 9059), (22868, 7627), (8545, 31376)]
    assert [(r["middle"]["predicted_class"], r["middle"]["confidence_text"]) for r in rows] == [
        ("Bowl", "≈100%"), ("Aquarium fish", "99.99%"), ("Squirrel", "≈100%"),
        ("Leopard", "99.99%")]
    # A source value changed after approval must fail, even if it still looks plausible.
    source["pairs"][0]["erm"]["p_y_j"][0] = .9993
    with pytest.raises(ValueError, match="differs from requested"):
        selected_predictions(source)


def test_float_midpoints_cannot_overflow_and_rounded_full_confidence_is_explicit():
    left = np.full((32, 32, 3), 255, dtype=np.uint8)
    right = np.full_like(left, 254)
    exact = midpoint_pixels(left, right)
    assert exact.dtype == np.float32
    assert np.all(exact == 254.5)
    assert confidence_text(1.0) == "≈100%"
    assert confidence_text(.9994) == "99.94%"
    with pytest.raises(ValueError, match="32×32"):
        midpoint_pixels(left[:10], right[:10])


def test_prepared_manifest_paths_pixels_and_evidence_are_valid():
    manifest = load_intro_assets()
    assert manifest["candidates_sha256"] == hashlib.sha256((EXPERIMENT / "candidates.json").read_bytes()).hexdigest()
    assert all(c["endpoint_labels_and_indices_verified_against_candidates_and_info"] for c in manifest["checks"])
    assert all(not c["full_dataset_independently_verified"] for c in manifest["checks"])
    assert "mixup" not in manifest["evidence"]["pairs"][0]


def test_missing_or_corrupt_assets_fail_closed_with_preparation_command(tmp_path):
    with pytest.raises(ValueError, match="prepare_intro_assets.py"):
        load_intro_assets(tmp_path)
    import shutil
    shutil.copytree(ASSETS, tmp_path / "assets")
    next((tmp_path / "assets").glob("*.png")).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Missing/corrupt asset"):
        load_intro_assets(tmp_path / "assets")


def test_both_layouts_fit_without_scaling_or_overlapping_long_class_names(tmp_path):
    with tempconfig({"media_dir": str(tmp_path)}):
        layout = IntroductionLayout(load_intro_assets())
        subtitle = label("with almost absolute confidence.", 21).move_to([0, CAPTION_Y, 0])
        message = layout.transition_message
        assert message.text == "What do we want a model to learn?".replace(" ", "")
        assert message.get_x() == pytest.approx(0)
        assert message.get_y() == pytest.approx(
            (layout.headline.get_bottom()[1] + CAPTION_Y + .25) / 2)
        assert message.width < 13.1
        assert message.get_bottom()[1] > layout.source.get_top()[1] + .2
        assert message.get_bottom()[1] > subtitle.get_top()[1] + .2
        assert message.get_top()[1] < layout.headline.get_bottom()[1] - .2
        assert all(g.get_fill_color().to_hex() == FOREGROUND
                   for g in message.family_members_with_points())
        assert layout.source.get_bottom()[1] > subtitle.get_top()[1] + .12
        assert layout.question.get_bottom()[1] > layout.source.get_top()[1] + .08
        widths = [card.image.width for row in layout.rows for card in row]
        assert max(widths) == pytest.approx(min(widths))
        assert layout.compact_x * 2 < max(card.width for row in layout.rows for card in row) * 2
        assert CONFIDENCE_FONT_SIZE < LABEL_FONT_SIZE < 20
        assert len(layout.rows) == 4
        assert layout.pair_centers[0][0] == layout.pair_centers[1][0] < 0
        assert layout.pair_centers[2][0] == layout.pair_centers[3][0] > 0
        assert layout.pair_centers[0][1] == layout.pair_centers[2][1]
        assert layout.pair_centers[1][1] == layout.pair_centers[3][1]
        original = [(card, card.image.get_center().copy(), card.width, card.image.get_pixel_array().copy())
                    for card in layout.originals]
        for row in layout.rows:
            left, middle, right = row
            assert left.get_right()[0] + .1 < right.get_left()[0]
            assert left.border.get_y() == pytest.approx(right.border.get_y())
            assert right.image.get_left()[0] - left.image.get_right()[0] < middle.image.width
            for card in (left, right):
                assert all(g.get_fill_color().to_hex() == INTRO_CORRECT
                           for g in card.prediction.family_members_with_points()
                           if g not in card.checkmark.get_family())
                assert card.checkmark[0].get_stroke_color().to_hex() == INTRO_CORRECT
                assert card.predicted_class.font_size == pytest.approx(LABEL_FONT_SIZE)
                assert card.confidence.font_size == pytest.approx(CONFIDENCE_FONT_SIZE)
                assert len(card.checkmark) == 1
            assert all(g.get_fill_color().to_hex() == INTRO_WARNING
                       for g in middle.predicted_class.family_members_with_points())
            assert len(middle.checkmark) == 0
        for pending in layout.expansion_animations():
            animation = prepare_animation(pending)
            animation.begin(); animation.interpolate(1); animation.finish()
        for row in layout.rows:
            left, middle, right = row
            assert left.get_right()[0] + .1 < middle.get_left()[0]
            assert middle.get_right()[0] + .1 < right.get_left()[0]
            assert middle.image.get_x() == pytest.approx((left.image.get_x()+right.image.get_x())/2)
        for card, center, width, pixels in original:
            assert card.image.get_y() == pytest.approx(center[1])
            assert card.width == pytest.approx(width)
            np.testing.assert_array_equal(card.image.get_pixel_array(), pixels)
        for a, b in ((layout.rows[0], layout.rows[1]), (layout.rows[2], layout.rows[3])):
            assert min(c.get_bottom()[1] for c in a) > max(c.get_top()[1] for c in b) + .09
        for left_column, right_column in ((layout.rows[0], layout.rows[2]),
                                          (layout.rows[1], layout.rows[3])):
            assert max(c.get_right()[0] for c in left_column) + layout.column_gap < min(
                c.get_left()[0] for c in right_column)
        assert min(c.get_bottom()[1] for c in layout.rows[-1]) > layout.question.get_top()[1] + .08
        assert max(c.get_top()[1] for c in layout.rows[0]) < layout.headline.get_bottom()[1] - .1


@pytest.mark.parametrize("fps", [15, 30])
@pytest.mark.parametrize("voiceover,subtitles", [(True, True), (False, True), (True, False), (False, False)])
def test_complete_schedule_preserves_question_keyframe_then_reveals_transition(
    tmp_path, monkeypatch, fps, voiceover, subtitles,
):
    settings = replace(VoiceoverSettings.load(), enabled=voiceover, subtitles=subtitles)
    events = []

    def no_frame_play(scene, *pending, **kwargs):
        # Execute only Mobject state changes. Never call render, capture a
        # frame, encode video, synthesize speech, or use the real Scene.play.
        animations = [prepare_animation(item) for item in pending]
        duration = kwargs.get("run_time", max(a.run_time for a in animations))
        start = scene.time
        for animation in animations:
            animation._setup_scene(scene)
            animation.begin(); animation.interpolate(1); animation.finish()
            animation.clean_up_from_scene(scene)
        scene.renderer.time += round(duration * fps) / fps
        events.append((start, scene.time, [type(a).__name__ for a in animations]))

    monkeypatch.setattr(Scene, "play", no_frame_play)
    monkeypatch.setattr(Scene, "add_sound", lambda *args, **kwargs: None)
    with tempconfig({"media_dir": str(tmp_path), "frame_rate": fps,
                     "frame_width": 128/9, "frame_height": 8, "dry_run": True}):
        scene = Scene00Introduction()
        scene.voiceover_settings = settings
        finish = scene._finish_transition

        def check_question_keyframe(spans):
            family = scene.get_mobject_family_members()
            assert scene.layout.question in family
            assert scene.layout.source in family
            assert scene.layout.transition_message not in family
            assert all(card.image in family and card.confidence in family
                       for row in scene.layout.rows for card in row)
            finish(spans)

        scene._finish_transition = check_question_keyframe
        scene.construct()
        assert scene.time == pytest.approx(scene.video_duration)
        assert [event["phrase"] for event in scene.sync_events] == list(TRIGGERS)
        assert scene.layout.headline.width == pytest.approx(scene.layout.expanded_headline.width)
        assert scene.layout.headline.height == pytest.approx(scene.layout.expanded_headline.height)
        family = scene.get_mobject_family_members()
        assert scene.layout.transition_message in family
        assert scene.layout.question not in family
        assert scene.layout.headline not in family
        assert scene.layout.source not in family
        assert all(card.image not in family and card.confidence not in family
                   for row in scene.layout.rows for card in row)
        from manim import ImageMobject
        assert len([obj for obj in family if isinstance(obj, ImageMobject)]) == 0
        for left, middle, right in scene.layout.rows:
            assert left.image.get_y() == pytest.approx(middle.image.get_y())
            assert right.image.get_y() == pytest.approx(middle.image.get_y())
        # Each reveal/move starts at its actual acoustic onset (within one frame).
        assert events[0][0] == 0
        assert scene.phrase_time(TRIGGERS[0]) >= 1
        for phrase in (TRIGGERS[1], TRIGGERS[2], TRIGGERS[3],
                       TRIGGERS[4], TRIGGERS[5], TRIGGERS[7], TRIGGERS[8]):
            onset = scene.phrase_time(phrase)
            assert any(abs(start-onset) <= 1/fps for start, _, kinds in events if kinds != ["Wait"])
        fades = [(start, end, kinds) for start, end, kinds in events
                 if kinds == ["FadeOut"] * 3]
        assert len(fades) == 1
        assert fades[0][0] == pytest.approx(scene.phrase_time(TRIGGERS[9]), abs=1/fps)
        assert fades[0][1] == pytest.approx(scene.phrase_time(TRIGGERS[10]), abs=1/fps)
        reveal = [(start, end) for start, end, kinds in events
                  if kinds == ["FadeOut", "FadeIn"]]
        assert len(reveal) == 1
        assert reveal[0][0] >= fades[0][1] - 1e-7
        assert reveal[0][0] == pytest.approx(scene.phrase_time(TRIGGERS[10]), abs=1/fps)
        assert scene.time - reveal[0][1] > 4
        with pytest.raises(ValueError, match="not found"):
            scene.phrase_time("This nonexistent trigger must never fall back")


def test_scene00_audio_cache_and_narration_remain_bound_to_shared_settings():
    settings = VoiceoverSettings.load()
    track = ensure_voiceover(0, settings, allow_synthesis=False)
    narration = load_narrations(settings.spec_path)[0]
    assert track.duration > 1
    assert track.audio_path.parent.name == cache_key(narration, settings)
    assert [w["text"] for c in track.cues for w in c["words"]] == narration.text.split()
    assert settings.rate == "+10%"
    assert narration.expected_duration == load_video_timeline()["scenes"]["0"]["video_seconds"]
    assert narration.leading_silence_seconds == 1
    assert narration.text.startswith("These eight images come from our training set.")
    import wave
    with wave.open(str(track.audio_path), "rb") as audio:
        assert audio.readframes(audio.getframerate()) == b"\x00" * (
            audio.getframerate() * audio.getnchannels() * audio.getsampwidth())


@pytest.mark.parametrize("enabled", [True, False])
def test_missing_intro_cache_fails_offline_with_specific_path_and_command(tmp_path, enabled):
    settings = replace(VoiceoverSettings.load(), enabled=enabled, cache_dir=tmp_path / "missing_audio")
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        scene = Scene00Introduction()
        scene.voiceover_settings = settings
        with pytest.raises(FileNotFoundError, match="append_voiceover.py --scene 0 --paragraphs 1 --start 21") as error:
            scene.prepare_narration(0)
        assert str(settings.cache_dir / "scene00") in str(error.value)


def test_silent_preflight_does_not_need_intro_audio_cache(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        scene = Scene00Introduction()
        scene.voiceover_settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=False,
                                           cache_dir=tmp_path / "missing_audio")
        scene.silent_preflight = True
        track = scene.prepare_narration(0)
        assert track.audio_path is None
        assert track.cues == []
        assert scene.silent_preflight is True
        assert not scene.voiceover_settings.cache_dir.exists()


def test_timeline_shifts_only_absolute_offsets_and_keeps_existing_allocations():
    baseline = json.loads((ROOT / "reports/scene00_preservation_baseline.json").read_text(encoding="utf-8"))
    timeline = load_video_timeline()
    assert ACTIVE_SCENE_IDS == tuple(range(14))
    allocation = timeline["scenes"]["0"]["video_seconds"]
    # The reproduction scene was subsequently extended using its measured audio.
    results_delta = (timeline["scenes"]["10"]["video_seconds"] -
                     baseline["timeline"]["scenes"]["10"]["video_seconds"])
    evidence_delta = (timeline["scenes"]["11"]["video_seconds"] -
                      baseline["timeline"]["scenes"]["11"]["video_seconds"])
    memorization_seconds = timeline["scenes"]["12"]["video_seconds"]
    assert timeline["target_total_seconds"] == 517 + allocation + results_delta + evidence_delta + memorization_seconds
    assert 300 <= timeline["target_total_seconds"] <= 600
    start = allocation
    for number, old in baseline["timeline"]["scenes"].items():
        if number == "12":  # The old Conclusion is now Scene 13, after Scene 12.
            start += memorization_seconds
        row = timeline["scenes"]["13" if number == "12" else number]
        if number not in ("10", "11"):
            assert row["video_seconds"] == old["video_seconds"]
        assert row["start_seconds"] == start
        start += row["video_seconds"]
        assert row["end_seconds"] == start


def test_existing_narrations_are_preserved_after_scene_renumbering():
    baseline = json.loads((ROOT / "reports/scene00_preservation_baseline.json").read_text(encoding="utf-8"))
    narrations = load_narrations(ROOT / "scripts/Mixup_Scene_Specification_EN.md")
    for number, before in baseline["scene_specifications"].items():
        # Its newer reproduction narration has separate CSV and cache checks.
        if number in ("10", "11"):
            continue
        narration = re.search(r"^### Narration\s*\n(.*?)^### Visual elements",
                              before, re.M | re.S).group(1)
        new_number = 13 if number == "12" else int(number)
        assert narrations[new_number].text.split() == narration.replace("*Transition:*", "").split()
