"""Verify reproduction data, label-only changes and real speech without rendering."""

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Scene, Text, tempconfig
from mixup_visuals.corrupted_labels import (
    METRICS, REPORT_CSV, SOURCE_TEXT, TAKEAWAY,
    MemorizationComparison, MemorizationResultHighlight, handoff_cards, load_corrupted_results,
    parse_reported_value, training_grid,
)
from mixup_visuals.narration import load_narrations
from mixup_visuals.theme import ERM, ERROR_COLOR, MIXUP
from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, load_video_timeline
from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover
from scene12_memorization import Scene12Memorization
from test_scene10_timing import _install_animation_clock, _visible_text


def test_only_requested_reproduction_endpoints_are_selected():
    results = load_corrupted_results()
    assert tuple(results) == ("ERM", "Mixup")
    for method, expected in (("ERM", (1.04, 73.71, 0.87, 1.13)),
                             ("Mixup", (88.12, 30.51, 0.90, 1.34))):
        result = results[method]
        assert (result.training.mean, result.test.mean,
                result.training.reported_dispersion, result.test.reported_dispersion) == expected
        assert result.seeds == 3
    assert results["Mixup"].alpha == 32
    assert parse_reported_value("1.04 ± 0.87 (9999 paper reference)").mean == 1.04


@pytest.mark.parametrize("cell", ["nan ± 1", "101 ± 1", "1 ± -1", "1.04 (0.83)"])
def test_invalid_or_ambiguous_report_values_fail(cell):
    with pytest.raises(ValueError):
        parse_reported_value(cell)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "seeds"])
def test_missing_or_duplicate_selected_runs_do_not_fall_back_to_other_methods(tmp_path, fault):
    with REPORT_CSV.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows, fields = list(reader), reader.fieldnames
    selected = next(row for row in rows if row["noise"] == "80%" and row["method"] == "ERM")
    if fault == "missing":
        rows.remove(selected)
    elif fault == "duplicate":
        rows.append(selected.copy())
    else:
        selected["n_seeds"] = "1"
    path = tmp_path / "report.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        load_corrupted_results(path)


def _config(tmp_path, fps=15):
    return tempconfig({"media_dir": str(tmp_path), "text_dir": str(tmp_path / "texts"),
                       "tex_dir": str(tmp_path / "Tex"), "frame_rate": fps,
                       "dry_run": True, "write_to_movie": False, "save_last_frame": False,
                       "frame_width": 128/9, "frame_height": 8})


def test_bar_geometry_uses_exact_common_percent_scale_and_readable_safe_areas(tmp_path, monkeypatch):
    monkeypatch.setattr(Scene, "render", lambda *_: pytest.fail("Rendering is prohibited"))
    with _config(tmp_path):
        comparison = MemorizationComparison(load_corrupted_results())
        metrics = [*comparison.training.values(), *comparison.test.values()]
        for metric in metrics:
            assert metric.track.width == pytest.approx(4.85)
            assert metric.bar.width / metric.track.width == pytest.approx(metric.mean / 100)
            assert metric.bar.get_left()[0] == pytest.approx(metric.track.get_left()[0])
        assert comparison.training["ERM"].bar.width == pytest.approx(0.05044)
        for method in ("ERM", "Mixup"):
            assert comparison.training[method].zero[0] == comparison.test[method].zero[0]
        assert comparison.panels[0].width == comparison.panels[1].width
        texts = [item for item in comparison.all.get_family() if isinstance(item, Text)]
        for item in texts:
            assert item.get_left()[0] >= -6.5 and item.get_right()[0] <= 6.5
            assert item.get_bottom()[1] > -3.15  # Subtitle band remains separate.
            assert "±" not in item.original_text
        for index, first in enumerate(texts):
            for second in texts[index + 1:]:
                dx = min(first.get_right()[0], second.get_right()[0]) - max(first.get_left()[0], second.get_left()[0])
                dy = min(first.get_top()[1], second.get_top()[1]) - max(first.get_bottom()[1], second.get_bottom()[1])
                assert dx <= 0 or dy <= 0, (first.original_text, second.original_text)


@pytest.mark.parametrize("fps", [15, 30])
@pytest.mark.parametrize("cached", [True, False])
def test_full_schedule_label_only_changes_and_reveal_order(monkeypatch, tmp_path, fps, cached):
    settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=False)
    with _config(tmp_path, fps):
        scene = Scene12Memorization()
        scene.voiceover_settings = settings
        scene.silent_preflight = not cached
        events = _install_animation_clock(monkeypatch, scene, fps)
        waits = []
        advance_wait = scene.wait

        def capture_wait(seconds, **kwargs):
            start, before = scene.time, _visible_text(scene)
            advance_wait(seconds, **kwargs)
            waits.append((start, scene.time, kwargs.get("frozen_frame"), before, _visible_text(scene)))

        monkeypatch.setattr(scene, "wait", capture_wait)
        pixels_by_image = {}
        original_play = scene.play_speech

        def play_and_check(*animations, **kwargs):
            for attr in ("incoming", "samples", "outgoing"):
                for card in getattr(scene, attr, []):
                    pixels = card[1].get_pixel_array()[:, :, :3].copy()
                    # Keep strong references: replaced grid cards can otherwise
                    # be freed and their Python IDs reused by outgoing images.
                    pixels_by_image.setdefault(card[1], pixels)
                    np.testing.assert_array_equal(pixels, pixels_by_image[card[1]])
            result = original_play(*animations, **kwargs)
            for attr in ("incoming", "samples", "outgoing"):
                for card in getattr(scene, attr, []):
                    np.testing.assert_array_equal(card[1].get_pixel_array()[:, :, :3], pixels_by_image[card[1]])
            return result

        monkeypatch.setattr(scene, "play_speech", play_and_check)
        original_compare = scene._compare_results

        def verify_corruption_then_compare():
            assert len(scene.samples) == 10 and set(scene.wrong_labels) == set(range(8))
            clean, _ = training_grid()
            for index, card in enumerate(scene.samples):
                target = scene.wrong_labels[index] if index < 8 else clean[index][2]
                # Transform may subdivide Bezier paths to align different glyphs;
                # those extra control points do not change the final outline.
                assert len(card[2]) == len(target)
                for glyph, expected_glyph in zip(card[2], target):
                    for bound in ("min", "max"):
                        np.testing.assert_allclose(
                            getattr(glyph.get_all_points(), bound)(axis=0),
                            getattr(expected_glyph.get_all_points(), bound)(axis=0), atol=1e-6)
                if index < 8:
                    assert card[0].get_stroke_color().to_hex() == ERROR_COLOR
            return original_compare()

        monkeypatch.setattr(scene, "_compare_results", verify_corruption_then_compare)
        scene.construct()
        assert scene.time == pytest.approx(scene.video_duration, abs=0.5/fps)
        assert scene.video_duration == pytest.approx(30 + 2 / 3)
        visible = set().union(*(event["visible"] for event in events))
        assert {"1.04%", "88.12%", "73.71%", "30.51%", SOURCE_TEXT, TAKEAWAY,
                "Fits most incorrect labels", "Fits fewer incorrect labels"} <= visible
        reveals = [event for event in events if any(kind == "GrowFromEdge" for kind, _ in event["targets"])]
        assert len(reveals) == 4
        for event, value, beat in zip(reveals, ("1.04%", "73.71%", "88.12%", "30.51%"), (6, 8, 9, 10)):
            assert value in event["visible"] and SOURCE_TEXT in event["visible"]
            assert event["start"] == pytest.approx(scene._actual_times[beat], abs=0.5/fps + 1e-8)
        # The unspoken Mixup training result stays through the spoken conclusion.
        conclusion = next(event for event in events if TAKEAWAY in event["visible"])
        assert {"1.04%", "88.12%", "73.71%", "30.51%"} <= conclusion["visible"]
        final_text = _visible_text(scene)
        assert {SOURCE_TEXT, "−58.6%", "Relative reduction in test error"} <= final_text
        assert not {"Cat", "Dog"} & final_text
        assert not hasattr(scene, "outgoing")
        start, end, frozen, before, after = waits[-1]
        assert start == pytest.approx(scene._actual_times[14], abs=0.5/fps + 1e-8)
        assert end == pytest.approx(scene.video_duration)
        assert frozen is True and before == after == final_text
        if cached:
            assert len(scene.sync_events) == len(scene.BEATS)
            for index, phrase in enumerate(scene.BEATS, 1):
                assert scene._actual_times[index] == scene.phrase_time(phrase)
            assert scene._actual_times[14] == scene.voiceover_track.duration
            assert 0.5 <= scene._actual_times[15] - scene._actual_times[14] < 0.5 + 1 / 15
            assert all(event["end"] <= scene.voiceover_track.duration for event in events)
        else:
            assert scene.sync_events == []  # Silent positions make no acoustic claims.
        complete = next(event for event in events if "Relative reduction in test error" in event["visible"])
        assert "−58.6%" in complete["visible"]
        assert complete["start"] == pytest.approx(scene._actual_times[13], abs=0.5/fps + 1e-8)
        assert scene.highlight.columns["ERM"].tracker.get_value() == 73.71
        assert scene.highlight.columns["Mixup"].tracker.get_value() == 30.51


def test_highlight_counts_without_moving_glyphs_or_changing_cairo_family(tmp_path, monkeypatch):
    monkeypatch.setattr(Scene, "render", lambda *_: pytest.fail("Rendering is prohibited"))
    with _config(tmp_path):
        highlight = MemorizationResultHighlight(load_corrupted_results())
        for column in highlight.columns.values():
            family = column.value.get_family()
            positions = [mob.get_center().copy() for mob in family]
            for value in (0, 0.01, 1.99, 9.99, 10, 19.95, column.mean):
                column.tracker.set_value(value)
                column.all.update(0)
                assert column.value.get_family() == family
                # Opacity changes must leave every glyph (and the decimal and
                # percent signs) at its original position across digit changes.
                for mob, position in zip(family, positions, strict=True):
                    np.testing.assert_allclose(mob.get_center(), position, atol=1e-10)
                assert column.bar.width / column.track.width == pytest.approx(value / 100)
                assert column.bar.get_left()[0] == pytest.approx(column.zero[0])
                expected = f"{value:05.2f}".replace(".", "")
                for index, (slot, digit) in enumerate(zip(column.digit_slots, expected, strict=True)):
                    visible = [i for i, glyph in enumerate(slot) if glyph.get_fill_opacity() > 0]
                    assert visible == ([] if index == 0 and digit == "0" else [int(digit)])
            column.finish()
            assert not column.value.updaters and not column.bar.updaters


def test_completed_highlight_uses_reported_values_equal_scales_and_safe_spacing(tmp_path, monkeypatch):
    monkeypatch.setattr(Scene, "render", lambda *_: pytest.fail("Rendering is prohibited"))
    with _config(tmp_path):
        highlight = MemorizationResultHighlight(load_corrupted_results())
        erm, mixup = (highlight.columns[method] for method in ("ERM", "Mixup"))
        for column, color in ((erm, ERM), (mixup, MIXUP)):
            column.finish()
            assert column.bar.width / column.track.width == pytest.approx(column.mean / 100)
            assert column.bar.get_fill_color().to_hex() == color
        assert erm.track.width == mixup.track.width
        assert erm.track.get_y() == mixup.track.get_y()
        assert erm.track.get_x() == -mixup.track.get_x()
        assert mixup.bar.width / erm.bar.width == pytest.approx(30.51 / 73.71)
        assert highlight.relative_reduction == pytest.approx((73.71 - 30.51) / 73.71 * 100)
        assert highlight.reduction.original_text == "−58.6%"
        assert highlight.not_equal[0].get_fill_color().to_hex() == MIXUP
        assert highlight.context.original_text == "CIFAR-10 · 80% label corruption · 3 seeds · α = 32"
        texts = [mob for mob in highlight.all.get_family() if isinstance(mob, Text)
                 and any(g.get_fill_opacity() > 0 for g in mob.family_members_with_points())]
        for text in texts:
            assert text.get_left()[0] >= -6.5 and text.get_right()[0] <= 6.5
            assert -3.15 < text.get_bottom()[1] < text.get_top()[1] < 3.65
        for index, first in enumerate(texts):
            for second in texts[index + 1:]:
                dx = min(first.get_right()[0], second.get_right()[0]) - max(first.get_left()[0], second.get_left()[0])
                dy = min(first.get_top()[1], second.get_top()[1]) - max(first.get_bottom()[1], second.get_bottom()[1])
                assert dx <= 0 or dy <= 0, (first.original_text, second.original_text)


def test_new_audio_subtitle_identity_and_measured_sync_inventory():
    settings = VoiceoverSettings.load()
    narration = load_narrations(settings.spec_path)[12]
    assert narration.paragraphs == (
        "What happens when the training labels themselves are wrong?",
        "In our experiment, we deliberately corrupted eighty percent of the training labels.",
        "ERM achieved a training error of only 1.04 percent on these incorrect labels, yet its final test error reached 73.71 percent.",
        "Mixup resisted memorizing these incorrect labels, reducing the final test error to 30.51 percent.",
        "Memorizing training labels is not the same as learning patterns that generalize.",
    )
    track = ensure_voiceover(12, settings, allow_synthesis=False)
    assert track.duration == pytest.approx(30.12)
    words = [word for cue in track.cues for word in cue["words"]]
    assert [word["text"] for word in words] == narration.text.split()
    assert all(0 <= word["start"] < word["end"] <= track.duration for word in words)
    manifest = json.loads(track.audio_path.with_name("manifest.json").read_text())
    assert (manifest["voice"], manifest["rate"], manifest["language"], manifest["pitch"], manifest["volume"]) == (
        settings.voice, "+10%", "en-US", "+0Hz", "+0%")
    inventory = json.loads((ROOT / "scripts/english_sync_12.json").read_text())
    probe = Scene12Memorization.__new__(Scene12Memorization)
    probe.scene_id, probe._speech_words, probe.sync_events = 12, words, []
    for anchor in inventory:
        assert anchor["timestamp_seconds"] == probe.phrase_time(anchor["english_phrase"])
        assert anchor["audio_sha256"] == hashlib.sha256(track.audio_path.read_bytes()).hexdigest()


def test_unrelated_scene_sources_and_all_cached_bytes_are_preserved():
    # Use the final renumbering baseline; the older Scene12 snapshot predates
    # the separately verified Scene11 audio/layout revision.
    baseline = json.loads((ROOT / "reports/conclusion_scene13/before_changes.json").read_text(encoding="utf-8"))
    settings = VoiceoverSettings.load()
    narrations = load_narrations(settings.spec_path)
    for number, old in baseline["narrations"].items():
        current = 13 if number == "14" else int(number)
        assert narrations[current].text == old["text"]
    for relative, checksum in baseline["files"].items():
        path = Path(relative).relative_to("Visualization")
        if path.name == "scene11_evidence.py":
            # The subsequent explicit repair removes its duplicate header;
            # full Scene11 lifecycle checks verify the corrected handoff.
            continue
        if ((path.name.startswith("scene") and path.suffix == ".py" and path.parent == Path(".")) or
                (path.as_posix().startswith("assets/voiceover_en/") and
                 path.as_posix() != "assets/voiceover_en/timing_report.json")):
            if path.name == "scene14_conclusion.py":
                from test_conclusion_scene13 import original_conclusion_source
                data = original_conclusion_source()
            else:
                data = (ROOT / path).read_bytes()
            assert hashlib.sha256(data).hexdigest() == checksum, relative
    timeline = load_video_timeline()
    assert ACTIVE_SCENE_IDS == tuple(range(14))
    assert timeline["target_total_seconds"] == baseline["timeline"]["target_total_seconds"] <= 600
    for number, old in baseline["timeline"]["scenes"].items():
        current = "13" if number == "14" else number
        assert timeline["scenes"][current] == old
    provenance = json.loads((ROOT / "reports/scene12/data_provenance.json").read_text(encoding="utf-8"))
    assert provenance["selection"]["columns"] == list(METRICS)
    for relative, checksum in provenance["source_files"].items():
        assert hashlib.sha256((ROOT.parent / relative).read_bytes()).hexdigest() == checksum


def test_missing_voice_phrase_fails_before_creating_visuals(monkeypatch, tmp_path):
    with _config(tmp_path):
        scene = Scene12Memorization()
        settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=False)
        track = ensure_voiceover(12, settings, allow_synthesis=False)

        def prepare(number):
            scene.scene_id, scene.voiceover_track = number, track
            scene.video_duration, scene._speech_words, scene.sync_events = 32, [], []
            return track

        monkeypatch.setattr(scene, "prepare_narration", prepare)
        with pytest.raises(ValueError, match="English trigger"):
            scene.construct()
