"""PDF geometry, measured speech and full animation lifecycle without rendering."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = ROOT / "reports/scene11_dual_chart_proposal/before_changes.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from manim import Scene, Text, tempconfig
from extract_figure2 import DEFAULT_PDF, extract
from mixup_visuals.figure2_paper import (
    APPROXIMATION_TEXT, ASSET_ROOT, EVIDENCE_MIXUP, PaperEvidencePanel, SOURCE_TEXT,
    curve_value, evidence_narration, load_figure2_data, midpoint_comparison,
)
from mixup_visuals.narration import load_narrations
from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover
from mixup_visuals.video_timeline import load_video_timeline
from scene11_evidence import Scene11Evidence
from test_scene10_timing import _install_animation_clock, _visible_text


def test_all_84_points_match_pdf_paths_and_legends():
    extracted, meta = extract(DEFAULT_PDF)
    series, saved = load_figure2_data()
    assert saved["source_pdf_sha256"] == hashlib.sha256(DEFAULT_PDF.read_bytes()).hexdigest()
    assert len(extracted) == 84
    for row in extracted:
        point = series[(row["metric"], row["method"])][row["point_index"]]
        assert (point.weight, point.value, point.pdf_x, point.pdf_y) == (
            row["lambda"], row["value"], row["pdf_x"], row["pdf_y"])
    assert meta["panels"] == saved["panels"]
    for panel in meta["panels"].values():
        assert len(panel["x_axis"]["ticks"]) == 5
        assert len(panel["y_axis"]["ticks"]) == 6
        assert panel["x_axis"]["max_tick_residual_pdf_points"] < 1e-5
        assert panel["y_axis"]["max_tick_residual_pdf_points"] < 1e-5
        for method, curve in panel["curves"].items():
            assert curve["legend_text"].lower() == method
            assert (curve["segments"], curve["points"]) == (20, 21)


def test_corrupt_or_missing_paper_data_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError, match="extract_figure2"):
        load_figure2_data(tmp_path)
    for name in ("figure2_curves.csv", "metadata.json"):
        shutil.copyfile(ASSET_ROOT / name, tmp_path / name)
    with (tmp_path / "figure2_curves.csv").open("a") as stream:
        stream.write("altered\n")
    with pytest.raises(ValueError, match="checksum"):
        load_figure2_data(tmp_path)


def test_charts_keep_original_scale_and_every_line_vertex(tmp_path, monkeypatch):
    monkeypatch.setattr(Scene, "render", lambda *_: pytest.fail("Rendering is prohibited"))
    series, metadata = load_figure2_data()
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        for metric, maximum in (("miss_rate_pct", 50), ("grad_norm", 0.5)):
            panel = PaperEvidencePanel(metric, 0, series, metadata)
            assert panel.axes.y_range[0] == 0
            assert panel.axes.y_range[1] == maximum
            for index, method in enumerate(("erm", "mixup")):
                anchors = panel.curves[index].get_anchors()
                # Manim stores shared endpoints twice, but never inserts a
                # spline or a data point between the original 21 vertices.
                assert panel.curves[index].get_num_curves() == 20
                for point in series[(metric, method)]:
                    assert any(np.allclose(anchor, panel.axes.c2p(point.weight, point.value)) for anchor in anchors)


def _evidence_animation_clock(monkeypatch, scene, fps):
    """Observe geometry and visibility during the actual animation lifecycle."""
    events = _install_animation_clock(monkeypatch, scene, fps)
    run_clock = Scene.play
    update_mobjects = scene.update_mobjects
    samples = []

    def snapshot():
        members = {id(item) for item in scene.get_mobject_family_members()}

        def visible(item):
            return id(item) in members and any(
                glyph.get_fill_opacity() > 0
                for glyph in item.family_members_with_points())

        panels = {}
        for name in ("miss", "gradient"):
            panel = getattr(scene, name, None)
            if panel is None:
                continue
            panels[name] = {
                "curves_present": all(id(curve) in members for curve in panel.curves),
                "curve_opacities": [curve.get_stroke_opacity() for curve in panel.curves],
                "axes": np.array([panel.axes.c2p(0, 0), panel.axes.c2p(1, panel.maximum)]),
                "weight": panel.weight.get_value(),
                "values_visible": all(visible(value) for value in panel.values),
                "value_opacities": [glyph.get_fill_opacity()
                                    for value in panel.values if visible(value)
                                    for glyph in value.family_members_with_points()],
                "result_visible": visible(panel.result),
                "result_opacities": [glyph.get_fill_opacity()
                                     for glyph in panel.result.family_members_with_points()]
                                    if visible(panel.result) else [],
            }
        return panels

    def observe_update(dt, *args, **kwargs):
        update_mobjects(dt, *args, **kwargs)
        samples.append(snapshot())

    def observe_play(*args, **kwargs):
        run_clock(*args, **kwargs)
        events[-1]["panels"] = snapshot()

    monkeypatch.setattr(scene, "update_mobjects", observe_update)
    monkeypatch.setattr(Scene, "play", observe_play)
    return events, samples


@pytest.mark.parametrize("fps", [15, 30])
def test_dual_charts_keep_fixed_geometry_and_measured_focus_schedule(monkeypatch, tmp_path, fps):
    settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=fps == 15)
    track = ensure_voiceover(11, settings, allow_synthesis=False)
    with tempconfig({"media_dir": str(tmp_path), "text_dir": str(tmp_path / "texts"),
                     "tex_dir": str(tmp_path / "Tex"), "frame_rate": fps,
                     "dry_run": True, "write_to_movie": False, "save_last_frame": False,
                     "frame_width": 128/9, "frame_height": 8}):
        scene = Scene11Evidence()
        scene.voiceover_settings = settings
        events, samples = _evidence_animation_clock(monkeypatch, scene, fps)
        original_intro = scene._introduce_experiment
        original_hold = scene._hold_final_frame
        waits = []
        advance_wait = scene.wait

        def capture_wait(seconds, **kwargs):
            start, before = scene.time, _visible_text(scene)
            advance_wait(seconds, **kwargs)
            waits.append((start, scene.time, kwargs.get("frozen_frame"), before, _visible_text(scene)))

        monkeypatch.setattr(scene, "wait", capture_wait)

        def check_incoming_frame_then_intro():
            from manim import LEFT, UP
            from mixup_visuals.evidence_visuals import method_legend
            from mixup_visuals.theme import label
            expected_header = label("5.2   BEHAVIOR BETWEEN TRAINING SAMPLES", 20)
            expected_header.to_corner(UP + LEFT, buff=0.45)
            expected_legend = method_legend(y=2.75)
            assert _visible_text(scene) == {"ERM", "Mixup", expected_header.original_text}
            for actual, expected in ((scene.header, expected_header), (scene.legend, expected_legend)):
                assert actual.get_center() == pytest.approx(expected.get_center())
                assert actual.width == pytest.approx(expected.width)
                assert actual.height == pytest.approx(expected.height)
            original_intro()

        def check_final_layout_then_hold():
            texts = [item for item in scene.get_mobject_family_members()
                     if isinstance(item, Text) and any(
                         glyph.get_fill_opacity() > 0 for glyph in item.family_members_with_points())]
            for item in texts:
                assert item.get_left()[0] > -6.9 and item.get_right()[0] < 6.9, item.original_text
                assert item.get_bottom()[1] > -3.7 and item.get_top()[1] < 3.8, item.original_text
            for index, first in enumerate(texts):
                for second in texts[index+1:]:
                    dx = min(first.get_right()[0], second.get_right()[0])-max(first.get_left()[0], second.get_left()[0])
                    dy = min(first.get_top()[1], second.get_top()[1])-max(first.get_bottom()[1], second.get_bottom()[1])
                    assert dx <= 0 or dy <= 0, (first.original_text, second.original_text)
            for panel in (scene.miss, scene.gradient):
                assert panel.arrow.get_start() == pytest.approx(panel.point("mixup", 0.5)+[0.17, 0, 0])
                assert panel.arrow.get_end() == pytest.approx(panel.point("erm", 0.5)+[0.17, 0, 0])
                for method, value in zip(("erm", "mixup"), panel.values):
                    assert value.get_left()[0] == pytest.approx(panel.point(method, 0.5)[0]+0.45)
                    offset = 0.55 if method == "erm" else 0.20
                    assert value.get_center()[1] == pytest.approx(panel.point("erm", 0.5)[1]+offset)
                    assert value.get_bottom()[1] > max(curve.get_top()[1] for curve in panel.curves)
            original_hold()

        monkeypatch.setattr(scene, "_introduce_experiment", check_incoming_frame_then_intro)
        monkeypatch.setattr(scene, "_hold_final_frame", check_final_layout_then_hold)
        scene.construct()
        assert scene.time == pytest.approx(scene.video_duration, abs=0.5/fps)
        assert scene.video_duration == 24.0
        assert track.audio_path is not None
        assert track.duration == pytest.approx(23.472)
        for beat, phrase in enumerate(scene.BEATS, start=1):
            assert scene._actual_times[beat] == scene.phrase_time(phrase)
        assert len(scene.sync_events) == len(scene.BEATS)
        visible = set().union(*(event["visible"] for event in events))
        assert {SOURCE_TEXT, APPROXIMATION_TEXT, scene.miss.result.original_text,
                scene.gradient.result.original_text, "Empirical Evidence on CIFAR-10"} <= visible
        assert not {"Frog", "Not a miss"} & visible
        assert not any(kind == "Create" for event in events for kind, _ in event["targets"])
        chart_events = [event for event in events if any(
            panel["curves_present"] for panel in event["panels"].values())]
        assert chart_events
        first = chart_events[0]
        assert first["start"] == pytest.approx(scene.phrase_time(scene.BEATS[0]), abs=0.5/fps)
        assert first["end"] < 1
        assert SOURCE_TEXT in first["visible"]
        assert all(panel["curves_present"] for panel in first["panels"].values())
        for event in chart_events:
            assert all(panel["curves_present"] for panel in event["panels"].values())
            assert SOURCE_TEXT in event["visible"]
        for sample in samples:
            for name, panel in sample.items():
                assert panel["weight"] == 0.5
                assert panel["axes"] == pytest.approx(first["panels"][name]["axes"])
        # Focus changes affect curves only. Once values appear they remain
        # fully legible while attention moves to the other metric.
        miss_focus = [event for event in chart_events
                      if event["panels"]["gradient"]["curve_opacities"] == pytest.approx([0.55, 0.55])]
        gradient_focus = [event for event in chart_events
                          if event["panels"]["miss"]["curve_opacities"] == pytest.approx([0.55, 0.55])]
        assert miss_focus and gradient_focus
        assert miss_focus[0]["start"] < gradient_focus[0]["start"]
        for event in gradient_focus:
            assert event["panels"]["miss"]["values_visible"]
            assert event["panels"]["miss"]["result_visible"]
        for event in chart_events:
            for panel in event["panels"].values():
                assert all(opacity == pytest.approx(1) for opacity in panel["value_opacities"])
                assert all(opacity == pytest.approx(1) for opacity in panel["result_opacities"])
        for name, metric in (("miss", "miss_rate_pct"), ("gradient", "grad_norm")):
            reduction = midpoint_comparison(scene.series, metric).relative_reduction_pct
            phrase = f"approximately {reduction:.0f} percent"
            reveal = next(event for event in chart_events if event["panels"][name]["result_visible"])
            assert reveal["start"] == pytest.approx(scene.phrase_time(phrase), abs=0.5/fps)
            assert reveal["panels"][name]["values_visible"]
            assert all(event["panels"][name]["result_visible"]
                       and event["panels"][name]["values_visible"]
                       for event in chart_events if event["start"] >= reveal["start"])
        summary = [event for event in events if ("FadeIn", scene.takeaway.text) in event["targets"]][0]
        assert {scene.miss.result.original_text, scene.gradient.result.original_text, SOURCE_TEXT} <= summary["visible"]
        assert all(panel["curve_opacities"] == pytest.approx([1, 1])
                   for panel in summary["panels"].values())
        assert not any("percentage points" in text or "absolute reduction" in text for text in visible)
        assert all(event["end"] <= track.duration for event in events)
        start, end, frozen, before, after = waits[-1]
        assert start == pytest.approx(track.duration, abs=0.5/fps)
        assert end == pytest.approx(scene.video_duration)
        assert frozen is True and before == after == _visible_text(scene)
        assert 0.5 <= end - track.duration < 0.5 + 1 / 15
        assert {SOURCE_TEXT, APPROXIMATION_TEXT, scene.miss.result.original_text,
                scene.gradient.result.original_text, scene.takeaway.original_text} <= after
        assert not {"Cat", "Dog"} & after
        for panel in (scene.miss, scene.gradient):
            assert not panel.probe.updaters
            assert panel.weight.get_value() == 0.5
            for marker, method in zip(panel.markers, ("erm", "mixup")):
                assert marker.get_center() == pytest.approx(panel.point(method, 0.5))
        assert np.linalg.norm(scene.miss.axes.c2p(1, 0)-scene.miss.axes.c2p(0, 0)) == pytest.approx(5.35)
        assert scene.miss.axes.c2p(0.5, 0)[1] == pytest.approx(scene.gradient.axes.c2p(0.5, 0)[1])
        assert scene.source.get_bottom()[1] > -3.25
        assert scene.source.width < 12.7


def test_new_audio_exact_narration_and_other_audio_are_preserved():
    settings = VoiceoverSettings.load()
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    narrations = load_narrations(settings.spec_path)
    for old_number, old in baseline["narrations"].items():
        if old_number == "11":
            continue
        number = 13 if old_number == "14" else int(old_number)
        assert narrations[number].text == old["text"]
        track = ensure_voiceover(number, settings, allow_synthesis=False)
        assert track.duration == old["duration"]
        for name, checksum in old["files"].items():
            if old_number == "14" and name == "manifest.json":
                previous = settings.cache_dir / "scene14" / track.audio_path.parent.name / name
                assert hashlib.sha256(previous.read_bytes()).hexdigest() == checksum
                previous_manifest = json.loads(previous.read_text(encoding="utf-8"))
                migrated = json.loads(track.audio_path.with_name(name).read_text(encoding="utf-8"))
                assert migrated["scene_id"] == 13
                assert migrated["renumbered_from_scene_id"] == 14
                assert {key: value for key, value in migrated.items()
                        if key not in {"scene_id", "renumbered_from_scene_id"}} == {
                            key: value for key, value in previous_manifest.items()
                            if key not in {"scene_id", "renumbered_from_scene_id"}}
            else:
                assert hashlib.sha256(track.audio_path.with_name(name).read_bytes()).hexdigest() == checksum
    track = ensure_voiceover(11, settings, allow_synthesis=False)
    words = [word for cue in track.cues for word in cue["words"]]
    assert [word["text"] for word in words] == narrations[11].text.split()
    assert all(0 <= word["start"] < word["end"] <= track.duration for word in words)
    assert "our experiments" not in narrations[11].text.lower()
    assert len(narrations[11].text.split()) <= 50
    series, _ = load_figure2_data()
    assert narrations[11].text == evidence_narration(series)
    inventory = json.loads((ROOT / "scripts/english_sync_11.json").read_text(encoding="utf-8"))
    resolver = Scene11Evidence.__new__(Scene11Evidence)
    resolver.scene_id, resolver._speech_words, resolver.sync_events = 11, words, []
    for entry in inventory:
        assert (entry["timestamp_seconds"], entry["phrase_end_seconds"]) == resolver.phrase_span(entry["english_phrase"])
        assert entry["audio_sha256"] == hashlib.sha256(track.audio_path.read_bytes()).hexdigest()
    timeline = load_video_timeline()
    allocation = timeline["scenes"]["11"]
    assert allocation["video_seconds"] == 24.0
    assert allocation["final_frame_hold_seconds"] == 0.5
    assert 0.5 <= allocation["video_seconds"] - track.duration < 0.5 + 1 / 15
    assert "handoff_start_seconds" not in allocation
    assert "handoff_animation_seconds" not in allocation
    assert allocation["end_seconds"] == timeline["scenes"]["12"]["start_seconds"]


@pytest.mark.parametrize("fps", [15, 30])
def test_silent_preflight_keeps_the_audio_sized_storyboard(monkeypatch, tmp_path, fps):
    settings = replace(VoiceoverSettings.load(), enabled=False, subtitles=False)
    with tempconfig({"media_dir": str(tmp_path), "text_dir": str(tmp_path / "texts"),
                     "tex_dir": str(tmp_path / "Tex"), "frame_rate": fps,
                     "dry_run": True, "write_to_movie": False, "save_last_frame": False,
                     "frame_width": 128/9, "frame_height": 8}):
        scene = Scene11Evidence()
        scene.voiceover_settings = settings
        scene.silent_preflight = True
        events, samples = _evidence_animation_clock(monkeypatch, scene, fps)
        scene.construct()
        assert scene.voiceover_track.audio_path is None
        assert scene.time == pytest.approx(24.0, abs=0.5/fps)
        assert events[-1]["end"] < 23.472
        assert {SOURCE_TEXT, scene.takeaway.original_text} <= _visible_text(scene)
        assert not {"Cat", "Dog"} & _visible_text(scene)
        assert all(panel["weight"] == 0.5 for sample in samples for panel in sample.values())


def test_midpoint_reductions_and_script_are_computed_from_the_plotted_segments():
    series, _ = load_figure2_data()
    for metric in ("miss_rate_pct", "grad_norm"):
        stats = midpoint_comparison(series, metric)
        assert stats.absolute_reduction == stats.erm-stats.mixup
        assert stats.relative_reduction_pct == pytest.approx(100*(1-stats.mixup/stats.erm))
        for method in ("erm", "mixup"):
            points = series[(metric, method)]
            left, right = points[9:11] if points[10].weight >= 0.5 else points[10:12]
            expected = left.value + (right.value-left.value)*(0.5-left.weight)/(right.weight-left.weight)
            assert getattr(stats, method) == pytest.approx(expected)
    assert midpoint_comparison(series, "miss_rate_pct").relative_reduction_pct == pytest.approx(63.4294010958)
    assert midpoint_comparison(series, "grad_norm").relative_reduction_pct == pytest.approx(78.3388495783)
    with pytest.raises(ValueError):
        curve_value(series, "grad_norm", "erm", 1.01)


def test_static_midpoint_callouts_use_data_and_preserve_compact_axes(tmp_path):
    series, metadata = load_figure2_data()
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        for metric, center_x in (("miss_rate_pct", -3.35), ("grad_norm", 3.35)):
            panel = PaperEvidencePanel(metric, center_x, series, metadata, show_detail=False)
            panel.weight.set_value(0.5)
            panel.update_probe()
            panel.stop_probe()
            for marker, method in zip(panel.markers, ("erm", "mixup")):
                assert marker.get_center() == pytest.approx(panel.point(method, 0.5))
            assert panel.lambda_number.get_value() == pytest.approx(0.5)
            assert panel.guide.get_start() == pytest.approx(panel.axes.c2p(0.5, 0))
            assert not panel.probe.updaters
            assert np.linalg.norm(panel.axes.c2p(1, 0)-panel.axes.c2p(0, 0)) == pytest.approx(5.35)
            assert panel.curves[1].get_stroke_color().to_hex() == EVIDENCE_MIXUP
            expected = midpoint_comparison(series, metric)
            assert f"{expected.relative_reduction_pct:.0f}%" in panel.result.original_text
            for method, value in zip(("erm", "mixup"), panel.values):
                display = (f"{getattr(expected, method):.1f}%" if metric == "miss_rate_pct"
                           else f"{getattr(expected, method):.3f}")
                assert display in value.original_text
            assert not any("percentage points" in getattr(item, "original_text", "")
                           or "absolute reduction" in getattr(item, "original_text", "")
                           for item in panel.result_group.get_family())


def test_unrelated_files_and_scene_data_remain_byte_identical():
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    allowed = {
        "Visualization/scene11_evidence.py", "Visualization/mixup_visuals/figure2_paper.py",
        "Visualization/scripts/Mixup_Scene_Specification_EN.md", "Visualization/scripts/english_sync_11.json",
        "Visualization/scripts/english_timeline.json", "Visualization/tests/test_scene11_paper.py",
        "Visualization/tools/prepare_scene11.py", "Visualization/assets/voiceover_en/timing_report.json",
        "Visualization/tests/test_english_scenes_06_12.py", "Visualization/README.md",
        # The final Conclusion was subsequently renumbered14→13, without
        # changing its visual content or any empirical data.
        "Visualization/render.py", "Visualization/mixup_visuals/video_timeline.py",
        "Visualization/mixup_visuals/corrupted_labels.py", "Visualization/scripts/english_sync_06_12.json",
        "Visualization/tools/prepare_scene12.py", "Visualization/tools/check_english.py",
        "Visualization/tests/test_video_timeline.py", "Visualization/tests/test_introduction.py",
        "Visualization/tests/test_voiceover_lead_in.py", "Visualization/tests/test_scene12_memorization.py",
        "Visualization/tests/test_english_voiceover.py",
        "Visualization/tests/test_combine_preview.py",
        "Visualization/mixup_visuals/introduction_data.py",
    }
    for name, checksum in baseline["files"].items():
        if name == "Visualization/scene14_conclusion.py":
            from test_conclusion_scene13 import original_conclusion_source
            assert hashlib.sha256(original_conclusion_source()).hexdigest() == checksum
        elif name not in allowed:
            assert hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest() == checksum, name
