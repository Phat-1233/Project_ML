"""Recorded predictions, provenance, and non-rendering prediction geometry."""

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import ValueTracker, tempconfig

from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.prediction_behavior import (
    CLASS_NAMES, DEFAULT_PREDICTIONS_DIR, METHODS,
    PairedPredictionInputs, PredictionChart, load_predictions,
)
from mixup_visuals.theme import ERROR_COLOR, FOREGROUND


@pytest.fixture(scope="module")
def data():
    return load_predictions()


@pytest.fixture(scope="module")
def recorded():
    return json.loads((DEFAULT_PREDICTIONS_DIR / "predictions.json").read_text(encoding="utf-8"))


def test_recorded_grid_and_class_order_are_canonical_and_immutable(data, recorded):
    assert tuple(CLASS_NAMES) == (
        "airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck",
    )
    assert list(CLASS_NAMES) == recorded["class_order"]
    assert [entry["name"] for entry in data.manifest["class_order"]] == list(CLASS_NAMES)
    np.testing.assert_array_equal(data.weights, np.arange(101) / 100)
    assert not data.weights.flags.writeable
    with pytest.raises(TypeError):
        data.probabilities_by_method["other"] = np.ones((101, 10))


@pytest.mark.parametrize("method", METHODS)
def test_every_recorded_vector_is_loaded_exactly_without_normalization(data, recorded, method):
    expected = np.array([sample[method]["probabilities"] for sample in recorded["samples"]])
    actual = data.probabilities_by_method[method]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(data.probabilities(method, data.weights), expected)
    assert actual.shape == (101, 10)
    assert not actual.flags.writeable
    assert np.all(np.isfinite(actual))
    assert np.all((actual >= 0) & (actual <= 1))
    np.testing.assert_allclose(actual.sum(axis=-1), 1, atol=1e-6, rtol=0)
    assert np.all(actual > 0), "Small measured probabilities must not be replaced with zero"
    np.testing.assert_array_equal(actual.argmax(axis=1), [sample[method]["predicted_class_id"]
                                                       for sample in recorded["samples"]])
    assert [CLASS_NAMES[index] for index in actual.argmax(axis=1)] == [
        sample[method]["predicted_class_name"] for sample in recorded["samples"]
    ]
    for index, weight in enumerate(data.weights):
        np.testing.assert_array_equal(data.probabilities(method, weight), expected[index])


@pytest.mark.parametrize("method", METHODS)
def test_display_interpolation_preserves_knots_and_has_no_extra_smoothing(data, method):
    weights = (data.weights[:-1] + data.weights[1:]) / 2
    expected = (data.probabilities_by_method[method][:-1]
                + data.probabilities_by_method[method][1:]) / 2
    np.testing.assert_allclose(data.probabilities(method, weights), expected, atol=2e-15, rtol=0)
    assert data.probabilities(method, weights.reshape(10, 10)).shape == (10, 10, 10)
    assert np.all(data.is_measured(data.weights))
    assert not np.any(data.is_measured(weights))
    assert bool(data.is_measured(0.43))
    assert not bool(data.is_measured(0.435))


@pytest.mark.parametrize("weight", [-0.001, 1.001, np.nan, np.inf, -np.inf])
def test_invalid_ratios_fail_instead_of_clipping_or_extrapolating(data, weight):
    with pytest.raises(ValueError):
        data.probabilities("erm", weight)


def test_unknown_model_has_no_fallback(data):
    with pytest.raises(ValueError):
        data.probabilities("unknown", 0.5)


def test_csv_and_summary_match_the_primary_json_and_recorded_input_hashes(data, recorded):
    summary = json.loads((DEFAULT_PREDICTIONS_DIR / "summary.json").read_text(encoding="utf-8"))
    with (DEFAULT_PREDICTIONS_DIR / "predictions.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 202
    for index, sample in enumerate(recorded["samples"]):
        expected_hash = data.manifest["verification"]["sample_input_sha256"][index]
        assert sample["normalized_input_sha256"] == expected_hash
        for method_index, method in enumerate(METHODS):
            row = rows[2 * index + method_index]
            assert row["model"] == method
            assert float(row["lambda"]) == sample["lambda"]
            assert row["normalized_input_sha256"] == expected_hash
            assert [float(row[f"p_{name}"]) for name in CLASS_NAMES] == sample[method]["probabilities"]
            assert int(row["predicted_class_id"]) == sample[method]["predicted_class_id"]
            assert row["predicted_class_name"] == sample[method]["predicted_class_name"]
            unrelated = [class_id for class_id in range(10) if class_id not in (3, 5)]
            peak = max(unrelated, key=lambda class_id: sample[method]["probabilities"][class_id])
            assert int(row["highest_unrelated_class_id"]) == peak
            assert row["highest_unrelated_class_name"] == CLASS_NAMES[peak]
            assert float(row["highest_unrelated_probability"]) == sample[method]["probabilities"][peak]
    assert summary["cat_index"] == data.manifest["images"]["cat"]["index"]
    assert summary["dog_index"] == data.manifest["images"]["dog"]["index"]
    for method in METHODS:
        actual = data.probabilities_by_method[method]
        expected_hash = hashlib.sha256(actual.astype(np.float32).tobytes()).hexdigest()
        assert expected_hash == data.manifest["verification"]["probability_sha256"][method]
        metrics = data.metrics(method)
        exported = summary["metrics"][method]
        for key, export_key in (
            ("prediction_miss_rate", "prediction_miss_rate"),
            ("prediction_total_variation_l1", "prediction_total_variation_l1"),
            ("max_step_l1", "maximum_local_variation_l1"),
            ("argmax_change_count", "argmax_change_count"),
        ):
            if isinstance(metrics[key], float):
                assert metrics[key] == pytest.approx(exported[export_key], abs=1e-12)
            else:
                assert metrics[key] == exported[export_key]
        assert metrics["max_step_lambda_interval"] == pytest.approx(
            exported["maximum_local_variation_lambda_interval"])
        assert metrics["unrelated_argmax_intervals"] == [
            {key: interval[key] for key in ("lambda_start", "lambda_end", "class_id", "class_name")}
            for interval in exported["unrelated_argmax_intervals"]
        ]


def test_original_artifacts_have_the_exported_hashes(data):
    for relative_path, expected in data.manifest["artifacts_sha256"].items():
        path = DEFAULT_PREDICTIONS_DIR / relative_path
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected


def test_exported_pair_matches_the_selected_kaggle_candidate_pixel_for_pixel(data):
    selection = data.manifest["selection"]
    assert selection["source_directory"] == "scene08_between/candidate01_cat21739_dog28144"
    source = ROOT / "assets" / selection["source_directory"]
    assert hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest() == (
        selection["source_manifest_sha256"])
    for animal, actual in (("cat", data.cat_pixels), ("dog", data.dog_pixels)):
        with Image.open(source / "images" / f"{animal}.png") as image:
            expected = np.asarray(image.convert("RGB"))
        np.testing.assert_array_equal(actual, expected)
        assert data.manifest["images"][animal]["index"] == {"cat": 21739, "dog": 28144}[animal]
        assert actual.shape == (32, 32, 3)
        assert actual.dtype == np.uint8
        assert not actual.flags.writeable
        assert hashlib.sha256(actual.tobytes()).hexdigest() == data.manifest["images"][animal]["pixel_sha256"]


def test_training_setup_and_source_details_match_the_export(data):
    checkpoints = data.manifest["checkpoints"]
    configs = [checkpoints[method]["config"] for method in METHODS]
    for method, alpha in (("erm", 0), ("mixup", 1)):
        model = checkpoints[method]
        assert model["architecture"] == "preact_resnet18"
        assert model["seed"] == 0
        assert model["alpha"] == alpha
        assert model["selection"] == "final"
        assert model["training_epochs"] == model["selected_epoch_1_based"] == 200
        assert model["config"]["dataset"] == "cifar10"
    assert {key for key in configs[0] if configs[0][key] != configs[1][key]} == {"alpha", "run_name"}
    assert "final" in data.source_details.lower()
    assert "18" in data.source_details
    assert "200" in data.source_details


def test_selected_pair_preserves_recorded_unrelated_erm_predictions_and_smoother_mixup(data):
    erm = data.metrics("erm")
    mixup = data.metrics("mixup")
    assert erm["prediction_miss_rate"] == pytest.approx(52 / 101)
    assert mixup["prediction_miss_rate"] == 0
    assert erm["unrelated_argmax_intervals"] == [{
        "lambda_start": 0.12, "lambda_end": 0.63, "class_id": 4, "class_name": "deer",
    }]
    assert mixup["unrelated_argmax_intervals"] == []
    assert erm["argmax_change_count"] == 2
    assert mixup["argmax_change_count"] == 1
    assert mixup["prediction_total_variation_l1"] < erm["prediction_total_variation_l1"]
    assert mixup["max_step_l1"] < erm["max_step_l1"]
    assert data.replay_weights == pytest.approx((0.64, 0.63))
    for method in METHODS:
        assert data.probabilities(method, 0).argmax() == 5
        assert data.probabilities(method, 1).argmax() == 3
    assert data.probabilities("erm", 0.43).argmax() == 4
    assert data.probabilities("erm", 0.43)[4] == pytest.approx(0.9992234706878662)
    assert data.probabilities("mixup", 0.43).argmax() == 5
    assert data.probabilities("erm", 0.5).argmax() == 4
    assert data.probabilities("mixup", 0.5).argmax() == 3
    np.testing.assert_array_equal(data.probabilities("erm", [0.11, 0.12]).argmax(axis=1), [5, 4])
    np.testing.assert_array_equal(data.probabilities("erm", [0.63, 0.64]).argmax(axis=1), [4, 3])
    np.testing.assert_array_equal(data.probabilities("mixup", [0.46, 0.47]).argmax(axis=1), [5, 3])
    replay_changes = {method: np.abs(np.diff(data.probabilities(method, data.replay_weights), axis=0)).sum()
                      for method in METHODS}
    assert replay_changes["erm"] == pytest.approx(0.625851772699896)
    assert replay_changes["mixup"] == pytest.approx(0.03128673345781863)


@pytest.fixture
def copied_export(tmp_path):
    destination = tmp_path / "export"
    shutil.copytree(DEFAULT_PREDICTIONS_DIR, destination)
    return destination


@pytest.mark.parametrize("relative_path", ["predictions.json", "manifest.json", "images/cat.png", "images/dog.png"])
def test_missing_required_data_fails_without_generated_fallback(copied_export, relative_path):
    (copied_export / relative_path).unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        load_predictions(copied_export)


@pytest.mark.parametrize("corruption", ["class_order", "grid", "duplicate", "shape", "nan", "sum", "argmax"])
def test_corrupt_primary_data_fails_instead_of_repairing_it(copied_export, corruption):
    path = copied_export / "predictions.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if corruption == "class_order":
        payload["class_order"][0], payload["class_order"][1] = payload["class_order"][1], payload["class_order"][0]
    elif corruption == "grid":
        payload["samples"].reverse()
    elif corruption == "duplicate":
        payload["samples"][1]["lambda"] = payload["samples"][0]["lambda"]
    elif corruption == "shape":
        payload["samples"][50]["erm"]["probabilities"].pop()
    elif corruption == "nan":
        payload["samples"][50]["erm"]["probabilities"][0] = float("nan")
    elif corruption == "sum":
        payload["samples"][50]["erm"]["probabilities"][3] = 0.5
    elif corruption == "argmax":
        payload["samples"][50]["erm"]["predicted_class_id"] = 6
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_predictions(copied_export)


def test_changed_input_pixels_fail_provenance_validation(copied_export):
    path = copied_export / "images" / "cat.png"
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB")).copy()
    pixels[0, 0, 0] ^= 1
    Image.fromarray(pixels).save(path)
    with pytest.raises(ValueError):
        load_predictions(copied_export)


def test_both_panels_show_the_same_recorded_pair_at_every_shared_ratio(data, tmp_path):
    weight = ValueTracker(1)
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        paired = PairedPredictionInputs(weight, cat_pixels=data.cat_pixels, dog_pixels=data.dog_pixels)
        paired.scale(0.72).move_to([0.4, 0.25, 0])
        positions = [image.get_center().copy() for image in paired.images]
        for ratio in (1, 0.75, 0.5, 0.43, 0.425, 0.42, 0.35, 0.25, 0):
            weight.set_value(ratio)
            paired.images.update(0)
            expected = mixup_pixels(data.cat_pixels, data.dog_pixels, ratio)
            for image, position in zip(paired.images, positions):
                np.testing.assert_array_equal(image.get_pixel_array()[:, :, :3], expected)
                np.testing.assert_allclose(image.get_center(), position)
            np.testing.assert_array_equal(paired.images[0].get_pixel_array(),
                                          paired.images[1].get_pixel_array())
        paired.images[0].set_opacity(0.4)
        first_alpha = paired.images[0].get_pixel_array()[:, :, 3].copy()
        weight.set_value(0.37)
        paired.images.update(0)
        np.testing.assert_array_equal(paired.images[0].get_pixel_array()[:, :, 3], first_alpha)
        np.testing.assert_array_equal(paired.images[0].get_pixel_array()[:, :, :3],
                                      paired.images[1].get_pixel_array()[:, :, :3])
    np.testing.assert_array_equal(paired.cat_pixels, data.cat_pixels)
    np.testing.assert_array_equal(paired.dog_pixels, data.dog_pixels)
    assert not paired.cat_pixels.flags.writeable
    assert not paired.dog_pixels.flags.writeable


def test_all_ten_bar_heights_and_argmax_follow_recorded_data_after_layout_changes(data, tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        chart = PredictionChart(center_x=-3.4, probabilities=data.probabilities("erm", 1))
        chart.scale(0.8).move_to([1.2, -0.3, 0])
        baseline = chart.axes.c2p(0, 0)[1]
        x_positions = [chart.axes.c2p(index + 0.5, 0)[0] for index in range(10)]
        for method in METHODS:
            for weight in data.weights:
                probabilities = data.probabilities(method, weight)
                chart.set_probabilities(probabilities)
                for index, (bar, probability) in enumerate(zip(chart.bars, probabilities)):
                    assert bar.get_x() == pytest.approx(x_positions[index])
                    assert bar.get_bottom()[1] == pytest.approx(baseline)
                    assert bar.get_top()[1] == pytest.approx(chart.axes.c2p(index + 0.5, probability)[1])
                winner = int(np.argmax(probabilities))
                assert chart._argmax == winner
                assert chart.argmax_marker.get_x() == pytest.approx(x_positions[winner])
                assert chart.argmax_marker.get_y() == pytest.approx(chart.axes.c2p(winner + 0.5, probabilities[winner])[1])
                np.testing.assert_array_equal(chart.probabilities, probabilities)
                assert chart.unrelated_label.get_fill_opacity() == pytest.approx(int(winner not in (3, 5)))
        assert chart.prediction_label.original_text == "Trained model predictions"
        assert chart.prediction_label.get_fill_opacity() == pytest.approx(1)


def test_chart_can_highlight_any_unrelated_argmax_without_fixing_frog(data, tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        chart = PredictionChart(probabilities=data.probabilities("mixup", 0.5))
        # These permutations exercise a generic argmax in test fixtures only;
        # they are never replacement inference or production fallback data.
        source = data.probabilities("mixup", 0.5)
        for winner in range(10):
            values = np.roll(source, winner - int(source.argmax()))
            chart.set_probabilities(values)
            assert chart._argmax == winner
            assert chart.argmax_labels[winner].get_fill_opacity() == pytest.approx(1)
            assert all(label.get_fill_opacity() == pytest.approx(0)
                       for index, label in chart.argmax_labels.items() if index != winner)
            color = FOREGROUND if winner in (3, 5) else ERROR_COLOR
            assert chart.argmax_marker.get_color().to_hex().lower() == color.lower()
            assert chart.unrelated_label.get_fill_opacity() == pytest.approx(int(winner not in (3, 5)))


def test_chart_rejects_bad_vectors_without_normalizing_them(data, tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        chart = PredictionChart(probabilities=data.probabilities("erm", 1))
        for values in (np.ones(10), np.zeros(10), np.ones(9) / 9,
                       np.full(10, np.nan), np.array([-0.1] + [1.1 / 9] * 9)):
            with pytest.raises(ValueError):
                chart.set_probabilities(values)


def test_scene08_is_available_through_the_shared_render_command():
    from render import SCENES
    from scene08_prediction_behavior import Scene08PredictionBehavior

    assert SCENES[8] == (Scene08PredictionBehavior, "scene08_prediction_behavior")


def test_shared_scene_tracker_updates_both_models_and_keeps_prediction_labels_fixed(data, tmp_path):
    from scene08_prediction_behavior import Scene08PredictionBehavior

    with tempconfig({"media_dir": str(tmp_path), "dry_run": True,
                     "frame_width": 128 / 9, "frame_height": 8}):
        scene = Scene08PredictionBehavior.__new__(Scene08PredictionBehavior)
        scene.add = Mock()
        scene._add_chrome()
        for weight in (1, 0.43, 0.425, 0.42, 0.35, 0):
            scene.weight.set_value(weight)
            scene.input_view.outputs.update(0)
            for method, chart in scene.charts.items():
                chart.update(0)
                np.testing.assert_array_equal(chart.probabilities, data.probabilities(method, weight))
                assert chart.prediction_label.original_text == "Trained model predictions"
                assert chart.prediction_label.get_fill_opacity() == pytest.approx(1)
            for image in scene.input_view.images:
                np.testing.assert_array_equal(image.get_pixel_array()[:, :, :3],
                                              mixup_pixels(data.cat_pixels, data.dog_pixels, weight))
        # Source text fits in the gap above the shared subtitle band and below
        # the prediction labels, evaluated from object bounds without a frame.
        assert scene.data_source.get_bottom()[1] > scene.CAPTION_Y + 0.15
        assert scene.data_source.get_top()[1] < min(
            chart.prediction_label.get_bottom()[1] for chart in scene.charts.values()) - 0.02
        assert scene.data_source.width < 12.7


@pytest.mark.parametrize("fps", [15, 30])
def test_complete_scene_uses_cached_words_and_preserves_handoff_without_rendering(monkeypatch, tmp_path, fps):
    from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover
    from scene08_prediction_behavior import Scene08PredictionBehavior
    from test_scene10_timing import _install_animation_clock, _visible_text

    shared_settings = VoiceoverSettings.load()
    track = ensure_voiceover(8, shared_settings, allow_synthesis=False)
    with tempconfig({"media_dir": str(tmp_path), "text_dir": str(tmp_path / "texts"),
                     "tex_dir": str(tmp_path / "Tex"), "frame_rate": fps,
                     "dry_run": True, "write_to_movie": False,
                     "save_last_frame": False, "frame_width": 128 / 9,
                     "frame_height": 8}):
        scene = Scene08PredictionBehavior()
        scene.voiceover_settings = replace(shared_settings, enabled=False, subtitles=False)
        events = _install_animation_clock(monkeypatch, scene, fps)
        monkeypatch.setattr(scene.camera, "capture_mobjects",
                            lambda *_args, **_kwargs: pytest.fail("No frame capture is permitted"))
        original_update = scene.update_mobjects
        checked_weights = []
        observed_winners = {method: set() for method in METHODS}

        def check_shared_state(dt):
            original_update(dt)
            if not hasattr(scene, "charts"):
                return
            weight = scene.weight.get_value()
            checked_weights.append(weight)
            for method, chart in scene.charts.items():
                np.testing.assert_array_equal(chart.probabilities,
                                              scene.predictions.probabilities(method, weight))
                winner = int(scene.predictions.probabilities(method, weight).argmax())
                assert chart._argmax == winner
                observed_winners[method].add(winner)
                assert chart.unrelated_label.get_fill_opacity() == pytest.approx(int(winner not in (3, 5)))
            expected = mixup_pixels(scene.predictions.cat_pixels, scene.predictions.dog_pixels, weight)
            for image in scene.input_view.images:
                np.testing.assert_array_equal(image.get_pixel_array()[:, :, :3], expected)

        monkeypatch.setattr(scene, "update_mobjects", check_shared_state)
        scene.construct()

    assert scene.time == pytest.approx(45, abs=0.5 / fps)
    assert scene.video_duration == 45
    assert track.duration < scene.video_duration
    assert scene._speech_words == [word for cue in track.cues for word in cue["words"]]
    assert checked_weights and any(not scene.predictions.is_measured(value) for value in checked_weights)
    assert 4 in observed_winners["erm"]
    assert observed_winners["mixup"] <= {3, 5}
    assert scene.ERM_HIGHLIGHT_WEIGHT == 0.43
    assert scene.predictions.probabilities("erm", scene.ERM_HIGHLIGHT_WEIGHT).argmax() == 4
    assert scene.unrelated_note.original_text == "Unrelated prediction: Deer"
    unrelated_events = [event for event in events
                        if ("FadeIn", scene.unrelated_note.text) in event["targets"]]
    assert len(unrelated_events) == 1
    assert unrelated_events[0]["start"] == pytest.approx(
        scene.phrase_time("even predicting a class"), abs=0.5 / fps)
    visible = set().union(*(event["visible"] for event in events))
    assert "No unrelated prediction observed for this pair." not in visible
    assert "Unrelated prediction: Deer" in visible
    assert "Cat/Dog throughout this path" in visible
    assert "Smoother transitions on this pair" in visible
    assert "Selected Cat–Dog pair; no dataset-wide conclusion" in visible
    assert any(text.startswith("PTV (L1), full path: ERM 3.8997") and "Mixup 2.4954" in text
               for text in visible)
    assert scene.prediction_source.original_text in visible
    assert scene.source_details.original_text in visible
    assert "Unrelated Class" in visible
    # Only the original handoff chrome and method labels survive the final cut.
    assert _visible_text(scene) == {
        "4.2   PREDICTION BEHAVIOR", "CIFAR-10 · Krizhevsky, 2009", "ERM", "Mixup",
    }
    assert scene.method_titles[0].get_center() == pytest.approx([-3.45, 2, 0])
    assert scene.method_titles[1].get_center() == pytest.approx([3.45, 2, 0])
    assert scene.original_source.get_center() == pytest.approx([0, -2.9, 0])
