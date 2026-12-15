"""Check toy panels separately from Scene 09's measured CIFAR-10 error chart."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig

from mixup_visuals.erm_models import (
    TRAINING_CLASSES as ERM_TRAINING_CLASSES,
    TRAINING_POINTS as ERM_TRAINING_POINTS,
)
from mixup_visuals.generalization_models import (
    MODEL_KINDS, TEST_CLASSES, TEST_POINTS, TRAINING_CLASSES, TRAINING_POINTS,
    boundary_x, error_mask, error_rate, generalization_gap, predict_classes,
)
from mixup_visuals.generalization_visuals import GeneralizationErrorChart, ToyDecisionPanel
from mixup_visuals.generalization_results import RESULTS_PATH, load_generalization_results
from mixup_visuals.theme import ERM, MIXUP




def test_the_comparison_reuses_one_fixed_training_and_test_dataset():
    assert TRAINING_POINTS is ERM_TRAINING_POINTS
    assert TRAINING_CLASSES is ERM_TRAINING_CLASSES
    assert TRAINING_POINTS.shape == (14, 2)
    assert TEST_POINTS.shape == (12, 2)
    assert TEST_CLASSES.shape == (12,)
    assert set(TEST_CLASSES) == {0, 1}
    for values in (TRAINING_POINTS, TRAINING_CLASSES, TEST_POINTS, TEST_CLASSES):
        assert not values.flags.writeable
        assert np.all(np.isfinite(values))


@pytest.mark.parametrize("kind,test_errors", [("erm", 3), ("mixup", 1)])
def test_toy_error_rates_match_the_classifications_of_the_visible_samples(kind, test_errors):
    training_errors = predict_classes(kind, TRAINING_POINTS) != TRAINING_CLASSES
    held_out_errors = predict_classes(kind, TEST_POINTS) != TEST_CLASSES

    np.testing.assert_array_equal(error_mask(kind, "train"), training_errors)
    np.testing.assert_array_equal(error_mask(kind, "test"), held_out_errors)
    assert training_errors.sum() == 0
    assert held_out_errors.sum() == test_errors
    assert error_rate(kind, "train") == 0
    assert error_rate(kind, "test") == pytest.approx(test_errors / 12)
    assert generalization_gap(kind) == pytest.approx(test_errors / 12)


def test_the_illustrated_smaller_gap_also_has_lower_test_error():
    assert error_rate("mixup", "test") < error_rate("erm", "test")
    assert generalization_gap("mixup") < generalization_gap("erm")
    assert error_rate("mixup", "test") == pytest.approx(1 / 12)
    assert error_rate("erm", "test") == pytest.approx(0.25)


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_the_boundary_and_predictions_share_the_cat_left_dog_right_convention(kind):
    vertical = np.linspace(-1.8, 1.8, 23)
    boundary = boundary_x(kind, vertical)
    cat_side = np.column_stack((boundary - 0.05, vertical))
    dog_side = np.column_stack((boundary + 0.05, vertical))

    np.testing.assert_array_equal(predict_classes(kind, cat_side), np.zeros(23, dtype=int))
    np.testing.assert_array_equal(predict_classes(kind, dog_side), np.ones(23, dtype=int))


def test_the_underfit_boundary_misses_three_of_the_same_training_samples():
    mistakes = predict_classes("underfit", TRAINING_POINTS) != TRAINING_CLASSES

    assert mistakes.sum() == 3
    np.testing.assert_array_equal(error_mask("underfit", "train"), mistakes)
    assert error_rate("underfit", "train") == pytest.approx(3 / 14)


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_plot_samples_and_mistake_crosses_match_the_shared_dataset_and_classifier(kind, tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        panel = ToyDecisionPanel(kind, center_x=-3.45)
        panel.all.scale(0.85).move_to([0.8, -0.1, 0])

        for split, values, markers, crosses in (
            ("train", TRAINING_POINTS, panel.training_points, panel.training_errors),
            ("test", TEST_POINTS, panel.test_points, panel.test_errors),
        ):
            assert len(markers) == len(values)
            for marker, value in zip(markers, values):
                np.testing.assert_allclose(marker.get_center(), panel.axes.c2p(*value), atol=1e-7)
                if split == "train":
                    assert marker.get_fill_opacity() > 0
                else:
                    assert marker.get_fill_opacity() == 0

            expected_errors = np.flatnonzero(error_mask(kind, split))
            assert len(crosses) == len(expected_errors)
            marked_indices = [
                int(np.argmin([np.linalg.norm(cross.get_center() - marker.get_center())
                               for marker in markers]))
                for cross in crosses
            ]
            np.testing.assert_array_equal(sorted(marked_indices), expected_errors)
        assert panel.boundary.get_fill_opacity() == 0


def test_both_plots_keep_the_same_axes_and_data_limits(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        erm = ToyDecisionPanel("erm", center_x=-3.45)
        mixup = ToyDecisionPanel("mixup", center_x=3.45)

        np.testing.assert_array_equal(erm.axes.x_range, mixup.axes.x_range)
        np.testing.assert_array_equal(erm.axes.y_range, mixup.axes.y_range)
        assert erm.axes.x_length == mixup.axes.x_length
        assert erm.axes.y_length == mixup.axes.y_length


def test_error_bar_heights_equal_full_precision_inference_errors_including_tiny_mixup_train_error(tmp_path):
    results = load_generalization_results()
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        chart = GeneralizationErrorChart(results)
        chart.all.scale(0.8).move_to([0.4, 0.3, 0])

        baseline = chart.axes.c2p(0, 0)[1]
        for kind in ("erm", "mixup"):
            for split in ("train", "test"):
                bar = chart.bars[kind][split]
                x = chart.bar_positions[kind][split]
                percentage = results.record(kind).error(split)
                assert bar.get_x() == pytest.approx(chart.axes.c2p(x, 0)[0])
                assert bar.get_bottom()[1] == pytest.approx(baseline)
                assert bar.get_top()[1] == pytest.approx(chart.axes.c2p(x, percentage)[1])
        assert chart.bars["erm"]["train"].height == pytest.approx(0, abs=1e-12)
        assert chart.bars["mixup"]["train"].height > 0
        assert chart.bars["mixup"]["train"].height < chart.bars["mixup"]["test"].height / 100


def test_packaged_measurements_match_original_kaggle_export_and_final_checkpoint_protocol():
    results = load_generalization_results()
    assert results.source_path == RESULTS_PATH.resolve()
    source = ROOT.parent / "Source/results/scene09_generalization/generalization_gap.json"
    if source.is_file():
        assert RESULTS_PATH.read_bytes() == source.read_bytes()
    assert results.sha256 == hashlib.sha256(RESULTS_PATH.read_bytes()).hexdigest()
    assert len(results.records) == 2
    erm, mixup = (results.record(kind) for kind in ("erm", "mixup"))
    assert (erm.train_correct, erm.test_correct) == (50_000, 9443)
    assert (mixup.train_correct, mixup.test_correct) == (49_988, 9585)
    assert erm.train_err == 0
    assert mixup.train_err == pytest.approx(0.024)
    assert erm.test_err == pytest.approx(5.57)
    assert mixup.test_err == pytest.approx(4.15)
    assert erm.generalization_gap == pytest.approx(5.57)
    assert mixup.generalization_gap == pytest.approx(4.126)
    for record in results.records:
        assert record.epoch == 200 and record.seed == 0 and record.checkpoint_type == "final"
        assert record.train_samples == 50_000 and record.test_samples == 10_000
        assert record.generalization_gap == record.test_err - record.train_err


@pytest.mark.parametrize("corruption", ["checksum", "units", "count", "gap", "seed", "best", "duplicate", "history"])
def test_measured_chart_rejects_corrupt_or_incompatible_inference_exports(tmp_path, corruption):
    payload = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    provenance = json.loads(RESULTS_PATH.with_name("provenance.json").read_text(encoding="utf-8"))
    if corruption == "units":
        payload["units"]["accuracy_and_error"] = "fraction"
    elif corruption == "count":
        payload["results"][1]["train_correct"] -= 1
    elif corruption == "gap":
        payload["results"][1]["generalization_gap"] = 4.15
    elif corruption == "seed":
        payload["results"][1]["seed"] = 1
    elif corruption == "best":
        payload["results"][0]["checkpoint_type"] = "best"
    elif corruption == "duplicate":
        payload["results"][1] = dict(payload["results"][0])
    elif corruption == "history":
        provenance["checkpoints"]["mixup"]["verification"]["history"]["status"] = "mismatch"
    target = tmp_path / "generalization_gap.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    provenance["results"] = payload["results"]
    if corruption != "checksum":
        provenance["artifact_sha256"][target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_name("provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    with pytest.raises(ValueError):
        load_generalization_results(target)


def test_measured_chart_labels_brackets_and_layout_keep_units_and_single_seed_context(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        chart = GeneralizationErrorChart(height=2.3)
        assert chart.axes.y_range[0] == 0
        assert chart.axes.y_range[1] == 6
        assert [value.text for value in chart.values] == ["0.000%", "5.570%", "0.024%", "4.150%"]
        # Manim's Text.text omits whitespace while its geometry retains spacing.
        assert [count.text for count in chart.counts] == [
            "0/50,000errors", "557/10,000errors", "12/50,000errors", "415/10,000errors",
        ]
        assert [gap[1].text for gap in chart.gaps] == [
            "GeneralizationGap:5.570pp", "GeneralizationGap:4.126pp",
        ]
        for index, kind in enumerate(("erm", "mixup")):
            record = chart.results.record(kind)
            bracket = chart.gaps[index][0][0]
            assert bracket.get_start()[1] == pytest.approx(chart.axes.c2p(0, record.train_err)[1])
            assert bracket.get_end()[1] == pytest.approx(chart.axes.c2p(0, record.test_err)[1])
            for split in ("train", "test"):
                assert chart.bars[kind][split].get_fill_color().to_hex().upper() == {"erm": ERM, "mixup": MIXUP}[kind]
        assert "seed0" in chart.settings.text and "epoch200" in chart.settings.text
        assert "finalcheckpoint" in chart.settings.text and "oneseedonly" in chart.note.text
        assert chart.all.get_left()[0] > -6.9 and chart.all.get_right()[0] < 6.9
        assert chart.all.get_bottom()[1] > -3.2 and chart.all.get_top()[1] < 2.15
        for first, second in zip(chart.split_labels[::2], chart.split_labels[1::2]):
            assert first.get_right()[0] < second.get_left()[0]
        assert chart.counts.get_bottom()[1] > chart.gaps[0][1].get_top()[1]
        assert chart.gaps[0][1].get_bottom()[1] > chart.note.get_top()[1]



def test_scene09_is_available_through_the_shared_render_command():
    from render import SCENES
    from scene09_generalization import Scene09Generalization

    assert SCENES[9] == (Scene09Generalization, "scene09_generalization")
