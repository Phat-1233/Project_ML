"""Measured CSV provenance, chart precision and subtitle-safe Scene 10 layout."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import tempconfig
from mixup_visuals.experiment_results import (
    ARCHITECTURES, COMPARISON_PATH, DATASETS, METHODS,
    ExperimentalIntroduction, ReproductionBarChart, ResultSummary,
    compact_settings, load_experiment_results, result_source,
)
from mixup_visuals.theme import ERM, MIXUP


def source_rows():
    with COMPARISON_PATH.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_reproduction_matches_full_precision_csv_and_protocol():
    results = load_experiment_results()
    assert results.source_path == COMPARISON_PATH.resolve()
    assert results.sha256 == hashlib.sha256(COMPARISON_PATH.read_bytes()).hexdigest()
    assert len(results.records) == 8
    for row in source_rows():
        record = results.record(row["dataset"], row["model"], row["method"])
        assert record.mean_err == float(row["mean_err"])
        assert record.sample_std_err == float(row["sample_std_err"])
        assert record.count == 3
        assert record.seeds == (0, 1, 2)
        assert record.settings["epochs"] == 200
        assert record.settings["batch_size"] == 128
        assert record.settings["wd"] == .0001
        assert record.alpha == (1 if record.method == "mixup" else 0)
        assert not hasattr(record, "paper_err")
    for dataset in DATASETS:
        for model in ARCHITECTURES:
            assert results.record(dataset, model, "mixup").mean_err < results.record(dataset, model, "erm").mean_err


def test_paper_columns_cannot_affect_scene10_results(tmp_path):
    original = load_experiment_results()
    rows = source_rows()
    for row in rows:
        row["paper_err"] = "NOT A NUMBER"
        row["gap_to_paper"] = "NOT A NUMBER"
        row["paper_protocol"] = "unknown"
    path = tmp_path / "comparison.csv"
    write_rows(path, rows)
    assert load_experiment_results(path).records == original.records


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "seeds", "settings", "alpha", "sd"])
def test_changed_or_incomplete_protocol_is_reported(tmp_path, corruption):
    rows = source_rows()
    if corruption == "missing":
        rows.pop()
    elif corruption == "duplicate":
        rows.append(dict(rows[0]))
    elif corruption == "seeds":
        rows[0]["seeds"] = "[0, 1, 3]"
    elif corruption == "settings":
        settings = json.loads(rows[0]["settings"])
        settings["epochs"] = 300
        rows[0]["settings"] = json.dumps(settings)
    elif corruption == "alpha":
        rows[1]["alpha"] = "0.2"
    elif corruption == "sd":
        rows[0]["sample_std_err"] = "nan"
    path = tmp_path / "comparison.csv"
    write_rows(path, rows)
    with pytest.raises(ValueError):
        load_experiment_results(path)


def test_new_means_stay_data_driven_instead_of_being_forced_to_old_values(tmp_path):
    rows = source_rows()
    rows[0]["mean_err"] = "5.123456789123"
    path = tmp_path / "comparison.csv"
    write_rows(path, rows)
    assert load_experiment_results(path).record("CIFAR-10", ARCHITECTURES[0], "erm").mean_err == 5.123456789123


def test_bars_and_sd_use_full_precision_with_independent_zero_based_scales(tmp_path):
    results = load_experiment_results()
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        charts = [ReproductionBarChart(dataset, results) for dataset in DATASETS]
        for chart, maximum in zip(charts, (7, 30)):
            assert chart.axes.y_range[0] == 0
            assert chart.axes.y_range[1] == maximum
            for index, model in enumerate(ARCHITECTURES):
                for method, color in zip(METHODS, (ERM, MIXUP)):
                    record = results.record(chart.dataset, model, method)
                    bar, error, value = chart.bars[method][index], chart.error_bars[method][index], chart.values[method][index]
                    assert bar.get_bottom()[1] == pytest.approx(chart.axes.c2p(0, 0)[1])
                    assert bar.get_top()[1] == pytest.approx(chart.axes.c2p(0, record.mean_err)[1])
                    stem = error[0]
                    assert stem.get_start()[1] == pytest.approx(chart.axes.c2p(0, record.mean_err - record.sample_std_err)[1])
                    assert stem.get_end()[1] == pytest.approx(chart.axes.c2p(0, record.mean_err + record.sample_std_err)[1])
                    assert value.text == f"{record.mean_err:.2f}%"
                    assert value.get_bottom()[1] > error.get_top()[1]
                    assert bar.get_fill_color().to_hex().upper() == color
                    assert value.get_top()[1] < chart.y_label.get_bottom()[1]
            assert chart.architecture_labels.get_bottom()[1] > chart.note.get_top()[1]
            assert chart.note.get_bottom()[1] > result_source().get_top()[1]
            assert chart.all.get_bottom()[1] > -2.8
        for method in METHODS:
            for first, second in zip(charts[0].bars[method], charts[1].bars[method]):
                assert first.width == pytest.approx(second.width)
                assert first.get_x() == pytest.approx(second.get_x())
                assert first.get_bottom()[1] == pytest.approx(second.get_bottom()[1])


def test_summary_reuses_reproduction_values_and_layout_avoids_subtitles(tmp_path):
    results = load_experiment_results()
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        summary = ResultSummary(results)
        intro = ExperimentalIntroduction()
        for index, (dataset, model) in enumerate((dataset, model) for dataset in DATASETS for model in ARCHITECTURES):
            for method in METHODS:
                assert summary.values[method][index].text == f"{results.record(dataset, model, method).mean_err:.2f}%"
        for group in (summary.all, intro.all, compact_settings(), result_source()):
            assert group.get_left()[0] > -6.9
            assert group.get_right()[0] < 6.9
            assert group.get_bottom()[1] > -3.2
            assert group.get_top()[1] < 3.3
        assert summary.cards.get_bottom()[1] > summary.message.get_top()[1]
        assert summary.message.get_bottom()[1] > result_source().get_top()[1]
