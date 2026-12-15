"""Scene 10: measured reproduction results and native Manim chart geometry.

Only the reproduction columns are loaded. Paper comparison columns in the
source CSV never enter the records used by any visual.
"""

from dataclasses import dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
from manim import (
    Axes, DOWN, Group, ImageMobject, Line, Rectangle,
    RESAMPLING_ALGORITHMS, RIGHT, RoundedRectangle, VGroup,
)

from mixup_visuals.theme import (
    FOREGROUND, ERM, GRID_COLOR, HIGHLIGHT_COLOR, MIXUP, MUTED, PANEL, label,
)
from mixup_visuals.canonical_pair import canonical_image_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPARISON_PATH = PROJECT_ROOT / "Source/results/exp 3.2/3.2/comparison.csv"
ASSETS = Path(__file__).resolve().parents[1] / "assets"
PACKAGED_COMPARISON_PATH = ASSETS / "results/scene10_comparison.csv"
DATASETS = ("CIFAR-10", "CIFAR-100")
ARCHITECTURES = ("PreAct ResNet-18", "WideResNet-28-10")
METHODS = ("erm", "mixup")
DATASET_IDS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100"}
MODEL_IDS = {"preact_resnet18": "PreAct ResNet-18",
             "wideresnet28_10": "WideResNet-28-10"}
SOURCE_TEXT = "Source: Our reproduction of Zhang et al. (ICLR 2018), Sec. 3.2"


@dataclass(frozen=True)
class ResultRecord:
    dataset: str
    model: str
    method: str
    mean_err: float
    sample_std_err: float
    count: int
    seeds: tuple[int, ...]
    settings: Mapping
    alpha: float


@dataclass(frozen=True)
class ExperimentResults:
    records: tuple[ResultRecord, ...]
    source_path: Path
    sha256: str

    def record(self, dataset: str, model: str, method: str) -> ResultRecord:
        dataset = DATASET_IDS.get(dataset, dataset)
        model = MODEL_IDS.get(model, model)
        key = (dataset, model, method.casefold())
        for record in self.records:
            if (record.dataset, record.model, record.method) == key:
                return record
        raise KeyError(f"Missing experimental result: {key}")


def load_experiment_results(path=None) -> ExperimentResults:
    """Read full precision means/SDs and verify the narrated protocol.

    Fail visibly if a future export changes the experimental protocol instead
    of silently retaining labels for a different experiment. Numeric results
    themselves stay data driven and are never forced to the previous values.
    """
    if path is None:
        path = COMPARISON_PATH if COMPARISON_PATH.is_file() else PACKAGED_COMPARISON_PATH
    path = Path(path).resolve()
    required = {"dataset", "model", "method", "mean_err", "sample_std_err",
                "count", "seeds", "settings", "alpha", "metric"}
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing result/provenance columns in {path}")
        for row in reader:
            if row["dataset"] not in DATASET_IDS or row["model"] not in MODEL_IDS:
                raise ValueError(f"Unexpected Scene 10 dataset/model in {path}")
            dataset, model = DATASET_IDS[row["dataset"]], MODEL_IDS[row["model"]]
            method = row["method"].casefold()
            if method not in METHODS:
                raise ValueError(f"Unexpected experimental method: {row['method']}")
            key = dataset, model, method
            if key in records:
                raise ValueError(f"Duplicate experimental result: {key}")
            mean, sd = float(row["mean_err"]), float(row["sample_std_err"])
            count = int(row["count"])
            seeds = tuple(json.loads(row["seeds"]))
            settings = json.loads(row["settings"])
            alpha = float(row["alpha"])
            if not (math.isfinite(mean) and math.isfinite(sd) and 0 <= mean <= 100
                    and 0 <= sd <= mean):
                raise ValueError(f"Invalid mean/SD: {key}")
            if row["metric"] != "best_err" or count != 3 or seeds != (0, 1, 2):
                raise ValueError(f"Scene 10 requires mean best test error across seeds 0, 1, 2: {key}")
            expected = {"epochs": 200, "batch_size": 128, "wd": 0.0001}
            if not all(settings.get(name) == value for name, value in expected.items()):
                raise ValueError(f"Experimental settings changed; update Scene 10 narration/labels: {key}")
            if alpha != (1.0 if method == "mixup" else 0.0):
                raise ValueError(f"Experimental alpha changed; update Scene 10: {key}")
            records[key] = ResultRecord(dataset, model, method, mean, sd, count, seeds,
                                        MappingProxyType(settings), alpha)
    ordered = []
    for dataset in DATASETS:
        for model in ARCHITECTURES:
            pair = []
            for method in METHODS:
                key = dataset, model, method
                if key not in records:
                    raise ValueError(f"Missing experimental result: {key}")
                pair.append(records[key])
            if pair[0].settings != pair[1].settings:
                raise ValueError(f"ERM/Mixup settings differ: {dataset}, {model}")
            ordered.extend(pair)
    return ExperimentResults(tuple(ordered), path, hashlib.sha256(path.read_bytes()).hexdigest())


def result_source():
    return label(SOURCE_TEXT, 15, MUTED).move_to([0, -2.95, 0])


def compact_settings():
    return label("200 epochs · 3 random seeds · Mixup α = 1", 18, MUTED).move_to([-1.55, 2.40, 0])


class ExperimentalIntroduction:
    """Existing CIFAR image assets, architecture names and three setup beats."""

    def __init__(self):
        self.datasets = Group()
        image_files = (
            (canonical_image_path("cat"), canonical_image_path("dog")),
            ("cifar100/train_orange_27735.png", "cifar100/train_spider_7758.png"),
        )
        for dataset, center_x, files in zip(DATASETS, (-2.85, 2.85), image_files):
            name = label(dataset, 28).move_to([center_x, 1.8, 0])
            pictures = Group()
            for offset, filename in zip((-.64, .64), files):
                frame = RoundedRectangle(width=1.12, height=1.12, corner_radius=.06,
                                         stroke_color=GRID_COLOR, stroke_width=1.3,
                                         fill_color=PANEL, fill_opacity=1)
                frame.move_to([center_x + offset, .72, 0])
                image = ImageMobject(ASSETS / filename)
                image.height = 1.04
                image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
                image.move_to(frame)
                pictures.add(Group(frame, image))
            self.datasets.add(Group(name, pictures))
        self.architectures = VGroup(*[
            label(name, 25).move_to([x, -.55, 0])
            for name, x in zip(ARCHITECTURES, (-2.85, 2.85))
        ])
        self.settings = VGroup(*[
            label(text, 22, MUTED).move_to([x, -1.62, 0])
            for text, x in (("200 epochs", -3.3), ("3 random seeds", 0), ("Mixup α = 1", 3.3))
        ])
        self.image_source = label(
            "CIFAR-10 / CIFAR-100 · Krizhevsky et al. · Dataset samples", 15, MUTED,
        ).move_to([0, -2.95, 0])
        self.all = Group(self.datasets, self.architectures, self.settings, self.image_source)


class ReproductionBarChart:
    """One dataset, two architectures, exact mean heights and ±1 sample SD."""

    def __init__(self, dataset, results=None):
        if dataset not in DATASETS:
            raise ValueError(f"Unknown dataset: {dataset}")
        self.dataset = dataset
        self.results = results if results is not None else load_experiment_results()
        self.maximum, step = (7, 1) if dataset == "CIFAR-10" else (30, 5)
        self.title = label(dataset, 31).move_to([0, 2.98, 0])
        self.axes = Axes(
            x_range=(0, 10.5, 1), y_range=(0, self.maximum, step),
            x_length=10.5, y_length=3.15, tips=False,
            axis_config={"include_ticks": False, "stroke_color": MUTED, "stroke_width": 1.2},
        )
        self.axes.shift(np.array([-5.1, -1.60, 0]) - self.axes.c2p(0, 0))
        self.grid = VGroup(*[
            Line(self.axes.c2p(0, value), self.axes.c2p(10.5, value),
                 color=GRID_COLOR, stroke_width=.7, stroke_opacity=.65)
            for value in range(step, self.maximum + 1, step)
        ]).set_z_index(-1)
        self.ticks = VGroup(*[
            label(str(value), 17, MUTED).move_to(self.axes.c2p(0, value) + [-.35, 0, 0])
            for value in range(0, self.maximum + 1, step)
        ])
        self.y_label = label("Mean best test error (%)", 20).move_to([-3.45, 1.96, 0])
        self.lower_is_better = label("Lower is better", 18, MUTED).move_to([4.25, 1.96, 0])
        self.note = label("Mean ± SD across 3 seeds", 17, MUTED).move_to([0, -2.60, 0])
        self.architecture_labels = VGroup()
        self.bars = {method: VGroup() for method in METHODS}
        self.values = {method: VGroup() for method in METHODS}
        self.error_bars = {method: VGroup() for method in METHODS}
        self.groups = []
        self.bar_width = .82
        for model, center in zip(ARCHITECTURES, (2.65, 7.85)):
            architecture = label(model.replace("PreAct ResNet-18", "PreAct\nResNet-18")
                                 .replace("WideResNet-28-10", "WideResNet\n28-10"), 21)
            architecture.move_to(self.axes.c2p(center, 0) + [0, -.48, 0])
            self.architecture_labels.add(architecture)
            group = VGroup()
            for method, offset, color in zip(METHODS, (-.53, .53), (ERM, MIXUP)):
                record = self.results.record(dataset, model, method)
                if record.mean_err + record.sample_std_err >= self.maximum:
                    raise ValueError(f"Updated result exceeds chart range: {dataset}, {model}, {method}")
                x = center + offset
                bottom = self.axes.c2p(x, 0)
                top = self.axes.c2p(x, record.mean_err)
                bar = Rectangle(width=self.bar_width, height=top[1] - bottom[1],
                                fill_color=color, fill_opacity=.90,
                                stroke_color=color, stroke_width=.8)
                bar.move_to((bottom + top) / 2)
                low = self.axes.c2p(x, record.mean_err - record.sample_std_err)
                high = self.axes.c2p(x, record.mean_err + record.sample_std_err)
                whisker = VGroup(
                    Line(low, high, color=FOREGROUND, stroke_width=1.3),
                    *[Line(point + [-.105, 0, 0], point + [.105, 0, 0],
                           color=FOREGROUND, stroke_width=1.3) for point in (low, high)],
                ).set_z_index(3)
                value = label(f"{record.mean_err:.2f}%", 23, color)
                value.next_to(whisker, np.array([0, 1, 0]), buff=.10).set_z_index(4)
                self.bars[method].add(bar)
                self.error_bars[method].add(whisker)
                self.values[method].add(value)
                group.add(bar, whisker, value)
            self.groups.append(group)
        self.base = VGroup(self.grid, self.axes, self.ticks, self.y_label,
                           self.lower_is_better, self.architecture_labels, self.note)
        self.marks = VGroup(*self.bars.values(), *self.error_bars.values(), *self.values.values())
        self.all = VGroup(self.base, self.marks)


class ResultSummary:
    """Reprise the four comparisons already shown, arranged by dataset row."""

    def __init__(self, results=None):
        self.results = results if results is not None else load_experiment_results()
        self.cards = VGroup()
        self.values = {method: VGroup() for method in METHODS}
        for dataset, y in zip(DATASETS, (.95, -.78)):
            for model, x in zip(ARCHITECTURES, (-3.05, 3.05)):
                border = RoundedRectangle(width=5.65, height=1.45, corner_radius=.09,
                                          stroke_color=GRID_COLOR, stroke_width=1.2,
                                          fill_color=PANEL, fill_opacity=1).move_to([x, y, 0])
                dataset_label = label(dataset, 18, MUTED).move_to([x, y + .46, 0])
                architecture = label(model, 22).move_to([x, y + .09, 0])
                before, after = [label(f"{self.results.record(dataset, model, method).mean_err:.2f}%",
                                       29, color) for method, color in zip(METHODS, (ERM, MIXUP))]
                arrow = label("→", 28, MUTED)
                pair = VGroup(before, arrow, after).arrange(RIGHT, buff=.22).move_to([x, y - .39, 0])
                self.values["erm"].add(before)
                self.values["mixup"].add(after)
                self.cards.add(VGroup(border, dataset_label, architecture, pair))
        self.message = label("Lower test error in all four settings", 28, HIGHLIGHT_COLOR).move_to([0, -2.20, 0])
        self.all = VGroup(self.cards, self.message)
