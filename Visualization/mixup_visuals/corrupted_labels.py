"""Scene 12: reproduction-only endpoint data and shared-theme Manim visuals."""

import csv
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import re

from manim import (
    BOLD, DOWN, Group, LEFT, Line, Rectangle, RoundedRectangle, Text, ValueTracker, VGroup,
)

from mixup_visuals.components import image_card
from mixup_visuals.theme import (
    ERM, ERROR_COLOR, FONT, GRID_COLOR, HIGHLIGHT_COLOR, MIXUP, MUTED, label,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_CSV = ROOT.parent / "Source/results/exp 3.4/3.4/exp34_report.csv"
PACKAGED_REPORT_CSV = ROOT / "assets/results/scene12_corrupted_labels.csv"
SOURCE_TEXT = "Source: Our reproduction of Zhang et al. (ICLR 2018), Sec. 3.4"
IMAGE_SOURCE_TEXT = "CIFAR-10 · Krizhevsky, 2009"
TRAINING_TITLE = "Training error on corrupted labels"
TRAINING_CONTEXT = "Measured against assigned noisy labels"
TEST_TITLE = "Final test error"
TEST_CONTEXT = "Clean test data · Lower is better"
TAKEAWAY = "Memorization ≠ Generalization"
METHODS = ("ERM", "Mixup")
METRICS = ("Train corrupted", "Test last")


@dataclass(frozen=True)
class ReportedValue:
    mean: float
    reported_dispersion: float


@dataclass(frozen=True)
class CorruptedResult:
    method: str
    seeds: int
    alpha: int | None
    training: ReportedValue
    test: ReportedValue


def parse_reported_value(cell):
    """Strip the parenthesized reference before parsing reproduction numbers.

    The report doesn't define its ± statistic. Retain its value for provenance
    only; neither the scene nor the chart labels call it standard deviation.
    """
    reproduction = cell.split("(", 1)[0].strip()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)", reproduction)
    if match is None:
        raise ValueError(f"Expected reproduction mean ± reported dispersion: {reproduction!r}")
    mean, dispersion = map(float, match.groups())
    if not 0 <= mean <= 100 or not 0 <= dispersion <= 100:
        raise ValueError("Reported percentages must be in [0, 100]")
    return ReportedValue(mean, dispersion)


def load_corrupted_results(path=None):
    """Select exactly two 80% methods and two final metrics, fail on ambiguity."""
    if path is None:
        path = REPORT_CSV if REPORT_CSV.is_file() else PACKAGED_REPORT_CSV
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required Scene 12 reproduction CSV is missing: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"noise", "method", "n_seeds", *METRICS} <= set(reader.fieldnames or ()):
            raise ValueError("Scene 12 CSV is missing required reproduction columns")
        results = {}
        for row in reader:
            if row["noise"].strip() != "80%":
                continue
            raw_method = row["method"].strip()
            method = {"ERM": "ERM", "mixup (α=32)": "Mixup"}.get(raw_method)
            if method is None:
                continue
            if method in results:
                raise ValueError(f"Duplicate 80% reproduction method: {method}")
            seeds = int(row["n_seeds"])
            if seeds != 3:
                raise ValueError(f"Scene 12 requires three reported seeds, found {seeds}")
            results[method] = CorruptedResult(
                method, seeds, 32 if method == "Mixup" else None,
                parse_reported_value(row["Train corrupted"]),
                parse_reported_value(row["Test last"]),
            )
    if set(results) != set(METHODS):
        raise ValueError("Scene 12 requires exactly ERM and Mixup α=32 at 80% corruption")
    return {method: results[method] for method in METHODS}


def data_provenance(results, path=REPORT_CSV):
    source_root = ROOT.parent
    paths = [Path(path), Path(path).with_suffix(".xlsx"), Path(path).with_name("exp34_curves.png"),
             source_root / "Source/cifar/data.py", source_root / "Source/core/data_utils.py",
             source_root / "Source/README.md"]
    return {
        "source_files": {p.relative_to(source_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in paths},
        "selection": {"noise": "80%", "methods": ["ERM", "mixup (α=32)"],
                      "columns": list(METRICS), "n_seeds": 3},
        "results": {method: asdict(result) for method, result in results.items()},
        "reference_values": "Parenthesized paper values discarded before parsing; never plotted",
        "dispersion": "Reported ± statistic undefined; no SD label or error bars displayed",
        "protocol": {
            "dataset": "CIFAR-10 (task and shared implementation)",
            "architecture": "README recommends PreAct ResNet-18; run-specific config absent, unverified",
            "epochs": "Provided curves PNG spans 200 epochs; numeric logs and run config absent",
            "seed_ids_and_aggregation": "CSV n_seeds=3; seed IDs, per-run values and aggregation code absent",
            "train_corrupted": "Shared loader uses selected relabeling-mask subset and assigned noisy targets, not original targets or full training set",
            "test": "Shared loader leaves the official test labels unchanged",
            "random_relabeling": "Bernoulli selection at nominal rate 0.8; replacement uniform over all 10 classes, including original; expected changed-label fraction 0.72",
            "run_verification": "No exp34 logs, configs, masks or notebook supplied; shared-code semantics cannot prove exact exported-run protocol",
        },
        "illustration": "Ten training cards reuse six existing Cat/Dog assets; exactly eight wrong labels are schematic only, not measured identities or exact changed-label rate",
        "curves": "Inspected supplied PNG only; no epoch data digitized, fabricated, or inserted into video",
    }


def handoff_cards():
    """Match the actual Scene 11 end and final Scene 13 opening geometry."""
    cards = Group(image_card("cat"), image_card("dog"))
    for card, x in zip(cards, (-4.05, 4.05)):
        card.shift([x - card[0].get_x(), 0.7 - card[0].get_y(), 0])
    return cards


def training_grid():
    """A schematic 2×5 of existing training assets, with eight label-only targets."""
    cards, targets = Group(), {}
    for index in range(10):
        kind = "cat" if index % 2 == 0 else "dog"
        card = image_card(kind, (index // 2) % 3).scale(1.1)
        position = [-4.4 + (index % 5) * 2.2, 1.1 - (index // 5) * 1.85, 0]
        card.shift([position[0] - card[0].get_x(), position[1] - card[0].get_y(), 0])
        cards.add(card)
        if index < 8:
            targets[index] = label("Dog" if kind == "cat" else "Cat", 17 * 1.1, ERROR_COLOR)
            targets[index].move_to(card[2])
    return cards, targets


class HorizontalMetric:
    """A true 0–100% bar with a fixed local zero; no minimum visible width."""

    TRACK_WIDTH = 4.85

    def __init__(self, mean, center_x, y, color):
        self.mean = mean
        self.zero = [center_x - self.TRACK_WIDTH / 2, y, 0]
        self.track = Rectangle(width=self.TRACK_WIDTH, height=0.15,
                               fill_color=GRID_COLOR, fill_opacity=0.6, stroke_width=0)
        self.track.move_to([center_x, y, 0])
        self.bar = Rectangle(width=self.TRACK_WIDTH * mean / 100, height=0.15,
                             fill_color=color, fill_opacity=1, stroke_width=0)
        self.bar.move_to(self.zero, aligned_edge=LEFT)
        self.value = label(f"{mean:.2f}%", 24, color).move_to([center_x, y + 0.4, 0])
        self.ticks = VGroup(label("0%", 10, MUTED), label("100%", 10, MUTED))
        self.ticks[0].move_to([self.zero[0], y - 0.23, 0], aligned_edge=LEFT)
        self.ticks[1].move_to([self.zero[0] + self.TRACK_WIDTH, y - 0.23, 0],
                              aligned_edge=-LEFT)
        self.base = VGroup(self.track, self.ticks)
        self.result = VGroup(self.bar, self.value)


class MemorizationComparison:
    """Two equal method panels, two metrics; keep the same layout to conclude."""

    def __init__(self, results):
        self.settings = VGroup(
            label("CIFAR-10 · 80% label corruption · 3 seeds", 16, MUTED).move_to([0, 2.29, 0]),
            label("Mixup α = 32", 14, MIXUP).move_to([0, 1.97, 0]),
        )
        self.panels, self.method_names = VGroup(), VGroup()
        self.training, self.test, self.interpretations = {}, {}, {}
        self.training_titles, self.test_titles = VGroup(), VGroup()
        for method, x, color in (("ERM", -3.25, ERM), ("Mixup", 3.25, MIXUP)):
            panel = RoundedRectangle(width=6.1, height=4.25, corner_radius=0.12,
                                     stroke_color=GRID_COLOR, stroke_width=1.1)
            panel.move_to([x, -0.28, 0])
            self.panels.add(panel)
            self.method_names.add(label(method, 22, color).move_to([x, 1.59, 0]))
            self.training_titles.add(VGroup(
                label(TRAINING_TITLE, 15).move_to([x, 1.12, 0]),
                label(TRAINING_CONTEXT, 12, MUTED).move_to([x, 0.79, 0]),
            ))
            self.test_titles.add(VGroup(
                label(TEST_TITLE, 17).move_to([x, -0.95, 0]),
                label(TEST_CONTEXT, 12, MUTED).move_to([x, -1.28, 0]),
            ))
            self.training[method] = HorizontalMetric(results[method].training.mean, x, 0.04, color)
            self.test[method] = HorizontalMetric(results[method].test.mean, x, -1.97, color)
            self.interpretations[method] = label(
                "Fits most incorrect labels" if method == "ERM" else "Fits fewer incorrect labels",
                14, color).move_to([x, -0.49, 0])
        self.base = VGroup(self.settings, self.panels, self.method_names)
        self.training_base = VGroup(self.training_titles, *(metric.base for metric in self.training.values()))
        self.test_base = VGroup(self.test_titles, *(metric.base for metric in self.test.values()))
        self.takeaway = label(TAKEAWAY, 22, HIGHLIGHT_COLOR).move_to([0, -2.71, 0])
        self.source = label(SOURCE_TEXT, 12, MUTED).move_to([0, -3.05, 0])
        self.all = VGroup(self.base, self.training_base, self.test_base,
                          *(metric.result for metric in (*self.training.values(), *self.test.values())),
                          *self.interpretations.values(), self.takeaway, self.source)


class CountedTestError:
    """One shared-scale bar and a stable glyph family for the animated percent.

    Prebuild the ten possible digits at each fixed position. Changing only
    opacity keeps the decimal/percent anchored and Cairo's family snapshot
    intact throughout a count-up, including the 9.99 -> 10.00 transition.
    """

    TRACK_WIDTH = 4.4
    BAR_HEIGHT = 0.17

    def __init__(self, method, mean, center_x, color):
        self.mean = mean
        self.tracker = ValueTracker(0)
        self.method_name = label(method, 22, color).move_to([center_x, 0.91, 0])
        template = Text("00.00%", font=FONT, font_size=40, weight=BOLD,
                        disable_ligatures=True).move_to([center_x, 0.2, 0])
        self.digit_slots = []
        for index in (0, 1, 3, 4):
            slot = VGroup(*(Text(str(digit), font=FONT, font_size=40, weight=BOLD,
                                color=color).move_to(template[index]).align_to(template[index], DOWN)
                            for digit in range(10)))
            self.digit_slots.append(slot)
        self.value = VGroup(*self.digit_slots, template[2].set_color(color),
                            template[5].set_color(color))
        self.track = Rectangle(width=self.TRACK_WIDTH, height=self.BAR_HEIGHT,
                               fill_color=GRID_COLOR, fill_opacity=0.65, stroke_width=0)
        self.track.move_to([center_x, -0.55, 0])
        self.zero = self.track.get_left().copy()
        self.bar = Rectangle(width=self.TRACK_WIDTH, height=self.BAR_HEIGHT,
                             fill_color=color, fill_opacity=1, stroke_width=0)
        self.ticks = VGroup(label("0%", 11, MUTED), label("100%", 11, MUTED))
        self.ticks[0].move_to([self.zero[0], -0.86, 0], aligned_edge=LEFT)
        self.ticks[1].move_to([self.zero[0] + self.TRACK_WIDTH, -0.86, 0], aligned_edge=-LEFT)
        self.value.add_updater(lambda _: self._update_digits())
        self.bar.add_updater(lambda _: self._update_bar())
        self.value.update(0)
        self.bar.update(0)
        self.all = VGroup(self.method_name, self.value, self.track, self.bar, self.ticks)

    def _update_digits(self):
        display = f"{self.tracker.get_value():05.2f}".replace(".", "")
        for index, (slot, digit) in enumerate(zip(self.digit_slots, display, strict=True)):
            slot.set_opacity(0)
            if index != 0 or digit != "0":
                slot[int(digit)].set_opacity(1)

    def _update_bar(self):
        x, y, _ = self.zero
        width = self.TRACK_WIDTH * self.tracker.get_value() / 100
        half = self.BAR_HEIGHT / 2
        self.bar.set_points_as_corners([
            [x, y - half, 0], [x + width, y - half, 0],
            [x + width, y + half, 0], [x, y + half, 0], [x, y - half, 0],
        ])

    def finish(self):
        """Freeze the exact endpoint before the static reading hold/handoff."""
        self.tracker.set_value(self.mean)
        self.value.update(0).clear_updaters()
        self.bar.update(0).clear_updaters()


class MemorizationResultHighlight:
    """A closing result card, using only the already reported final-test means."""

    TITLE_Y = 2.53
    TITLE_SIZE = 32

    def __init__(self, results):
        erm, mixup = results["ERM"].test.mean, results["Mixup"].test.mean
        if not 0 <= mixup <= erm or erm == 0:
            raise ValueError("The highlighted relative test-error reduction requires 0 <= Mixup <= ERM, ERM > 0")
        self.relative_reduction = (erm - mixup) / erm * 100
        self.section = label("MEMORIZATION OF CORRUPTED LABELS", 14, MUTED).move_to([0, 3.29, 0])
        self.title = Text(TAKEAWAY, font=FONT, font_size=self.TITLE_SIZE, weight=BOLD,
                          t2c={"≠": MIXUP}, disable_ligatures=True).move_to([0, self.TITLE_Y, 0])
        self.memorization = self.title[:len("Memorization")]
        symbol_index = TAKEAWAY.index("≠")
        self.not_equal = self.title[symbol_index:symbol_index + 1]
        self.generalization = self.title[TAKEAWAY.index("Generalization"):]
        self.divider = Line([-5.9, 1.98, 0], [5.9, 1.98, 0],
                            stroke_color=MUTED, stroke_opacity=0.3, stroke_width=1)
        self.panel = RoundedRectangle(width=11.8, height=4.65, corner_radius=0.14,
                                      stroke_color=GRID_COLOR, stroke_width=1)
        self.panel.move_to([0, -0.48, 0])
        self.metric_title = label("Final Test Error", 22).move_to([0, 1.5, 0])
        self.columns = {
            method: CountedTestError(method, results[method].test.mean, x, color)
            for method, x, color in (("ERM", -3.0, ERM), ("Mixup", 3.0, MIXUP))
        }
        self.reduction = Text(f"−{self.relative_reduction:.1f}%", font=FONT, font_size=52,
                              weight=BOLD, color=MIXUP).move_to([0, -1.58, 0])
        self.explanation = label("Relative reduction in test error", 17).move_to([0, -2.2, 0])
        self.context = label(
            f"CIFAR-10 · 80% label corruption · {results['Mixup'].seeds} seeds · α = {results['Mixup'].alpha}",
            14, MUTED).move_to([0, -2.64, 0])
        self.source = label(SOURCE_TEXT, 11, MUTED).move_to([0, -3.02, 0])
        self.base = VGroup(self.section, self.divider, self.panel, self.metric_title, self.source)
        self.all = VGroup(self.base, self.title, *(column.all for column in self.columns.values()),
                          self.reduction, self.explanation, self.context)
