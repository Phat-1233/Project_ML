"""Verified paper-vector data and Manim charts; no checkpoint/ML dependency."""
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from manim import (Axes, DashedLine, DecimalNumber, Dot, DoubleArrow, LEFT, Line,
                   MathTex, Polygon, RIGHT, ValueTracker, VGroup, VMobject)

from mixup_visuals.theme import ERM, FOREGROUND, GRID_COLOR, MIXUP_COLOR, MUTED, label

ASSET_ROOT = Path(__file__).resolve().parents[1] / "assets/results/figure2_paper"
SOURCE_TEXT = "Zhang et al., ICLR 2018, Fig. 2"
APPROXIMATION_TEXT = "Approx. digitized from Fig. 2"
# Scene 11 follows the semantic Mixup color without changing the shared theme.
EVIDENCE_MIXUP = MIXUP_COLOR
EVIDENCE_HIGHLIGHT = "#F3CD79"
MIDPOINT = 0.5


@dataclass(frozen=True)
class VectorPoint:
    weight: float
    value: float
    pdf_x: float
    pdf_y: float


def load_figure2_data(directory=ASSET_ROOT):
    """Fail closed on missing, altered, incomplete or geometrically wrong data."""
    directory = Path(directory)
    csv_path, metadata_path = directory / "figure2_curves.csv", directory / "metadata.json"
    if not csv_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Missing Figure 2 vector data in {directory}. Run Visualization/tools/extract_figure2.py.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if (metadata["source_type"] != "approximate_digitization_of_published_pdf_vector_graphics"
            or metadata["raw_data"] or metadata["team_reproduction"] or metadata["smoothing"]):
        raise ValueError("Scene11 requires explicitly approximate, unsmoothed paper vector data")
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != metadata["csv_sha256"]:
        raise ValueError("Figure 2 CSV checksum mismatch")
    series = {(metric, method): [] for metric in ("miss_rate_pct", "grad_norm") for method in ("erm", "mixup")}
    with csv_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["metric"], row["method"]
            if key not in series or int(row["point_index"]) != len(series[key]):
                raise ValueError("Unexpected or unordered Figure 2 vector point")
            point = VectorPoint(*(float(row[name]) for name in ("lambda", "value", "pdf_x", "pdf_y")))
            if not all(math.isfinite(value) for value in vars(point).values()):
                raise ValueError("Nonfinite Figure 2 vector coordinate")
            panel = metadata["panels"][key[0]]
            expected_x = panel["x_axis"]["slope"] * point.pdf_x + panel["x_axis"]["intercept"]
            expected_y = panel["y_axis"]["slope"] * point.pdf_y + panel["y_axis"]["intercept"]
            if (abs(point.weight-expected_x) > 1e-12 or abs(point.value-expected_y) > 1e-12
                    or abs(point.weight-len(series[key])/20) > 1e-6
                    or not 0 <= point.value <= panel["y_domain"][1]):
                raise ValueError("Figure 2 vector point disagrees with PDF calibration")
            series[key].append(point)
    if any(len(points) != 21 for points in series.values()):
        raise ValueError("Exactly 21 original points per Figure 2 curve are required")
    return {key: tuple(points) for key, points in series.items()}, metadata


def curve_value(series, metric, method, weight):
    """Interpolate the published straight segments, without fitting a curve."""
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Figure 2 lambda must be finite and between zero and one")
    points = series[(metric, method)]
    return float(np.interp(weight, [p.weight for p in points], [p.value for p in points]))


@dataclass(frozen=True)
class MidpointComparison:
    erm: float
    mixup: float

    @property
    def absolute_reduction(self):
        return self.erm - self.mixup

    @property
    def relative_reduction_pct(self):
        return 100 * self.absolute_reduction / self.erm


def midpoint_comparison(series, metric):
    return MidpointComparison(*(curve_value(series, metric, method, MIDPOINT)
                                for method in ("erm", "mixup")))


def evidence_narration(series):
    """The scene script's numbers use exactly the same rounding as its charts."""
    miss = midpoint_comparison(series, "miss_rate_pct")
    gradient = midpoint_comparison(series, "grad_norm")
    return "\n\n".join((
        "On CIFAR-10, these experiments compare ERM and Mixup between training samples.",
        "At lambda equals 0.5, predictions outside the two source classes are "
        f"approximately {miss.relative_reduction_pct:.0f} percent less frequent.",
        "The loss gradient norm also decreases by "
        f"approximately {gradient.relative_reduction_pct:.0f} percent.",
        "Together, these results support more stable behavior between training samples.",
    ))


class PaperEvidencePanel:
    """Original polylines plus a data-driven probe and midpoint comparison.

    All data positions go through the axes. ``compact_target`` reflows labels
    at their original font sizes and keeps the y scale/height unchanged.
    Stop the probe before the Transform, then resume it on the transformed axes.
    """

    def __init__(self, metric, center_x, series, metadata, *, x_length=5.35, show_detail=True):
        self.metric, self.series, self.metadata = metric, series, metadata
        self.show_detail = show_detail
        self.maximum = maximum = metadata["panels"][metric]["y_domain"][1]
        self.stats = midpoint_comparison(series, metric)
        self.weight = ValueTracker(0)
        self.axes = Axes(
            x_range=[0, 1, 0.25], y_range=[0, maximum, maximum/5],
            x_length=x_length, y_length=2.5, tips=False,
            axis_config={"color": GRID_COLOR, "stroke_width": 1.3,
                         "include_numbers": True, "font_size": 14,
                         "numbers_to_exclude": []},
            x_axis_config={"decimal_number_config": {"num_decimal_places": 2}},
            y_axis_config={"decimal_number_config": {
                "num_decimal_places": 0 if metric == "miss_rate_pct" else 1}},
        )
        # Position the numeric origin, independent of the tick labels' bounds.
        self.axes.shift(np.array([center_x-x_length/2, -1.3, 0]) - self.axes.c2p(0, 0))
        for axis in (self.axes.x_axis, self.axes.y_axis):
            axis.numbers.set_color(MUTED)
        self.grid = VGroup(*(Line(self.axes.c2p(0, y), self.axes.c2p(1, y),
                                  color=GRID_COLOR, stroke_width=0.7)
                             for y in np.linspace(0, maximum, 6)[1:]))
        title = "Prediction Miss Rate" if metric == "miss_rate_pct" else "Loss Gradient Norm"
        self.title = label(title, 21).move_to([center_x, 1.53, 0])
        self.y_label = (label("(%)", 13, MUTED) if metric == "miss_rate_pct" else
                        MathTex(r"\|\nabla_x\ell\|", font_size=18, color=MUTED))
        self.y_label.move_to(self.axes.c2p(0, maximum) + np.array([0.03, 0.25, 0]))
        self.x_label = MathTex(r"\lambda", font_size=18, color=FOREGROUND).move_to([center_x, -1.84, 0])
        self.curves = VGroup()
        for method, color in (("erm", ERM), ("mixup", EVIDENCE_MIXUP)):
            coordinates = [self.axes.c2p(p.weight, p.value) for p in series[(metric, method)]]
            curve = VMobject(stroke_color=color, stroke_width=3.2).set_z_index(2)
            curve.set_points_as_corners(coordinates)
            self.curves.add(curve)
        # This is the observed central gap, not an uncertainty band.
        upper = [self.axes.c2p(p.weight, p.value) for p in series[(metric, "erm")][5:16]]
        lower = [self.axes.c2p(p.weight, p.value) for p in series[(metric, "mixup")][5:16]]
        self.gap = Polygon(*upper, *reversed(lower), stroke_width=0,
                           fill_color=EVIDENCE_MIXUP, fill_opacity=0.08).set_z_index(-1)
        self.base = VGroup(self.grid, self.axes, self.title, self.y_label, self.x_label)

        self.guide = DashedLine(self.axes.c2p(0, 0), self.axes.c2p(0, maximum),
                                dash_length=0.09, color=EVIDENCE_HIGHLIGHT,
                                stroke_width=1.4).set_opacity(0.65).set_z_index(1)
        self.markers = VGroup(*(Dot(self.point(method, 0), radius=0.065, color=color)
                                for method, color in (("erm", ERM), ("mixup", EVIDENCE_MIXUP)))).set_z_index(4)
        self.lambda_number = DecimalNumber(0, num_decimal_places=2, font_size=18,
                                           color=EVIDENCE_HIGHLIGHT)
        self.lambda_readout = VGroup(MathTex(r"\lambda=", font_size=18, color=MUTED), self.lambda_number)
        self.probe = VGroup(self.guide, self.markers, self.lambda_readout)
        self.start_probe()

        self.values = VGroup()
        self.leaders = VGroup()
        for method, color in (("erm", ERM), ("mixup", EVIDENCE_MIXUP)):
            value = getattr(self.stats, method)
            formatted = f"{value:.1f}%" if metric == "miss_rate_pct" else f"{value:.3f}"
            text = label(f"{'ERM' if method == 'erm' else 'Mixup'} ≈ {formatted}", 15, color)
            # Keep the labels in the empty space above both published curves;
            # thin leaders tie them to the actual points without covering data.
            anchor = self.point("erm", MIDPOINT) + RIGHT*0.45
            anchor[1] += 0.55 if method == "erm" else 0.20
            text.next_to(anchor, RIGHT, buff=0).set_z_index(5)
            self.values.add(text)
            self.leaders.add(Line(self.point(method, MIDPOINT)+RIGHT*0.08,
                                  text.get_left()-RIGHT*0.06, color=color,
                                  stroke_width=0.9, stroke_opacity=0.6).set_z_index(1))
        self.arrow = DoubleArrow(self.point("mixup", MIDPOINT)+RIGHT*0.17,
                                 self.point("erm", MIDPOINT)+RIGHT*0.17,
                                 buff=0, tip_length=0.085, stroke_width=1.7,
                                 color=EVIDENCE_HIGHLIGHT).set_z_index(3)
        self.comparison = VGroup(self.leaders, self.values, self.arrow)
        reduction = self.stats.relative_reduction_pct
        metric_name = "miss rate" if metric == "miss_rate_pct" else "gradient norm"
        self.result = label(f"≈ {reduction:.0f}% lower {metric_name}", 18, EVIDENCE_MIXUP)
        self.result.move_to([center_x, -2.20, 0])
        detail = (f"≈ {self.stats.absolute_reduction:.1f} percentage points" if metric == "miss_rate_pct"
                  else f"≈ {self.stats.absolute_reduction:.3f} absolute reduction")
        self.result_detail = label(f"At λ = 0.50 · {detail}", 12, EVIDENCE_MIXUP).move_to([center_x, -2.53, 0])
        self.result_group = VGroup(self.result, *([self.result_detail] if show_detail else []))
        self.all = VGroup(self.base, self.curves, self.gap, self.probe,
                          self.comparison, self.result_group)

    def point(self, method, weight):
        return self.axes.c2p(weight, curve_value(self.series, self.metric, method, weight))

    def update_probe(self, _group=None):
        weight = self.weight.get_value()
        self.guide.put_start_and_end_on(self.axes.c2p(weight, 0), self.axes.c2p(weight, self.maximum))
        for marker, method in zip(self.markers, ("erm", "mixup")):
            marker.move_to(self.point(method, weight))
        if abs(self.lambda_number.get_value() - weight) > 1e-10:
            self.lambda_number.set_value(weight)
        self.lambda_readout.arrange(RIGHT, buff=0.07).move_to(self.axes.c2p(0.84, self.maximum*0.86))

    def start_probe(self):
        self.stop_probe()
        self.probe.add_updater(self.update_probe)
        self.update_probe()

    def stop_probe(self):
        self.probe.clear_updaters()

    def compact_target(self, center_x):
        target = type(self)(self.metric, center_x, self.series, self.metadata,
                            show_detail=self.show_detail)
        target.weight.set_value(self.weight.get_value())
        target.update_probe()
        target.stop_probe()
        return target


def figure2_source():
    return VGroup(label(SOURCE_TEXT, 12, MUTED), label(APPROXIMATION_TEXT, 11, MUTED)).arrange(
        RIGHT, buff=0.55).move_to([0, -3.16, 0])
