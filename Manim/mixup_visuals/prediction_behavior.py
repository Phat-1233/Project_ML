"""Recorded CIFAR-10 predictions and shared input visuals for Scene 08.

Only the exported JSON supplies probabilities. Linear interpolation between
recorded samples is for display, never additional inference or smoothing.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np
from PIL import Image
from manim import (
    Axes, Circle, DecimalNumber, Dot, Group, ImageMobject, Line, Rectangle,
    RESAMPLING_ALGORITHMS, RIGHT, RoundedRectangle, Text, VGroup,
)

from mixup_visuals.components import image_card
from mixup_visuals.canonical_pair import load_canonical_pair
from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.label_interpolation import CAT_INDEX, CIFAR10_CLASSES, DOG_INDEX
from mixup_visuals.theme import (
    CAT, CLASS_C_COLOR, DOG, ERROR_COLOR, FOREGROUND, GRID_COLOR, MUTED, PANEL, label,
)


METHODS = ("erm", "mixup")
DEFAULT_PREDICTIONS_DIR = Path(__file__).resolve().parents[1] / "assets/scene08_predictions"
PROBABILITY_ATOL = 1e-6  # Original float32 softmax sums differ by up to 1.41e-7.
CLASS_NAMES = CIFAR10_CLASSES
CLASS_SHORT_NAMES = ("Air", "Auto", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck")
CLASS_COLORS = tuple(CAT if i == CAT_INDEX else DOG if i == DOG_INDEX else MUTED
                     for i in range(10))


def _validate_probabilities(values):
    if (values.shape[-1:] != (10,) or not np.all(np.isfinite(values))
            or np.any((values < 0) | (values > 1))
            or not np.allclose(values.sum(axis=-1), 1, atol=PROBABILITY_ATOL, rtol=0)):
        raise ValueError("Expected ten finite probabilities summing to one (float32 tolerance)")


@dataclass(frozen=True)
class PredictionData:
    weights: np.ndarray
    probabilities_by_method: object
    cat_pixels: np.ndarray
    dog_pixels: np.ndarray
    manifest: dict

    def probabilities(self, method: str, weight):
        if method not in METHODS:
            raise ValueError(f"Unknown prediction method: {method!r}")
        weight = np.asarray(weight, dtype=float)
        if not np.all(np.isfinite(weight)) or np.any((weight < 0) | (weight > 1)):
            raise ValueError("Cat weight must be finite and between 0 and 1")
        interval = np.clip(np.searchsorted(self.weights, weight, side="right") - 1,
                           0, len(self.weights) - 2)
        progress = ((weight - self.weights[interval]) /
                    (self.weights[interval + 1] - self.weights[interval]))[..., None]
        values = self.probabilities_by_method[method]
        return (1 - progress) * values[interval] + progress * values[interval + 1]

    def is_measured(self, weight):
        weight = np.asarray(weight, dtype=float)
        return np.any(np.isclose(weight[..., None], self.weights, atol=1e-10, rtol=0), axis=-1)

    def metrics(self, method):
        values = self.probabilities_by_method[method]
        winners = values.argmax(axis=1)
        misses = ~np.isin(winners, [CAT_INDEX, DOG_INDEX])
        steps = np.abs(np.diff(values, axis=0)).sum(axis=1)
        peak = int(steps.argmax())
        intervals = []
        for index in np.flatnonzero(misses):
            winner = int(winners[index])
            if (intervals and index > 0 and misses[index - 1]
                    and int(winners[index - 1]) == winner):
                intervals[-1]["lambda_end"] = float(self.weights[index])
            else:
                intervals.append({"lambda_start": float(self.weights[index]),
                                  "lambda_end": float(self.weights[index]),
                                  "class_id": winner, "class_name": CLASS_NAMES[winner]})
        return {"prediction_miss_rate": float(misses.mean()),
                "prediction_total_variation_l1": float(steps.sum()),
                "max_step_l1": float(steps[peak]),
                "max_step_lambda_interval": self.weights[peak:peak + 2].tolist(),
                "argmax_change_count": int(np.count_nonzero(np.diff(winners))),
                "unrelated_argmax_intervals": intervals}

    @property
    def replay_weights(self):
        lower, upper = self.metrics("erm")["max_step_lambda_interval"]
        return upper, lower

    @property
    def source_details(self):
        checkpoints = self.manifest["checkpoints"]
        erm, mixup = (checkpoints[kind] for kind in METHODS)
        architecture = {"preact_resnet18": "PreAct ResNet-18"}.get(
            erm["architecture"], erm["architecture"])
        return (f"{architecture} · α: ERM {erm['alpha']:g} / Mixup {mixup['alpha']:g}"
                f" · {erm['selection']}, epoch {erm['selected_epoch_1_based']}")


def load_predictions(directory=DEFAULT_PREDICTIONS_DIR):
    """Fail on absent/invalid exports; no model, checkpoint or fake fallback.

    Seed/epoch are recorded provenance from the manifest, not re-established by
    loading weights. Pixel and probability hashes bind these local assets to it.
    """
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    prediction_path = directory / "predictions.json"
    recorded = json.loads(prediction_path.read_text(encoding="utf-8"))
    if (recorded["dataset"] != "cifar10" or recorded["class_order"] != list(CLASS_NAMES)
            or recorded["lambda_convention"] != "lambda*Cat + (1-lambda)*Dog"
            or manifest["class_order"] != [{"id": i, "name": name}
                                           for i, name in enumerate(CLASS_NAMES)]):
        raise ValueError("Prediction dataset, lambda convention or CIFAR-10 class ordering mismatch")
    samples = recorded["samples"]
    weights = np.array([sample["lambda"] for sample in samples], dtype=float)
    if weights.shape != (101,) or not np.array_equal(weights, np.arange(101) / 100):
        raise ValueError("Expected 101 ascending recorded lambdas, 0 through 1 in steps of 0.01")
    checkpoints = manifest["checkpoints"]
    erm, mixup = (checkpoints[kind] for kind in METHODS)
    for field in ("architecture", "seed", "training_epochs", "selection", "selected_epoch_1_based"):
        if erm[field] != mixup[field]:
            raise ValueError(f"Inconsistent model provenance: {field}")
    configs = [{k: v for k, v in checkpoint["config"].items() if k not in ("alpha", "run_name")}
               for checkpoint in (erm, mixup)]
    if configs[0] != configs[1]:
        raise ValueError("ERM and Mixup training configurations differ beyond alpha/run name")
    probabilities = {}
    for method in METHODS:
        values = np.array([sample[method]["probabilities"] for sample in samples], dtype=float)
        if values.shape != (len(weights), 10):
            raise ValueError("Prediction arrays must have shape (101, 10)")
        _validate_probabilities(values)
        for sample, row in zip(samples, values):
            winner = int(row.argmax())
            if (sample[method]["predicted_class_id"] != winner
                    or sample[method]["predicted_class_name"] != CLASS_NAMES[winner]):
                raise ValueError("Recorded predicted class does not match probability argmax")
        digest = hashlib.sha256(values.astype(np.float32).tobytes()).hexdigest()
        if digest != manifest["verification"]["probability_sha256"][method]:
            raise ValueError(f"Probability hash mismatch: {method}")
        values.setflags(write=False)
        probabilities[method] = values
    if hashlib.sha256(prediction_path.read_bytes()).hexdigest() != manifest["artifacts_sha256"]["predictions.json"]:
        raise ValueError("predictions.json artifact hash mismatch")
    pixels = {}
    for name in ("cat", "dog"):
        info = manifest["images"][name]
        path = directory / info["exported_file"]
        with Image.open(path) as source:
            if source.mode != "RGB" or source.size != (32, 32):
                raise ValueError("Inference source images must be original 32x32 RGB")
            array = np.array(source)
        if (hashlib.sha256(array.tobytes()).hexdigest() != info["pixel_sha256"]
                or hashlib.sha256(path.read_bytes()).hexdigest()
                != manifest["artifacts_sha256"][info["exported_file"]]):
            raise ValueError(f"Source image hash mismatch: {name}")
        array.setflags(write=False)
        pixels[name] = array
    if directory.resolve() == DEFAULT_PREDICTIONS_DIR.resolve():
        # Keep the inference export as provenance, but display the same shared
        # originals as every other scene. Never pair measured outputs with
        # different source pixels, even if an asset is accidentally replaced.
        for name, shared in zip(("cat", "dog"), load_canonical_pair()):
            if not np.array_equal(shared, pixels[name]):
                raise ValueError(f"Shared canonical pair differs from inference source: {name}")
            pixels[name] = shared
    weights.setflags(write=False)
    return PredictionData(weights, MappingProxyType(probabilities), pixels["cat"], pixels["dog"], manifest)


class PredictionChart(VGroup):
    """Ten fixed class positions with a common 0–1 probability axis.

    Bar centers use class index + 0.5. Geometry is recomputed through the current
    axes, so changing probabilities also works after scaling or moving a chart.
    """

    def __init__(self, center_x: float = 0, probabilities=None):
        super().__init__()
        self.axes = Axes(
            x_range=(0, 10, 1), y_range=(0, 1, 0.5),
            x_length=5.2, y_length=1.9, tips=False,
            axis_config={"include_ticks": False, "stroke_color": GRID_COLOR,
                         "stroke_width": 1.2},
        )
        self.axes.shift(np.array([center_x - 2.6, -1.7, 0]) - self.axes.c2p(0, 0))
        self.axes.set_z_index(2)
        grid = VGroup(*[
            Line(self.axes.c2p(0, p), self.axes.c2p(10, p), color=GRID_COLOR,
                 stroke_width=0.7, stroke_opacity=0.7)
            for p in (0.5, 1)
        ]).set_z_index(0)
        ticks = VGroup(*[
            label(f"{p:g}", 13, MUTED).move_to(self.axes.c2p(0, p) + [-0.18, 0, 0])
            for p in (0, 0.5, 1)
        ])
        self.class_labels = VGroup(*[
            label(name, 12, CLASS_COLORS[index])
            .move_to(self.axes.c2p(index + 0.5, 0) + [0, -0.24, 0])
            for index, name in enumerate(CLASS_SHORT_NAMES)
        ])
        self.prediction_label = label("Trained model predictions", 15, MUTED)
        self.prediction_label.move_to([center_x, -2.55, 0])
        self.base = VGroup(grid, self.axes, ticks, self.class_labels, self.prediction_label)
        self.bars = VGroup(*[
            Rectangle(width=0.38, height=1, stroke_width=0,
                      fill_color=color, fill_opacity=0.95).set_z_index(3)
            for color in CLASS_COLORS
        ])
        # Cairo snapshots glyph families at a play's start. Keep every possible
        # label in that family, switching visibility instead of replacing Text.
        self.argmax_labels = {
            index: label(f"argmax: {name.title()}", 14,
                         CLASS_COLORS[index] if index in (CAT_INDEX, DOG_INDEX) else CLASS_C_COLOR)
            .move_to([center_x, 0.41, 0]).set_opacity(0)
            for index, name in enumerate(CLASS_NAMES)
        }
        self.argmax_label = VGroup(*self.argmax_labels.values())
        self.argmax_marker = Circle(radius=0.065, color=FOREGROUND, stroke_width=1.4)
        self.argmax_marker.set_z_index(5)
        self.unrelated_label = label("Unrelated Class", 14, ERROR_COLOR)
        self.unrelated_label.move_to([center_x, 0.62, 0]).set_opacity(0)
        self._argmax = None
        self.add(self.base, self.bars, self.argmax_label, self.argmax_marker, self.unrelated_label)
        self.set_probabilities(load_predictions().probabilities("erm", 1)
                               if probabilities is None else probabilities)

    def set_probabilities(self, values):
        values = np.asarray(values, dtype=float)
        if values.shape != (10,):
            raise ValueError("A prediction chart needs ten probabilities summing to one")
        _validate_probabilities(values)
        self.probabilities = values.copy()
        self.probabilities.setflags(write=False)
        for index, (bar, probability) in enumerate(zip(self.bars, values)):
            # Rebuild corners, including exactly flat zero-height bars, without
            # changing fill alpha controlled by entrance/exit animations.
            bar.set_points_as_corners([
                self.axes.c2p(index + 0.16, 0), self.axes.c2p(index + 0.84, 0),
                self.axes.c2p(index + 0.84, probability),
                self.axes.c2p(index + 0.16, probability), self.axes.c2p(index + 0.16, 0),
            ])
        winner = int(np.argmax(values))
        unrelated = winner not in (CAT_INDEX, DOG_INDEX)
        self.unrelated_label.set_opacity(1 if unrelated else 0)
        for index, bar in enumerate(self.bars):
            bar.set_fill(CLASS_C_COLOR if unrelated and index == winner else CLASS_COLORS[index])
        if winner != self._argmax:
            if self._argmax is not None:
                self.argmax_labels[self._argmax].set_opacity(0)
            self.argmax_labels[winner].set_opacity(1)
            self._argmax = winner
        self.argmax_marker.move_to(self.axes.c2p(winner + 0.5, values[winner]))
        self.argmax_marker.set_color(
            ERROR_COLOR if unrelated else FOREGROUND,
        )
        return self


class PairedPredictionInputs(Group):
    """One immutable Cat/Dog pair and one tracker supply both model inputs.

    Per-image updaters share cached RGB interpolation, so displaying either
    ``outputs`` or the full view keeps the two panels synchronized. Updating
    pixels preserves their alpha and transformed geometry during Manim fades.
    """

    def __init__(self, weight, cat_pixels=None, dog_pixels=None):
        super().__init__()
        self.weight = weight
        if (cat_pixels is None) != (dog_pixels is None):
            raise ValueError("Supply both Cat and Dog arrays, or neither")
        if cat_pixels is None:
            self.source_cat = image_card("cat")
            self.source_dog = image_card("dog")
            cat_pixels = self.source_cat[1].get_pixel_array()[:, :, :3]
            dog_pixels = self.source_dog[1].get_pixel_array()[:, :, :3]
        else:
            mixup_pixels(cat_pixels, dog_pixels, weight.get_value())
            self.source_cat = self._source_card(cat_pixels, "Cat", CAT)
            self.source_dog = self._source_card(dog_pixels, "Dog", DOG)
        self.cat_pixels, self.dog_pixels = cat_pixels.copy(), dog_pixels.copy()
        self.cat_pixels.setflags(write=False)
        self.dog_pixels.setflags(write=False)
        for card, x in ((self.source_cat, -2.8), (self.source_dog, 2.8)):
            card.scale(0.55)
            card.shift(np.array([x, 2.72, 0]) - card[0].get_center())
            card[0].set_z_index(1)
            card[1].set_z_index(2)
            card[2].set_z_index(3)
        self.sources = Group(self.source_cat, self.source_dog)
        self.track = Line([-2.1, 2.65, 0], [2.1, 2.65, 0], color=GRID_COLOR, stroke_width=2)
        self.knob = Dot(radius=0.075, color=CAT).set_z_index(5)
        self.knob.add_updater(lambda marker: marker.move_to(
            self.track.point_from_proportion(1 - self.weight.get_value())))
        self.knob.update(0)
        self.value = DecimalNumber(weight.get_value(), num_decimal_places=2,
                                   mob_class=Text, font_size=20, color=CAT)
        prefix = label("λ =", 19, CAT)
        self.value_readout = VGroup(prefix, self.value).arrange(RIGHT, buff=0.12)
        self.value_readout.move_to([0, 2.94, 0])
        self.value.add_updater(lambda number: number.set_value(self.weight.get_value()))
        self.control = VGroup(self.track, self.knob, self.value_readout)
        self.input_note = label("Same input x(λ)", 16, MUTED).move_to([0, 2.3, 0])
        self._cached_weight = None
        self._cached_pixels = None
        self.frames = VGroup()
        self.images = Group()
        self.outputs = Group()
        pixels = self._current_pixels()
        for x in (-4.4, 2.5):
            frame = RoundedRectangle(width=0.9, height=0.9, corner_radius=0.08,
                                     stroke_color=MUTED, stroke_width=1.2,
                                     fill_color=PANEL, fill_opacity=1)
            frame.move_to([x, 1.25, 0]).set_z_index(1)
            image = ImageMobject(pixels.copy())
            image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
            image.height = 0.78
            image.move_to(frame).set_z_index(2)
            image.add_updater(self._update_image)
            self.frames.add(frame)
            self.images.add(image)
            self.outputs.add(Group(frame, image))
        self.add(self.sources, self.control, self.input_note, self.outputs)

    @staticmethod
    def _source_card(pixels, name, color):
        frame = RoundedRectangle(width=1.05, height=1.06, corner_radius=0.1,
                                 stroke_color=color, stroke_width=1.5,
                                 fill_color=PANEL, fill_opacity=1)
        image = ImageMobject(pixels.copy())
        image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        image.height = 0.86
        caption = label(name, 17, color).move_to([0, -0.74, 0])
        return Group(frame, image, caption)

    def _current_pixels(self):
        value = self.weight.get_value()
        if self._cached_weight != value:
            self._cached_pixels = mixup_pixels(self.cat_pixels, self.dog_pixels, value)
            self._cached_weight = value
        return self._cached_pixels

    def _update_image(self, image):
        image.pixel_array[:, :, :3] = self._current_pixels()
