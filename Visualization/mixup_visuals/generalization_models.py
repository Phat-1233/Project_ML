"""Shared toy data and analytic boundaries for the generalization illustration.

These are not trained models or benchmark results. Every error count is
computed from the displayed points, with the same class truth in both panels.
"""

import numpy as np

from mixup_visuals.erm_models import (
    OSCILLATING_MODEL, SMOOTH_MODEL, TRAINING_CLASSES, TRAINING_POINTS,
)


MODEL_KINDS = ("erm", "mixup", "underfit")

# A / Cat = 0 (mint circle); B / Dog = 1 (lavender triangle).
# Two A samples expose ERM's oscillations. One A outlier lies on the B side
# of both boundaries, keeping the simpler model's toy test error nonzero.
TEST_POINTS = np.array([
    [-0.45, -1.70], [-0.45, -0.20], [-1.30, -0.95],
    [-1.15, 0.65], [-1.35, 1.55], [1.25, 0.10],
    [0.55, -1.55], [1.10, -0.85], [0.65, -0.05],
    [1.30, 0.35], [0.55, 1.05], [1.25, 1.65],
], dtype=float)
TEST_CLASSES = np.array([0] * 6 + [1] * 6)
TEST_POINTS.setflags(write=False)
TEST_CLASSES.setflags(write=False)


def boundary_x(kind: str, y):
    """Return the class boundary x(y), including a possible underfit case.

    The deliberately misplaced flat underfit boundary misses three training
    samples. This depicts a possible failure without simulating Mixup training.
    """
    if kind not in MODEL_KINDS:
        raise ValueError(f"Unknown illustrative model: {kind!r}")
    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError("Boundary coordinates must be finite")
    if kind == "underfit":
        values = np.full_like(y, 2.0)
    else:
        model = OSCILLATING_MODEL if kind == "erm" else SMOOTH_MODEL
        values = np.asarray(model.boundary_x(y))
    return float(values) if values.ndim == 0 else values


def predict_classes(kind: str, points):
    """Classify (x, y) pairs: A left of the boundary, B on or right of it."""
    points = np.asarray(points, dtype=float)
    if points.ndim < 1 or points.shape[-1] != 2:
        raise ValueError("Each point must contain an (x, y) coordinate pair")
    if not np.all(np.isfinite(points)):
        raise ValueError("Point coordinates must be finite")
    classes = (points[..., 0] >= boundary_x(kind, points[..., 1])).astype(int)
    return int(classes) if classes.ndim == 0 else classes


def _split_data(split: str):
    if split == "train":
        return TRAINING_POINTS, TRAINING_CLASSES
    if split == "test":
        return TEST_POINTS, TEST_CLASSES
    raise ValueError("Data split must be 'train' or 'test'")


def error_mask(kind: str, split: str) -> np.ndarray:
    """Mark the misclassified displayed points, in their original order."""
    points, classes = _split_data(split)
    return predict_classes(kind, points) != classes


def error_rate(kind: str, split: str) -> float:
    """Fraction of errors, using the displayed point count as denominator."""
    return float(np.mean(error_mask(kind, split)))


def generalization_gap(kind: str) -> float:
    """Test error minus training error in this finite toy example."""
    return error_rate(kind, "test") - error_rate(kind, "train")
