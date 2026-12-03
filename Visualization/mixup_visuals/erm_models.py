"""Deterministic probability fields for the ERM illustration, not fitted models.

Both classifiers agree on every labelled sample. Their only difference is the
decision boundary inside the empty strip, which ERM does not directly observe.
No test distribution or empirical generalization score is assumed.
"""

from dataclasses import dataclass

import numpy as np


X_RANGE = (-3.0, 3.0)
Y_RANGE = (-2.0, 2.0)
EMPTY_HALF_WIDTH = 1.2

# A = Cat (circle); B = Dog (triangle). Never reorder classes between panels.
TRAINING_POINTS = np.array([
    [-2.55, 1.35], [-1.80, 1.55], [-2.25, 0.65], [-1.55, 0.35],
    [-2.60, -0.55], [-1.85, -0.85], [-2.45, -1.50],
    [2.45, 1.45], [1.65, 1.05], [2.55, 0.55], [1.85, -0.10],
    [2.35, -0.65], [1.55, -1.10], [2.50, -1.55],
])
TRAINING_CLASSES = np.array([0] * 7 + [1] * 7)
TRAINING_POINTS.setflags(write=False)
TRAINING_CLASSES.setflags(write=False)


@dataclass(frozen=True)
class ProbabilityModel:
    """A binary classifier with the analytic boundary x = boundary_x(y)."""

    oscillating: bool = False
    sharpness: float = 3.2

    def boundary_x(self, y):
        y = np.asarray(y)
        if self.oscillating:
            return 0.87 * np.sin(4.8 * y) + 0.11 * np.sin(9.6 * y)
        return 0.12 * y

    def probability(self, x, y):
        """Return p(A | x, y), with the same calibration in both panels."""
        logit = self.sharpness * (np.asarray(x) - self.boundary_x(y))
        return 1.0 / (1.0 + np.exp(np.clip(logit, -60, 60)))


SMOOTH_MODEL = ProbabilityModel()
OSCILLATING_MODEL = ProbabilityModel(oscillating=True)


def probe_position(progress):
    """A shared straight path lying entirely inside the unsampled strip."""
    y = -1.7 + 3.4 * np.asarray(progress)
    return np.stack((0.46 * y, y), axis=-1)
