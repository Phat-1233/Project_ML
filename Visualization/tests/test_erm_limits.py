"""Check the illustration's mathematical claims and its speech boundaries."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.erm_models import (
    EMPTY_HALF_WIDTH, OSCILLATING_MODEL, SMOOTH_MODEL, TRAINING_CLASSES,
    TRAINING_POINTS, X_RANGE, Y_RANGE, probe_position,
)
from mixup_visuals.voiceover import SceneVoiceover
from scene02_erm_limits import Scene02ERMLimits


@pytest.mark.parametrize("model", [SMOOTH_MODEL, OSCILLATING_MODEL])
def test_both_models_classify_every_training_point_correctly(model):
    probability = model.probability(*TRAINING_POINTS.T)
    predictions = np.where(probability >= 0.5, 0, 1)
    np.testing.assert_array_equal(predictions, TRAINING_CLASSES)
    assert np.all(np.abs(TRAINING_POINTS[:, 0]) > EMPTY_HALF_WIDTH)


@pytest.mark.parametrize("model", [SMOOTH_MODEL, OSCILLATING_MODEL])
def test_rendered_boundary_is_the_half_probability_contour(model):
    y = np.linspace(*Y_RANGE, 501)
    np.testing.assert_allclose(model.probability(model.boundary_x(y), y), 0.5)
    x, y = np.meshgrid(np.linspace(*X_RANGE, 100), y)
    probability = model.probability(x, y)
    assert np.all((probability >= 0) & (probability <= 1))


def test_shared_probe_stays_in_empty_region_and_reveals_different_behaviors():
    points = probe_position(np.linspace(0, 1, 1001))
    assert np.all(np.abs(points[:, 0]) < EMPTY_HALF_WIDTH)
    stable = SMOOTH_MODEL.probability(*points.T)
    oscillating = OSCILLATING_MODEL.probability(*points.T)
    assert np.all(np.diff(stable) < 0)
    assert np.count_nonzero(np.diff(stable >= 0.5)) == 1
    assert np.count_nonzero(np.diff(oscillating >= 0.5)) >= 4
    assert np.max(np.abs(stable - oscillating)) > 0.4


@pytest.mark.parametrize("cached", [True, False])
def test_scene02_uses_its_own_paragraph_times_and_holds_to_end(cached):
    starts = (0.1, 5.975, 15.5375, 22.075, 27.1125, 32.875, 47.375)
    cues = [{"start": 0.1, "end": 6, "text": "Tuy nhiên, ERM."}] if cached else []
    track = SceneVoiceover(
        Path("scene02.wav") if cached else None, 53.4 if cached else 45, cues,
        [{"start": time} for time in starts] if cached else [], [], 45,
    )
    scene = Scene02ERMLimits.__new__(Scene02ERMLimits)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.prepare_narration = Mock(return_value=track)
    scene._add_captions = Mock()
    for name in ("_add_chrome", "_finite_samples", "_compare_models",
                 "_verify_training_points", "_unobserved_region",
                 "_probe_predictions", "_explain_limitation", "_transition"):
        setattr(scene, name, Mock())

    scene.construct()

    scene.prepare_narration.assert_called_once_with(2)
    scene._add_captions.assert_called_once_with(cues)
    assert scene._actual_times == ((0, *starts[1:], 53.4) if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(27) == (starts[4] if cached else 27)
    assert scene.narration_time(45) == track.duration
