"""The specification, render registry and timeline share consecutive scene IDs."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, load_video_timeline
from render import SCENES


def timeline_file(tmp_path, *, extra_scene=False, total=None):
    allocations = {str(number): {"video_seconds": 1} for number in ACTIVE_SCENE_IDS}
    if extra_scene:
        allocations["14"] = {"video_seconds": 1}
    path = tmp_path / "timeline.json"
    path.write_text(json.dumps({"target_total_seconds": len(ACTIVE_SCENE_IDS) if total is None else total,
                               "scenes": allocations}), encoding="utf-8")
    return path


def test_render_registry_uses_consecutive_scene_numbers():
    assert tuple(SCENES) == ACTIVE_SCENE_IDS == tuple(range(14))
    assert SCENES[13] == ("Scene13Conclusion", "scene13_conclusion")
    assert 14 not in SCENES


def test_timeline_accepts_current_total_instead_of_historic545_seconds(tmp_path):
    timeline = load_video_timeline(timeline_file(tmp_path))
    assert timeline["target_total_seconds"] == len(ACTIVE_SCENE_IDS)


def test_timeline_rejects_scene_numbers_outside_the_active_sequence(tmp_path):
    with pytest.raises(ValueError, match="active scenes"):
        load_video_timeline(timeline_file(tmp_path, extra_scene=True, total=13))


def test_timeline_total_must_match_allocations(tmp_path):
    with pytest.raises(ValueError, match="sum to target_total_seconds"):
        load_video_timeline(timeline_file(tmp_path, total=545))
