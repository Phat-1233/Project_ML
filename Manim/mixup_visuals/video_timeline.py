"""The active video sequence and its measured-duration allocations."""

import json
import math
from pathlib import Path

from mixup_visuals.chapters import CHAPTERS


ACTIVE_SCENE_IDS = tuple(range(14))
RESERVED_SCENE_IDS = ()
TIMELINE_PATH = Path(__file__).resolve().parents[1] / "scripts/english_timeline.json"


def video_segments(timeline):
    """Ordered (clip key, seconds) pairs; chapter keys never renumber scenes."""
    chapters = timeline.get("chapter_transitions", {})
    before = {chapter.before_scene: chapter for chapter in CHAPTERS if chapter.key in chapters}
    segments = []
    for scene in ACTIVE_SCENE_IDS:
        if scene in before:
            key = before[scene].key
            segments.append((key, float(chapters[key]["video_seconds"])))
        segments.append((scene, float(timeline["scenes"][str(scene)]["video_seconds"])))
    return segments


def load_video_timeline(path=None):
    """Validate consecutive allocations, ending with Scene 13 Conclusion."""
    path = Path(path) if path is not None else TIMELINE_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Required English video allocation is missing: {path}")
    timeline = json.loads(path.read_text(encoding="utf-8"))
    allocations = timeline["scenes"]
    if set(allocations) != {str(number) for number in ACTIVE_SCENE_IDS}:
        raise ValueError("English timeline must allocate exactly the active scenes 00–13")
    durations = [float(allocations[str(number)]["video_seconds"]) for number in ACTIVE_SCENE_IDS]
    if any(not math.isfinite(value) or value <= 0 for value in durations):
        raise ValueError("English video allocations must be positive and finite")
    chapters = timeline.get("chapter_transitions", {})
    if chapters:
        if set(chapters) != {chapter.key for chapter in CHAPTERS}:
            raise ValueError("Chapter timeline must include all five transitions")
        for chapter in CHAPTERS:
            item = chapters[chapter.key]
            if (item.get("before_scene") != chapter.before_scene or
                    item.get("video_seconds") != chapter.seconds):
                raise ValueError(f"{chapter.key}: chapter boundary or duration differs from shared metadata")
    target = float(timeline["target_total_seconds"])
    durations = [seconds for _, seconds in video_segments(timeline)]
    if not math.isfinite(target) or target <= 0 or abs(sum(durations) - target) > 0.001:
        raise ValueError("English video allocations must sum to target_total_seconds")
    if chapters:
        offset = 0.0
        for key, seconds in video_segments(timeline):
            item = chapters[key] if isinstance(key, str) else allocations[str(key)]
            if (abs(item["start_seconds"] - offset) > 1e-6 or
                    abs(item["end_seconds"] - offset - seconds) > 1e-6):
                raise ValueError(f"{key}: absolute timeline offsets are inconsistent")
            offset += seconds
    return timeline


def active_scene_ids(path=None):
    """Return implemented scene numbers in video order, skipping reserved slots."""
    load_video_timeline(path)
    return ACTIVE_SCENE_IDS
