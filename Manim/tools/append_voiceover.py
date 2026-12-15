"""Prepare new final narration paragraphs without regenerating existing speech."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.voiceover import VoiceoverSettings
from mixup_visuals.voiceover_append import append_cached_voiceover


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=int)
    parser.add_argument("--paragraphs", required=True, type=int,
                        help="Number of final paragraphs to append")
    parser.add_argument("--start", required=True, type=float,
                        help="Absolute scene time at which new audio begins")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    track = append_cached_voiceover(args.scene, replace(VoiceoverSettings.load(args.config), enabled=True),
                                    paragraph_count=args.paragraphs, start_seconds=args.start)
    print(json.dumps({"audio": str(track.audio_path), "duration": track.duration,
                      "paragraphs": track.paragraphs[-args.paragraphs:]}, indent=2))


if __name__ == "__main__":
    main()
