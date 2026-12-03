"""Prepare word timestamps from existing scene audio, without any TTS calls."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.captions import split_caption_cues
from mixup_visuals.narration import load_narrations
from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover, write_subtitles
from mixup_visuals.word_alignment import align_word_cues, load_word_cues, save_word_cues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, nargs="+", help="Scene numbers (default: all prepared scenes)")
    parser.add_argument("--config", type=Path, help="Voiceover JSON configuration")
    parser.add_argument("--model", default="base", help="Multilingual Whisper model (default: base)")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "assets/whisper")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true", help="Replace word metadata, keeping the audio intact")
    args = parser.parse_args()
    settings = replace(VoiceoverSettings.load(args.config), enabled=False)
    narrations = load_narrations(settings.spec_path)
    ids = args.scene or sorted(narrations)
    if any(scene_id not in narrations for scene_id in ids):
        parser.error("Scene number is not present in the specification")
    model = None
    for scene_id in ids:
        # Ignore stale optional metadata while explicitly rebuilding it. The
        # original cache integrity checks and sentence/animation times stay on.
        track = ensure_voiceover(scene_id, settings, allow_synthesis=False,
                                 load_word_timing=False)
        if track.audio_path is None:
            if args.scene:
                parser.error(f"Scene {scene_id:02d}: existing audio is missing or invalid")
            continue
        word_cues = None if args.force else load_word_cues(track.audio_path, track.cues)
        if word_cues is None:
            if model is None:
                try:
                    import whisper
                except ImportError:
                    parser.error("Install Visualization/requirements-alignment.txt first")
                print(f"Loading Whisper {args.model} for Vietnamese word alignment...", flush=True)
                model = whisper.load_model(args.model, device=args.device,
                                           download_root=str(args.model_dir))
            print(f"Scene {scene_id:02d}: aligning existing audio...", flush=True)
            word_cues = align_word_cues(track.audio_path, track.cues, model)
            # Check that every phrase has a usable interval before committing.
            split_caption_cues(word_cues)
            save_word_cues(track.audio_path, track.cues, word_cues, model_name=args.model)
        phrases = split_caption_cues(word_cues)
        write_subtitles(phrases, track.audio_path.parent)
        print(f"Scene {scene_id:02d}: {len(phrases)} phrases / "
              f"{sum(len(cue['words']) for cue in word_cues)} words ready", flush=True)


if __name__ == "__main__":
    main()
