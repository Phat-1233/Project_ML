"""Offline ASR diagnostic of cached audio; never rewrites source or subtitles.

ASR can reveal suspicious names or numbers but does not establish naturalness,
pronunciation quality, or a listening review. Its output is diagnostic only.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover
from mixup_visuals.word_alignment import read_audio
from mixup_visuals.narration import load_narrations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", type=int, default=[10])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model-path", type=Path, default=ROOT / "assets/whisper/base.pt")
    args = parser.parse_args()
    if not args.model_path.is_file():
        parser.error(f"Missing local ASR model: {args.model_path}; this command never downloads it")
    import torch
    import whisper
    torch.set_num_threads(2)
    settings = VoiceoverSettings.load(args.config)
    narrations = load_narrations(settings.spec_path)
    model = whisper.load_model(str(args.model_path), device="cpu")
    for scene_id in args.scene:
        track = ensure_voiceover(scene_id, settings, allow_synthesis=False)
        if track.audio_path is None:
            parser.error(f"Scene {scene_id:02d}: cached audio is required")
        print(f"Scene {scene_id:02d}: offline ASR diagnostic...", flush=True)
        result = model.transcribe(read_audio(track.audio_path), language="en", fp16=False,
                                  temperature=0, condition_on_previous_text=False, verbose=None)
        payload = {"scene": scene_id, "voice": settings.voice, "rate": settings.rate,
                   "audio_sha256": hashlib.sha256(track.audio_path.read_bytes()).hexdigest(),
                   "model": args.model_path.name, "language": "en",
                   "official_narration": narrations[scene_id].text,
                   "diagnostic_transcript": result["text"].strip(),
                   "segments": [{key: item[key] for key in ("start", "end", "text")}
                                for item in result["segments"]],
                   "listening_review": "not performed",
                   "pronunciation_and_naturalness": "not confirmed by ASR; listening review still required"}
        path = track.audio_path.with_name("asr_diagnostic.json")
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(payload["diagnostic_transcript"], flush=True)
        print(f"Diagnostic: {path}", flush=True)


if __name__ == "__main__":
    main()
