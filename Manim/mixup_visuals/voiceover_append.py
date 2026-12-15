"""Append new speech to a validated recording without regenerating its prefix."""

import asyncio
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import wave

from mixup_visuals.captions import split_caption_cues
from mixup_visuals.narration import SceneNarration, load_narrations
from mixup_visuals.voiceover import (
    METADATA_FILES, _digest, _read_cache, _staging_directory, _synthesize,
    align_word_boundaries, cache_key, tts_text, write_subtitles,
)
from mixup_visuals.word_alignment import save_word_cues


def append_cached_voiceover(scene_id, settings, *, paragraph_count, start_seconds):
    """Synthesize only final paragraphs, preserving every existing PCM sample.

    This is an explicit preparation operation. Scene rendering only reads the
    resulting signed cache. The validated old cache must exist; failure never
    falls back to synthesizing the original script.
    """
    if not isinstance(paragraph_count, int) or paragraph_count < 1:
        raise ValueError("paragraph_count must be a positive integer")
    narration = load_narrations(settings.spec_path)[scene_id]
    if paragraph_count >= len(narration.paragraphs):
        raise ValueError("At least one original paragraph must be preserved")
    directory = settings.cache_dir / f"scene{scene_id:02d}" / cache_key(narration, settings)
    cached = _read_cache(narration, settings, directory)
    if cached:
        return cached
    original = replace(narration, paragraphs=narration.paragraphs[:-paragraph_count])
    original_directory = (settings.cache_dir / f"scene{scene_id:02d}"
                          / cache_key(original, settings))
    base = _read_cache(original, settings, original_directory)
    if base is None:
        raise FileNotFoundError(
            f"Validated original recording required: {original_directory}. "
            "Append-only preparation never regenerates the original narration.")
    if start_seconds < base.duration:
        raise ValueError("New narration cannot overlap or trim the existing recording")
    addition = SceneNarration(scene_id, narration.title + " / additions",
                              narration.paragraphs[-paragraph_count:], 1)
    addition_directory = (settings.cache_dir / f"scene{scene_id:02d}_additions"
                          / cache_key(addition, settings))
    extra = _read_cache(addition, settings, addition_directory)
    if extra is None:
        if not settings.enabled:
            raise FileNotFoundError("Appended narration is not prepared; synthesis is disabled")
        extra = asyncio.run(_synthesize(addition, settings, addition_directory,
                                        paragraph_requests=True))
    return compose_cached_voiceover(narration, settings, base, extra,
                                    directory, start_seconds=start_seconds)


def compose_cached_voiceover(narration, settings, base, extra, directory,
                             *, start_seconds):
    """Commit a lossless PCM composition and original measured word events."""
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(base.audio_path), "rb") as original:
        parameters = (original.getnchannels(), original.getsampwidth(),
                      original.getframerate())
        prefix_frames = original.getnframes()
        prefix = original.readframes(prefix_frames)
    with wave.open(str(extra.audio_path), "rb") as addition:
        if parameters != (addition.getnchannels(), addition.getsampwidth(),
                          addition.getframerate()):
            raise ValueError("Original and appended PCM formats must match exactly")
        extra_frames = addition.getnframes()
        suffix = addition.readframes(extra_frames)
    channels, sample_width, sample_rate = parameters
    start_frames = round(start_seconds * sample_rate)
    if start_frames < prefix_frames:
        raise ValueError("New narration cannot overlap or trim the existing recording")
    gap_frames = start_frames - prefix_frames
    duration = (start_frames + extra_frames) / sample_rate
    offset_ticks = round(start_frames * 10_000_000 / sample_rate)
    boundaries = json.loads(base.audio_path.with_name("boundaries.json").read_text(encoding="utf-8"))
    extra_events = json.loads(extra.audio_path.with_name("boundaries.json").read_text(encoding="utf-8"))
    boundaries.extend({**event, "offset": event["offset"] + offset_ticks}
                      for event in extra_events)
    cues, paragraphs, sentences, word_cues = align_word_boundaries(narration, boundaries, duration)
    captions = split_caption_cues(word_cues)
    # Rebuilding the full alignment must leave every old visible word and cue
    # unchanged. Reject a future caption policy that would change that prefix.
    if captions[:len(base.cues)] != base.cues:
        raise ValueError("Appending narration changed an existing caption cue")
    with _staging_directory(directory.parent) as temporary:
        wav_path = temporary / "narration.wav"
        with wave.open(str(wav_path), "wb") as output:
            output.setparams((channels, sample_width, sample_rate, 0, "NONE", "not compressed"))
            output.writeframes(prefix)
            output.writeframes(b"\x00" * gap_frames * channels * sample_width)
            output.writeframes(suffix)
        save_word_cues(wav_path, cues, word_cues, model_name="edge-tts-WordBoundary",
                       language=settings.language, source="edge-tts-WordBoundary")
        (temporary / "narration.txt").write_text(narration.text, encoding="utf-8")
        (temporary / "tts_text.txt").write_text(tts_text(narration.text), encoding="utf-8")
        (temporary / "boundaries.json").write_text(json.dumps(boundaries, ensure_ascii=False, indent=2), encoding="utf-8")
        (temporary / "cues.json").write_text(json.dumps(cues, ensure_ascii=False, indent=2), encoding="utf-8")
        write_subtitles(captions, temporary)
        manifest = {
            "cache_key": cache_key(narration, settings), "scene_id": narration.scene_id,
            "voice": settings.voice, "rate": settings.rate, "duration": duration,
            "language": settings.language, "pitch": settings.pitch, "volume": settings.volume,
            "timing_source": "WordBoundary", "request_mode": "append-only",
            "paragraphs": paragraphs, "sentences": sentences,
            "composition": {
                "original_audio": str(base.audio_path), "original_sha256": _digest(base.audio_path),
                "original_frames_preserved": prefix_frames, "silence_frames": gap_frames,
                "addition_audio": str(extra.audio_path), "addition_sha256": _digest(extra.audio_path),
                "addition_start_seconds": start_frames / sample_rate,
                "addition_duration_seconds": extra_frames / sample_rate,
            },
            "files": {name: _digest(temporary / name) for name in (
                "narration.wav", "narration.txt", "tts_text.txt", "boundaries.json")},
            "metadata_files": {name: _digest(temporary / name) for name in METADATA_FILES},
        }
        if narration.leading_silence_seconds:
            # Scene00's original lead-in is already inside the copied PCM.
            # Sign the complete remainder using the existing cache contract;
            # never prepend silence a second time or alter the original WAV.
            lead_frames = round(narration.leading_silence_seconds * sample_rate)
            frame_bytes = channels * sample_width
            with wave.open(str(wav_path), "rb") as composed:
                lead = composed.readframes(lead_frames)
                remainder = composed.readframes(composed.getnframes() - lead_frames)
            if sample_width != 2 or lead != b"\x00" * lead_frames * frame_bytes:
                raise ValueError("Composed audio does not preserve its signed PCM lead-in")
            manifest["leading_silence"] = {
                "version": 1, "seconds": lead_frames / sample_rate,
                "frames": lead_frames,
                "speech_frames_preserved": start_frames + extra_frames - lead_frames,
                "speech_pcm_sha256": hashlib.sha256(remainder).hexdigest(),
                "source_mp3_is_unpadded": True,
            }
        (temporary / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        directory.mkdir(parents=True, exist_ok=True)
        for path in temporary.iterdir():
            if path.name != "manifest.json":
                path.replace(directory / path.name)
        (temporary / "manifest.json").replace(directory / "manifest.json")
    track = _read_cache(narration, settings, directory)
    if track is None:
        raise ValueError("Composed voiceover did not pass cache integrity validation")
    return track
