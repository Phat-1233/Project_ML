"""Align the original script to existing audio, never synthesize or edit audio."""

import hashlib
import json
import math
from pathlib import Path
import re


ALIGNMENT_VERSION = 1
WORD_TIMING_FILE = "word_timing.json"


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _text_key(cues):
    return hashlib.sha256(json.dumps(cues, ensure_ascii=False, sort_keys=True)
                          .encode("utf-8")).hexdigest()


def source_word_timings(cue, aligned):
    """Map Whisper's token groups to exact whitespace-delimited source words.

    Numbers, punctuation, spelling and Vietnamese accents stay literal. Token
    fragments within one word share the union of their acoustic timestamps.
    """
    text = cue["text"]
    canonical = "".join(text.split())
    spans, cursor = [], 0
    previous = cue["start"]
    for item in aligned:
        spoken = "".join(item["word"].split())
        if not spoken:
            continue
        start, end = float(item["start"]), float(item["end"])
        if (not math.isfinite(start) or not math.isfinite(end) or
                start < cue["start"] - 0.001 or end > cue["end"] + 0.001 or
                end < start or start < previous - 0.001):
            raise ValueError("Invalid or out-of-order acoustic word timestamps")
        if not canonical.startswith(spoken, cursor):
            raise ValueError("Aligned text differs from original Narration")
        spans.append((cursor, cursor + len(spoken), start, end))
        cursor += len(spoken)
        previous = start
    if cursor != len(canonical):
        raise ValueError("Incomplete word alignment for original Narration")
    words, cursor = [], 0
    for match in re.finditer(r"\S+", text):
        right = cursor + len(match.group())
        matches = [span for span in spans if span[0] < right and span[1] > cursor]
        words.append({"text": match.group(), "start": matches[0][2], "end": matches[-1][3]})
        cursor = right
    return words


def load_word_cues(audio_path, cues):
    """Read validated optional metadata without importing Whisper or Torch."""
    path = Path(audio_path).with_name(WORD_TIMING_FILE)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["version"] != ALIGNMENT_VERSION or
                data["audio_sha256"] != _digest(audio_path) or
                data["sentences_sha256"] != _text_key(cues)):
            raise ValueError("Word timing metadata belongs to different audio or text")
        if len(data["sentences"]) != len(cues):
            raise ValueError("Incomplete word timing metadata")
        result = []
        for cue, sentence in zip(cues, data["sentences"]):
            words = source_word_timings(cue, [
                {"word": word["text"], "start": word["start"], "end": word["end"]}
                for word in sentence["words"]
            ])
            result.append({**cue, "words": words})
        return result
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Invalid {path}: {exc}. Run tools/prepare_captions.py --force") from exc


def save_word_cues(audio_path, cues, word_cues, *, model_name, language="en-US",
                   source="whisper-cross-attention-dtw"):
    """Commit only JSON metadata; the audio is opened for reading only."""
    payload = {"version": ALIGNMENT_VERSION, "source": source,
               "model": model_name, "language": language, "audio_sha256": _digest(audio_path),
               "sentences_sha256": _text_key(cues), "sentences": word_cues}
    path = Path(audio_path).with_name(WORD_TIMING_FILE)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read_audio(audio_path):
    """Decode/resample to 16 kHz in memory with PyAV; no ffmpeg CLI needed."""
    import av
    import numpy as np

    samples = []
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    with av.open(str(audio_path)) as container:
        for frame in container.decode(audio=0):
            samples.extend(part.to_ndarray().reshape(-1) for part in resampler.resample(frame))
        samples.extend(part.to_ndarray().reshape(-1) for part in resampler.resample(None))
    return np.concatenate(samples).astype(np.float32)


def align_word_cues(audio_path, cues, model, *, language="en"):
    """Force-align each known sentence inside its existing speech boundaries.

    Whisper supplies acoustic attention and dynamic time warping, not a new
    transcript. The model is loaded only by the explicit preparation command.
    """
    import whisper
    from whisper.timing import add_word_timestamps
    from whisper.tokenizer import get_tokenizer

    audio = read_audio(audio_path)
    tokenizer = get_tokenizer(model.is_multilingual, num_languages=model.num_languages,
                              language=language, task="transcribe")
    result = []
    for cue in cues:
        left, right = round(cue["start"] * 16000), round(cue["end"] * 16000)
        samples = audio[left:right]
        tokens = tokenizer.encode(" " + cue["text"].strip())
        if len(samples) > whisper.audio.N_SAMPLES or len(tokens) + 6 >= model.dims.n_text_ctx:
            raise ValueError("Sentence exceeds Whisper's alignment window; split its speech boundaries")
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(samples),
                                          n_mels=model.dims.n_mels, device=model.device)
        segment = {"seek": 0, "start": 0, "end": len(samples) / 16000, "tokens": tokens}
        add_word_timestamps(segments=[segment], model=model, tokenizer=tokenizer, mel=mel,
                            num_frames=max(2, len(samples) // whisper.audio.HOP_LENGTH),
                            last_speech_timestamp=0)
        aligned = [{**word, "start": max(cue["start"], min(cue["end"], cue["start"] + word["start"])),
                    "end": max(cue["start"], min(cue["end"], cue["start"] + word["end"]))}
                   for word in segment["words"]]
        words = source_word_timings(cue, aligned)
        if not words or all(word["end"] <= word["start"] for word in words):
            raise ValueError("Acoustic alignment produced no timed words")
        result.append({**cue, "words": words})
    return result
