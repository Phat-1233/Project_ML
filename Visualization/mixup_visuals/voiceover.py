"""Cached Edge TTS audio and speech-boundary timing, independent of Manim."""

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import uuid
import wave

from mixup_visuals.narration import SceneNarration, load_narrations
from mixup_visuals.captions import split_caption_cues
from mixup_visuals.word_alignment import load_word_cues

ROOT = Path(__file__).resolve().parents[1]
VOICE = "vi-VN-HoaiMyNeural"
CACHE_VERSION = 1


@dataclass(frozen=True)
class VoiceoverSettings:
    enabled: bool = True
    subtitles: bool = True
    voice: str = VOICE
    rate: str = "+0%"
    cache_dir: Path = ROOT / "assets/voiceover"
    spec_path: Path = ROOT / "scripts/Mixup_Scene_Specification.md"
    significant_delta_seconds: float = 3.0
    significant_delta_ratio: float = 0.1

    def __post_init__(self):
        if self.voice != VOICE:
            raise ValueError(f"This project uses the female voice {VOICE}")
        if type(self.enabled) is not bool or type(self.subtitles) is not bool:
            raise ValueError("enabled and subtitles must be JSON booleans")
        import re
        if not re.fullmatch(r"[+-]\d+%", self.rate):
            raise ValueError("rate must be a signed percentage, e.g. +0%")
        for value in (self.significant_delta_seconds, self.significant_delta_ratio):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Timing thresholds must be finite and nonnegative")

    @classmethod
    def load(cls, path: Path | None = None):
        """Resolve paths against the config file, never the calling directory."""
        explicit = path is not None or "MIXUP_VOICEOVER_CONFIG" in os.environ
        path = Path(path or os.environ.get("MIXUP_VOICEOVER_CONFIG", ROOT / "voiceover.json")).resolve()
        values = json.loads(path.read_text(encoding="utf-8")) if explicit or path.exists() else {}
        if not isinstance(values, dict):
            raise ValueError("Voiceover configuration must be a JSON object")
        for name in ("cache_dir", "spec_path"):
            if name in values:
                values[name] = (path.parent / values[name]).resolve()
        return cls(**values)


@dataclass(frozen=True)
class SceneVoiceover:
    audio_path: Path | None
    duration: float
    cues: list[dict]
    paragraphs: list[dict]
    sentences: list[dict]
    expected_duration: float


def cache_key(narration: SceneNarration, settings: VoiceoverSettings) -> str:
    # Visual timing/title/config toggles do not invalidate speech. Each scene's
    # unchanged Narration reuses its own content-addressed recording.
    payload = json.dumps({"text": narration.text, "voice": settings.voice,
                          "rate": settings.rate, "version": CACHE_VERSION},
                         ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(text: str):
    chars, positions = [], []
    for index, char in enumerate(text):
        if not char.isspace() and char != "\u200b":
            chars.append(char)
            positions.append(index)
    return "".join(chars), positions


def align_boundaries(narration: SceneNarration, boundaries: list[dict], duration: float):
    """Match service boundaries to exact source slices; never rewrite subtitles.

    Only whitespace is ignored during matching. A changed/missing word fails
    generation instead of silently substituting text or inventing cue times.
    """
    text = narration.text
    canonical, positions = _canonical(text)
    cursor = 0
    sentences, char_spans = [], []
    for boundary in boundaries:
        spoken, _ = _canonical(html.unescape(boundary["text"]))
        if not spoken or not canonical.startswith(spoken, cursor):
            raise ValueError(f"Scene {narration.scene_id:02d}: TTS boundary text differs from Narration near character {cursor}")
        left, right = positions[cursor], positions[cursor + len(spoken) - 1] + 1
        start = boundary["offset"] / 10_000_000
        end = (boundary["offset"] + boundary["duration"]) / 10_000_000
        if not (0 <= start < end <= duration + 0.1):
            raise ValueError("TTS boundary is outside the decoded audio")
        if sentences and start < sentences[-1]["start"]:
            raise ValueError("TTS boundaries are out of order")
        sentences.append({"start": start, "end": min(end, duration), "text": text[left:right]})
        char_spans.append((left, right))
        cursor += len(spoken)
    if cursor != len(canonical) or not sentences:
        raise ValueError(f"Scene {narration.scene_id:02d}: incomplete speech-boundary metadata")
    # Adjacent service sentence boundaries can overlap slightly. Hide each
    # subtitle at the next sentence onset rather than showing overlapping cues.
    cues = [dict(sentence) for sentence in sentences]
    for current, following in zip(cues, cues[1:]):
        current["end"] = min(current["end"], following["start"])
    paragraphs = []
    left = 0
    for paragraph in narration.paragraphs:
        right = left + len(paragraph)
        matches = [cue for cue, (a, b) in zip(sentences, char_spans) if a < right and b > left]
        if not matches:
            raise ValueError("A narration paragraph has no speech timing")
        paragraphs.append({"start": matches[0]["start"], "end": matches[-1]["end"], "text": paragraph})
        left = right + 2
    return cues, paragraphs, sentences


def _timestamp(seconds: float, separator=",") -> str:
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def write_subtitles(cues: list[dict], directory: Path):
    srt, vtt = [], ["WEBVTT\n"]
    for index, cue in enumerate(cues, 1):
        srt.append(f"{index}\n{_timestamp(cue['start'])} --> {_timestamp(cue['end'])}\n{cue['text']}\n")
        vtt.append(f"{_timestamp(cue['start'], '.')} --> {_timestamp(cue['end'], '.')}\n{cue['text']}\n")
    (directory / "subtitles.srt").write_text("\n".join(srt), encoding="utf-8")
    (directory / "subtitles.vtt").write_text("\n".join(vtt), encoding="utf-8")


def _decode_wav(source: Path, target: Path) -> float:
    """PCM WAV for Manim/Pydub, using PyAV without an external ffmpeg CLI."""
    import av
    with av.open(str(source)) as container, wave.open(str(target), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24000)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=24000)
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                output.writeframes(converted.to_ndarray().tobytes())
        for converted in resampler.resample(None):
            output.writeframes(converted.to_ndarray().tobytes())
    with wave.open(str(target), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def _read_cache(narration: SceneNarration, settings: VoiceoverSettings, directory: Path,
                *, load_word_timing=True):
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest["cache_key"] != cache_key(narration, settings):
            return None
        if not isinstance(manifest["files"], dict):
            return None
        for filename, digest in manifest["files"].items():
            if Path(filename).name != filename or _digest(directory / filename) != digest:
                return None
        required = {"narration.wav", "narration.mp3", "narration.txt", "boundaries.json"}
        if not required.issubset(manifest["files"]):
            return None
        if (directory / "narration.txt").read_text(encoding="utf-8") != narration.text:
            return None
        with wave.open(str(directory / "narration.wav"), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
        boundaries = json.loads((directory / "boundaries.json").read_text(encoding="utf-8"))
        cues, paragraphs, sentences = align_boundaries(narration, boundaries, duration)
    except (OSError, ValueError, TypeError, KeyError, EOFError, wave.Error):
        return None
    # An output/permission error must not turn valid unchanged speech into a
    # fresh network request. Sidecars can be recreated without synthesis.
    # Word alignment is optional derived metadata. A damaged word sidecar must
    # surface as a metadata error, never invalidate or regenerate valid audio.
    if load_word_timing:
        word_cues = load_word_cues(directory / "narration.wav", cues)
        if word_cues is not None:
            cues = split_caption_cues(word_cues)
    write_subtitles(cues, directory)
    return SceneVoiceover(directory / "narration.wav", duration, cues, paragraphs,
                          sentences, narration.expected_duration)


@contextmanager
def _staging_directory(parent: Path):
    # Python 3.13 TemporaryDirectory uses a private Windows ACL. Moving those
    # files into the cache would make approved TTS output unreadable to later
    # sandboxed/offline renders. Normal mkdir inherits the workspace's ACL.
    temporary = parent / (".tts-" + uuid.uuid4().hex)
    temporary.mkdir()
    try:
        yield temporary
    finally:
        if temporary.resolve().parent != parent.resolve():
            raise ValueError("TTS staging directory escaped its cache parent")
        shutil.rmtree(temporary)


async def _request_speech(text: str, settings: VoiceoverSettings, target: Path, edge_tts):
    boundaries = []
    communicate = edge_tts.Communicate(text, settings.voice, rate=settings.rate,
                                       boundary="SentenceBoundary")
    with target.open("wb") as audio:
        async for event in communicate.stream():
            if event["type"] == "audio":
                audio.write(event["data"])
            elif event["type"] == "SentenceBoundary":
                boundaries.append(event)
    return boundaries


async def _synthesize(narration: SceneNarration, settings: VoiceoverSettings,
                      directory: Path, *, paragraph_requests: bool = False) -> SceneVoiceover:
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError("Install Visualization/requirements.txt before creating voiceover") from exc
    directory.parent.mkdir(parents=True, exist_ok=True)
    # Incomplete/failed requests never become a valid cache entry.
    with _staging_directory(directory.parent) as temporary:
        if paragraph_requests:
            # A service failure on a long request can be retried as smaller
            # original paragraphs. The scene still has one recording/cache key.
            boundaries = []
            total_frames = 0
            sample_rate = 24000
            with wave.open(str(temporary / "narration.wav"), "wb") as combined_wav, \
                    (temporary / "narration.mp3").open("wb") as combined_mp3:
                combined_wav.setnchannels(1)
                combined_wav.setsampwidth(2)
                combined_wav.setframerate(sample_rate)
                for index, paragraph in enumerate(narration.paragraphs):
                    part_mp3 = temporary / f"part-{index:03d}.mp3"
                    part_wav = temporary / f"part-{index:03d}.wav"
                    part_boundaries = await _request_speech(paragraph, settings, part_mp3, edge_tts)
                    _decode_wav(part_mp3, part_wav)
                    with wave.open(str(part_wav), "rb") as part:
                        if (part.getnchannels(), part.getsampwidth(), part.getframerate()) != (1, 2, sample_rate):
                            raise ValueError("Paragraph audio must be 24 kHz mono PCM16")
                        frame_count = part.getnframes()
                        part_duration = frame_count / sample_rate
                        part_narration = SceneNarration(narration.scene_id, narration.title,
                                                        (paragraph,), part_duration)
                        align_boundaries(part_narration, part_boundaries, part_duration)
                        # Count decoded samples, including actual pauses/tails;
                        # sentence-end timestamps alone would cause cue drift.
                        offset = round(total_frames * 10_000_000 / sample_rate)
                        boundaries.extend({**event, "offset": event["offset"] + offset}
                                          for event in part_boundaries)
                        combined_wav.writeframes(part.readframes(frame_count))
                        total_frames += frame_count
                    combined_mp3.write(part_mp3.read_bytes())
                    part_mp3.unlink()
                    part_wav.unlink()
            duration = total_frames / sample_rate
        else:
            boundaries = await _request_speech(narration.text, settings,
                                                temporary / "narration.mp3", edge_tts)
            duration = _decode_wav(temporary / "narration.mp3", temporary / "narration.wav")
        cues, paragraphs, sentences = align_boundaries(narration, boundaries, duration)
        (temporary / "narration.txt").write_text(narration.text, encoding="utf-8")
        (temporary / "boundaries.json").write_text(json.dumps(boundaries, ensure_ascii=False, indent=2), encoding="utf-8")
        (temporary / "cues.json").write_text(json.dumps(cues, ensure_ascii=False, indent=2), encoding="utf-8")
        write_subtitles(cues, temporary)
        manifest = {
            "cache_key": cache_key(narration, settings), "scene_id": narration.scene_id,
            "voice": settings.voice, "rate": settings.rate, "duration": duration,
            "edge_tts_version": edge_tts.__version__, "timing_source": "SentenceBoundary",
            "request_mode": "paragraphs" if paragraph_requests else "scene",
            "paragraphs": paragraphs, "sentences": sentences,
            "files": {name: _digest(temporary / name) for name in (
                "narration.mp3", "narration.wav", "narration.txt", "boundaries.json")},
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        directory.mkdir(parents=True, exist_ok=True)
        for path in temporary.iterdir():
            if path.name != "manifest.json":
                path.replace(directory / path.name)
        # Commit the marker last; cache integrity checks reject partial updates.
        (temporary / "manifest.json").replace(directory / "manifest.json")
    return SceneVoiceover(directory / "narration.wav", duration, cues, paragraphs,
                          sentences, narration.expected_duration)


def ensure_voiceover(scene_id: int, settings: VoiceoverSettings | None = None,
                     *, paragraph_requests: bool = False,
                     allow_synthesis: bool = True,
                     load_word_timing: bool = True) -> SceneVoiceover:
    settings = settings or VoiceoverSettings.load()
    narration = load_narrations(settings.spec_path)[scene_id]
    directory = settings.cache_dir / f"scene{scene_id:02d}" / cache_key(narration, settings)
    cached = _read_cache(narration, settings, directory, load_word_timing=load_word_timing)
    if cached:
        return cached
    if not settings.enabled:
        return SceneVoiceover(None, narration.expected_duration, [], [], [], narration.expected_duration)
    if not allow_synthesis:
        raise FileNotFoundError(
            f"Scene {scene_id:02d}: existing voiceover is missing or invalid. "
            f"Check {directory / 'narration.wav'} and its manifest/boundaries. "
            "Rendering does not create or replace voiceover."
        )
    print(f"Scene {scene_id:02d}: creating {settings.voice} voiceover...", flush=True)
    return asyncio.run(_synthesize(narration, settings, directory,
                                   paragraph_requests=paragraph_requests))


def timing_report(tracks: dict[int, SceneVoiceover], settings: VoiceoverSettings) -> dict:
    narrations = load_narrations(settings.spec_path)
    rows = []
    actual_start = expected_start = 0.0
    for scene_id, track in sorted(tracks.items()):
        preceding = [number for number in sorted(narrations) if number < scene_id]
        expected_scene_start = sum(narrations[number].expected_duration for number in preceding)
        actual_scene_start = (sum(tracks[number].duration for number in preceding)
                              if all(number in tracks for number in preceding) else None)
        delta = track.duration - track.expected_duration
        significant = abs(delta) >= max(settings.significant_delta_seconds,
                                        track.expected_duration * settings.significant_delta_ratio)
        rows.append({
            "scene": scene_id, "title": narrations[scene_id].title,
            "expected_seconds": track.expected_duration, "actual_seconds": track.duration,
            "delta_seconds": delta, "significant": significant,
            "audio_path": str(track.audio_path),
            "expected_start_seconds": expected_scene_start,
            "actual_start_seconds": actual_scene_start,
            "prepared_sequence_start_seconds": actual_start,
            "note": "Căn animation theo lời đọc thực tế; không cắt Narration." if significant else "",
        })
        expected_start += track.expected_duration
        actual_start += track.duration
    return {"voice": settings.voice, "rate": settings.rate,
            "expected_total_seconds": expected_start, "actual_total_seconds": actual_start,
            "spec_total_seconds": sum(narration.expected_duration for narration in narrations.values()),
            "missing_scenes": sorted(set(narrations) - set(tracks)),
            "exceeds_10_minutes": actual_start > 600, "scenes": rows}
