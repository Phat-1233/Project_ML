"""Cached Edge TTS audio and speech-boundary timing, independent of Manim."""

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import html
import json
import math
import os
import re
from pathlib import Path
import shutil
import time
import uuid
import wave

from mixup_visuals.narration import SceneNarration, load_narrations, sentence_spans
from mixup_visuals.captions import split_caption_cues
from mixup_visuals.word_alignment import load_word_cues, save_word_cues

ROOT = Path(__file__).resolve().parents[1]
VOICE = "en-US-AndrewMultilingualNeural"
CACHE_VERSION = 2
METADATA_FILES = ("word_timing.json", "cues.json", "subtitles.srt", "subtitles.vtt")
REQUEST_PAUSE_SECONDS = 3
SERVICE_RETRY_DELAY_SECONDS = 10


@dataclass(frozen=True)
class VoiceoverSettings:
    enabled: bool = True
    subtitles: bool = True
    voice: str = VOICE
    rate: str = "+0%"
    language: str = "en-US"
    pitch: str = "+0Hz"
    volume: str = "+0%"
    cache_dir: Path = ROOT / "assets/voiceover_en"
    spec_path: Path = ROOT / "scripts/Mixup_Scene_Specification_EN.md"
    significant_delta_seconds: float = 3.0
    significant_delta_ratio: float = 0.1

    def __post_init__(self):
        if self.voice != VOICE:
            raise ValueError(f"The English edition uses the Andrew voice {VOICE}")
        if self.language != "en-US" or self.pitch != "+0Hz" or self.volume != "+0%":
            raise ValueError("The English edition requires en-US, pitch +0Hz and volume +0%")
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
        path = Path(path or os.environ.get("MIXUP_VOICEOVER_CONFIG", ROOT / "voiceover.json")).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Shared English voiceover configuration is missing: {path}")
        values = json.loads(path.read_text(encoding="utf-8"))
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


# Speech-only pronunciation hints. The source narration and subtitles retain
# every original token, while each hint maps back to that token's real timing.
PRONUNCIATIONS = {
    "ERM": "E R M", "RGB": "R G B", "CIFAR-10": "see far ten",
    "CIFAR-100": "see far one hundred", "PreAct": "Pre Act",
    # "Res" can be expanded as the postal abbreviation "residential".
    "ResNet-18": "Rez Net eighteen", "WideResNet": "Wide Rez Net",
    "DenseNet": "Dense Net", "L1": "L one", "L2": "L two",
}
_PRONUNCIATION_PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(word) for word in
                               sorted(PRONUNCIATIONS, key=len, reverse=True)) + r")(?!\w)"
)


def tts_text(text: str) -> str:
    """Change pronunciation/Markdown presentation only, never narration content."""
    return _PRONUNCIATION_PATTERN.sub(
        lambda match: PRONUNCIATIONS[match.group()], text.replace("*", "").replace("&", "and"))


def _speech_canonical(text: str) -> str:
    return "".join(char.casefold() for char in html.unescape(text) if char.isalnum())


def align_word_boundaries(narration, boundaries, duration):
    """Map actual Edge word events through pronunciation hints to source words.

    This never interpolates word onsets. A source token expanded into several
    spoken words uses their measured union; punctuation is retained literally.
    Missing, reordered or unexpected spoken content fails before cache commit.
    """
    text = narration.text
    canonical = _speech_canonical(tts_text(text))
    spans, cursor, previous = [], 0, 0.0
    for event in boundaries:
        token = _speech_canonical(event["text"])
        if not token:
            continue
        start = event["offset"] / 10_000_000
        end = (event["offset"] + event["duration"]) / 10_000_000
        if not canonical.startswith(token, cursor):
            raise ValueError(f"Scene {narration.scene_id:02d}: word boundary differs near {cursor}: {event['text']!r}")
        if not (0 <= previous <= start < end <= duration + 0.1):
            raise ValueError("Invalid or out-of-order Edge word boundary")
        spans.append((cursor, cursor + len(token), start, min(end, duration)))
        cursor += len(token)
        previous = start
    if cursor != len(canonical) or not spans:
        raise ValueError(f"Scene {narration.scene_id:02d}: incomplete English word boundaries")
    words, cursor, source_ranges = [], 0, []
    for match in re.finditer(r"\S+", text):
        right = cursor + len(_speech_canonical(tts_text(match.group())))
        overlapping = [span for span in spans if span[0] < right and span[1] > cursor]
        if not overlapping:
            raise ValueError(f"Source token has no spoken timing: {match.group()!r}")
        words.append({"text": match.group(), "start": overlapping[0][2], "end": overlapping[-1][3]})
        source_ranges.append(match.span())
        cursor = right

    def cue(left, right):
        chosen = [word for word, (a, b) in zip(words, source_ranges) if a < right and b > left]
        return {"start": chosen[0]["start"], "end": chosen[-1]["end"],
                "text": text[left:right], "words": chosen}

    word_cues = [cue(left, right) for left, right in sentence_spans(text)]
    sentences = [{key: value for key, value in item.items() if key != "words"}
                 for item in word_cues]
    paragraphs, left = [], 0
    for paragraph in narration.paragraphs:
        item = cue(left, left + len(paragraph))
        paragraphs.append({key: value for key, value in item.items() if key != "words"})
        left += len(paragraph) + 2
    return sentences, paragraphs, sentences, word_cues


def cache_key(narration: SceneNarration, settings: VoiceoverSettings) -> str:
    # Visual timing/title/config toggles do not invalidate speech. Each scene's
    # unchanged Narration reuses its own content-addressed recording.
    payload = {"text": narration.text, "tts_text": tts_text(narration.text),
               "language": settings.language, "voice": settings.voice,
               "rate": settings.rate, "pitch": settings.pitch,
               "volume": settings.volume, "version": CACHE_VERSION}
    # Keep every historic identity byte-for-byte when no lead-in is requested.
    # Silence is opt-in scene metadata, never a global speech-rate adjustment.
    if narration.leading_silence_seconds:
        payload.update(leading_silence_seconds=float(narration.leading_silence_seconds),
                       leading_silence_version=1)
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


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
        display = cue["text"].replace("*", "")
        srt.append(f"{index}\n{_timestamp(cue['start'])} --> {_timestamp(cue['end'])}\n{display}\n")
        vtt.append(f"{_timestamp(cue['start'], '.')} --> {_timestamp(cue['end'], '.')}\n{display}\n")
    (directory / "subtitles.srt").write_text("\n".join(srt), encoding="utf-8")
    (directory / "subtitles.vtt").write_text("\n".join(vtt), encoding="utf-8")


def commit_metadata_manifest(directory: Path):
    """Explicit preparation only: sign rebuilt sidecars without touching audio."""
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["metadata_files"] = {name: _digest(directory / name) for name in METADATA_FILES}
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def repair_english_metadata(narration, audio_path):
    """Rebuild alignment/subtitles from signed original events, never synthesize."""
    directory = audio_path.parent
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("timing_source") != "WordBoundary":
        raise ValueError("English metadata needs original Edge WordBoundary events")
    for name, digest in manifest["files"].items():
        if Path(name).name != name or _digest(directory / name) != digest:
            raise ValueError(f"Cannot repair metadata: original {name} is missing or corrupt")
    with wave.open(str(audio_path), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()
    events = json.loads((directory / "boundaries.json").read_text(encoding="utf-8"))
    cues, _, _, words = align_word_boundaries(narration, events, duration)
    save_word_cues(audio_path, cues, words, model_name="edge-tts-WordBoundary",
                   language="en-US", source="edge-tts-WordBoundary")
    (directory / "cues.json").write_text(json.dumps(cues, ensure_ascii=False, indent=2), encoding="utf-8")
    write_subtitles(split_caption_cues(words), directory)
    commit_metadata_manifest(directory)
    return words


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


def _prepend_leading_silence(audio_path, boundaries, seconds):
    """Preparation only: copy PCM intact after silence and shift real events."""
    with wave.open(str(audio_path), "rb") as audio:
        parameters = audio.getparams()
        speech_frames = audio.getnframes()
        speech = audio.readframes(speech_frames)
    silence_frames = round(seconds * parameters.framerate)
    if parameters.sampwidth != 2 or silence_frames < 1:
        raise ValueError("Leading silence requires PCM16 audio and at least one silence sample")
    with wave.open(str(audio_path), "wb") as audio:
        audio.setparams(parameters)
        audio.writeframes(b"\x00" * silence_frames * parameters.nchannels * parameters.sampwidth)
        audio.writeframes(speech)
    ticks = round(silence_frames * 10_000_000 / parameters.framerate)
    shifted = [{**event, "offset": event["offset"] + ticks} for event in boundaries]
    metadata = {"version": 1, "seconds": silence_frames / parameters.framerate,
                "frames": silence_frames, "speech_frames_preserved": speech_frames,
                "speech_pcm_sha256": hashlib.sha256(speech).hexdigest(),
                "source_mp3_is_unpadded": True}
    return shifted, (silence_frames + speech_frames) / parameters.framerate, metadata


def _read_cache(narration: SceneNarration, settings: VoiceoverSettings, directory: Path,
                *, load_word_timing=True):
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest["cache_key"] != cache_key(narration, settings):
            return None
        if any(manifest.get(name) != getattr(settings, name)
               for name in ("voice", "rate", "language", "pitch", "volume")):
            return None
        if not isinstance(manifest["files"], dict):
            return None
        for filename, digest in manifest["files"].items():
            if Path(filename).name != filename or _digest(directory / filename) != digest:
                return None
        required = {"narration.wav", "narration.txt", "boundaries.json"}
        # Append-only revisions use lossless PCM copied from the original
        # recording. Their complete soundtrack deliberately has no re-encoded
        # MP3; the original and newly synthesized MP3s remain in their caches.
        if manifest.get("request_mode") != "append-only":
            required.add("narration.mp3")
        if not required.issubset(manifest["files"]):
            return None
        if (directory / "narration.txt").read_text(encoding="utf-8") != narration.text:
            return None
        with wave.open(str(directory / "narration.wav"), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
            if narration.leading_silence_seconds:
                silence = manifest.get("leading_silence", {})
                frames = round(narration.leading_silence_seconds * audio.getframerate())
                if (silence.get("version") != 1 or silence.get("frames") != frames or
                        silence.get("seconds") != frames / audio.getframerate() or
                        audio.getsampwidth() != 2):
                    return None
                prefix = audio.readframes(frames)
                if prefix != b"\x00" * frames * audio.getnchannels() * audio.getsampwidth():
                    return None
                speech_frames = audio.getnframes() - frames
                speech = audio.readframes(speech_frames)
                if (silence.get("speech_frames_preserved") != speech_frames or
                        silence.get("speech_pcm_sha256") != hashlib.sha256(speech).hexdigest()):
                    return None
        boundaries = json.loads((directory / "boundaries.json").read_text(encoding="utf-8"))
        if narration.leading_silence_seconds and any(
                event["offset"] < round(narration.leading_silence_seconds * 10_000_000)
                for event in boundaries):
            return None
        word_events = manifest.get("timing_source") == "WordBoundary"
        if word_events:
            cues, paragraphs, sentences, _ = align_word_boundaries(narration, boundaries, duration)
        else:
            raise ValueError("The English edition requires WordBoundary timing")
    except (OSError, ValueError, TypeError, KeyError, EOFError, wave.Error):
        return None
    # Rendering is strictly read-only. Broken sidecars must not trigger new
    # speech or silently repair a cache; explicit preparation can rebuild them.
    if load_word_timing:
        word_cues = load_word_cues(directory / "narration.wav", cues)
        if word_cues is None and word_events:
            raise FileNotFoundError(f"Missing English word alignment: {directory / 'word_timing.json'}. Run tools/prepare_captions.py")
        signed = manifest.get("metadata_files")
        if not isinstance(signed, dict) or not set(METADATA_FILES).issubset(signed):
            raise ValueError(f"Missing signed English subtitle metadata in {directory}. Run tools/prepare_captions.py --force")
        for name in METADATA_FILES:
            try:
                valid = _digest(directory / name) == signed[name]
            except OSError as exc:
                raise FileNotFoundError(f"Missing English metadata {directory / name}. Run tools/prepare_captions.py --force") from exc
            if not valid:
                raise ValueError(f"Corrupt English metadata {directory / name}. Run tools/prepare_captions.py --force")
        cues = split_caption_cues(word_cues)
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
    communicate = edge_tts.Communicate(tts_text(text), settings.voice, rate=settings.rate,
                                       pitch=settings.pitch, volume=settings.volume,
                                       boundary="WordBoundary")
    with target.open("wb") as audio:
        async for event in communicate.stream():
            if event["type"] == "audio":
                audio.write(event["data"])
            elif event["type"] == "WordBoundary":
                boundaries.append(event)
            elif event["type"] == "SentenceBoundary":
                raise ValueError("English synthesis requested WordBoundary but received sentence-only timing")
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
                        align_word_boundaries(part_narration, part_boundaries, part_duration)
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
        leading_silence = None
        if narration.leading_silence_seconds:
            boundaries, duration, leading_silence = _prepend_leading_silence(
                temporary / "narration.wav", boundaries, narration.leading_silence_seconds)
        cues, paragraphs, sentences, word_cues = align_word_boundaries(narration, boundaries, duration)
        save_word_cues(temporary / "narration.wav", cues, word_cues,
                       model_name="edge-tts-WordBoundary", language=settings.language,
                       source="edge-tts-WordBoundary")
        captions = split_caption_cues(word_cues)
        (temporary / "narration.txt").write_text(narration.text, encoding="utf-8")
        (temporary / "boundaries.json").write_text(json.dumps(boundaries, ensure_ascii=False, indent=2), encoding="utf-8")
        (temporary / "cues.json").write_text(json.dumps(cues, ensure_ascii=False, indent=2), encoding="utf-8")
        (temporary / "tts_text.txt").write_text(tts_text(narration.text), encoding="utf-8")
        write_subtitles(captions, temporary)
        manifest = {
            "cache_key": cache_key(narration, settings), "scene_id": narration.scene_id,
            "voice": settings.voice, "rate": settings.rate, "duration": duration,
            "language": settings.language, "pitch": settings.pitch, "volume": settings.volume,
            "edge_tts_version": edge_tts.__version__,
            "timing_source": "WordBoundary",
            "request_mode": "paragraphs" if paragraph_requests else "scene",
            "paragraphs": paragraphs, "sentences": sentences,
            "files": {name: _digest(temporary / name) for name in (
                "narration.mp3", "narration.wav", "narration.txt", "tts_text.txt", "boundaries.json")},
            "metadata_files": {name: _digest(temporary / name) for name in METADATA_FILES},
        }
        if leading_silence is not None:
            manifest["leading_silence"] = leading_silence
        (temporary / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        directory.mkdir(parents=True, exist_ok=True)
        for path in temporary.iterdir():
            if path.name != "manifest.json":
                path.replace(directory / path.name)
        # Commit the marker last; cache integrity checks reject partial updates.
        (temporary / "manifest.json").replace(directory / "manifest.json")
    return SceneVoiceover(directory / "narration.wav", duration, captions, paragraphs,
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


def prepare_cached_voiceover(scene_id, settings, *, paragraph_requests=False,
                             retries=1, on_error=None):
    """Explicit preparation: reuse cache, or synthesize with one bounded retry.

    Rendering never calls this function. The service already retries internally;
    one further attempt is allowed only for its temporary close-1006 error.
    Cached audio incurs neither a network request nor a throttle delay.
    """
    if retries not in (0, 1):
        raise ValueError("Application retries must be zero or one")
    for attempt in range(retries + 1):
        try:
            cached = ensure_voiceover(scene_id, replace(settings, enabled=False))
            if cached.audio_path is not None:
                return cached, False
            track = ensure_voiceover(scene_id, settings, paragraph_requests=paragraph_requests)
        except Exception as exc:
            service_drop = getattr(exc, "close_code", None) == 1006 or (
                type(exc).__name__ == "ConnectionClosedBeforeAudio" and "1006" in str(exc))
            retrying = service_drop and attempt < retries
            if on_error is not None:
                on_error(exc, attempt + 1, retrying)
            if not retrying:
                raise
            print("Temporary service close 1006; one retry after 10 seconds...", flush=True)
            time.sleep(SERVICE_RETRY_DELAY_SECONDS)
            continue
        time.sleep(REQUEST_PAUSE_SECONDS)
        return track, True


def timing_report(tracks: dict[int, SceneVoiceover], settings: VoiceoverSettings) -> dict:
    from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, load_video_timeline
    timeline = load_video_timeline()
    budget = float(timeline["target_total_seconds"])
    narrations = {number: narration for number, narration in load_narrations(settings.spec_path).items()
                  if number in ACTIVE_SCENE_IDS}
    tracks = {number: track for number, track in tracks.items() if number in narrations}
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
            "note": "Keep the approved video timeline; update allocations if measured speech does not fit." if significant else "",
        })
        expected_start += track.expected_duration
        actual_start += track.duration
    return {"voice": settings.voice, "rate": settings.rate,
            "language": settings.language, "pitch": settings.pitch, "volume": settings.volume,
            "expected_total_seconds": expected_start, "actual_total_seconds": actual_start,
            "spec_total_seconds": sum(narration.expected_duration for narration in narrations.values()),
            "missing_scenes": sorted(set(narrations) - set(tracks)),
            "exceeds_10_minutes": actual_start > 600,
            "target_total_seconds": budget,
            "exceeds_target_audio_budget": actual_start > budget,
            "timeline_policy": "video allocations define the budget; no postproduction time stretching",
            "scenes": rows}
