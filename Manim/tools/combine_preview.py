"""Join active narrated English scenes at preview or production quality.

H264 packets are copied without image re-encoding. Rendered AAC is decoded,
silence-padded per video allocation, and encoded once as a continuous AAC track;
speech is never stretched. This avoids accumulating per-scene encoder gaps.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import av
import numpy as np

from mixup_visuals.voiceover import VoiceoverSettings, ensure_voiceover, write_subtitles
from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, load_video_timeline, video_segments
from mixup_visuals.chapters import CHAPTER_BY_KEY, clip_label

FPS = 15
SAMPLE_RATE = 48000
PRESETS = {
    "preview": (854, 480, 15, "480p15"),
    "production": (1920, 1080, 30, "1080p30"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Source:
    scene: int | str
    path: Path
    metadata: dict
    frames: int
    track: object
    cues: list


def parse_srt(path):
    def seconds(value):
        hours, minutes, remainder = value.replace(",", ".").split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(remainder)

    cues = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").strip()):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].isdigit() or " --> " not in lines[1]:
            raise ValueError(f"Malformed SRT block in {path}")
        start, end = lines[1].split(" --> ")
        cue = {"start": seconds(start), "end": seconds(end), "text": "\n".join(lines[2:])}
        if not (0 <= cue["start"] < cue["end"]) or (cues and cue["start"] < cues[-1]["end"] - 0.001):
            raise ValueError(f"Invalid or overlapping subtitle times in {path}")
        cues.append(cue)
    if not cues:
        raise ValueError(f"No subtitle cues in {path}")
    return cues


def load_source(path, settings, *, expected_scene=None, allocated_seconds=None,
                quality="preview"):
    width, height, fps, profile = PRESETS[quality]
    path = Path(path).resolve()
    metadata_path = path.with_suffix(".render.json")
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    scene = data["scene"]
    if isinstance(scene, str):
        return load_chapter_source(path, data, expected_scene=expected_scene,
                                   allocated_seconds=allocated_seconds, quality=quality)
    if expected_scene is not None and scene != expected_scene:
        raise ValueError(f"{path}: wrong scene {scene}, expected {expected_scene}")
    for name in ("voice", "rate", "pitch", "volume"):
        if data.get(name) != getattr(settings, name):
            raise ValueError(f"Scene {scene:02d}: stale {name} in render metadata")
    if (data.get("quality") != quality or data.get("frame_rate") != fps or
            data.get("silent_preflight") or not data.get("voiceover_enabled") or
            not data.get("subtitles_enabled")):
        raise ValueError(f"Scene {scene:02d}: an English narrated {profile} {quality} render is required")
    allocated = float(data["allocated_video_seconds"])
    if allocated_seconds is not None and abs(allocated - allocated_seconds) > 1e-6:
        raise ValueError(f"Scene {scene:02d}: video allocation is stale; render again")
    frames = round(allocated * fps)
    if abs(frames / fps - allocated) > 1e-6 or frames != data["video_frames"]:
        raise ValueError(f"Scene {scene:02d}: allocation and frame count disagree")
    track = ensure_voiceover(scene, settings, allow_synthesis=False)
    if track.audio_path is None or Path(data["audio_path"]).resolve() != track.audio_path.resolve():
        raise ValueError(f"Scene {scene:02d}: render references a different voiceover cache")
    if abs(data["audio_seconds"] - track.duration) > 1 / 24000 or track.duration > allocated + 1e-6:
        raise ValueError(f"Scene {scene:02d}: narration does not fit the approved video allocation")
    for suffix in (".srt", ".vtt"):
        if path.with_suffix(suffix).read_bytes() != track.audio_path.with_name("subtitles" + suffix).read_bytes():
            raise ValueError(f"Scene {scene:02d}: subtitle sidecar differs from its audio cache")
    cues = parse_srt(path.with_suffix(".srt"))
    if len(cues) != data["subtitle_cues"] or cues[-1]["end"] > allocated + 0.001:
        raise ValueError(f"Scene {scene:02d}: subtitle count or ending is invalid")
    with av.open(str(path)) as movie:
        if len(movie.streams.video) != 1 or len(movie.streams.audio) != 1:
            raise ValueError(f"Scene {scene:02d}: one video and one audio stream are required")
        video, audio = movie.streams.video[0], movie.streams.audio[0]
        if ((video.width, video.height) != (width, height) or video.codec_context.name != "h264" or
                video.base_rate != fps or
                video.frames != frames or video.start_time != 0 or
                abs(float(video.duration * video.time_base) - allocated) > 1 / fps):
            raise ValueError(f"Scene {scene:02d}: actual video stream is not the expected {profile} {quality} render")
        if abs(data["video_seconds"] - float(video.duration * video.time_base)) > 1e-6:
            raise ValueError(f"Scene {scene:02d}: render duration metadata differs from the movie")
        if audio.codec_context.name != "aac" or audio.start_time != 0:
            raise ValueError(f"Scene {scene:02d}: expected zero-origin AAC soundtrack")
    return Source(scene, path, data, frames, track, cues)


def load_chapter_source(path, data, *, expected_scene=None, allocated_seconds=None, quality="preview"):
    """Chapter video has no audio/caption assets; combination inserts silence."""
    key = data["scene"]
    if key not in CHAPTER_BY_KEY or (expected_scene is not None and key != expected_scene):
        raise ValueError(f"{path}: unexpected chapter key {key!r}")
    chapter = CHAPTER_BY_KEY[key]
    width, height, fps, _ = PRESETS[quality]
    if (data.get("kind") != "chapter" or data.get("chapter") != chapter.number or
            data.get("before_scene") != chapter.before_scene or data.get("quality") != quality or
            data.get("frame_rate") != fps or data.get("voiceover_enabled") is not False or
            data.get("subtitles_enabled") is not False or data.get("subtitle_cues") != 0 or
            data.get("audio_path") is not None or data.get("audio_seconds") is not None):
        raise ValueError(f"{key}: current visual-only {quality} chapter metadata is required")
    allocated = float(data["allocated_video_seconds"])
    if (allocated != chapter.seconds or
            (allocated_seconds is not None and abs(allocated - allocated_seconds) > 1e-6)):
        raise ValueError(f"{key}: chapter duration is stale")
    frames = round(allocated * fps)
    with av.open(str(path)) as movie:
        if len(movie.streams) != 1 or len(movie.streams.video) != 1:
            raise ValueError(f"{key}: exactly one silent video stream is required")
        video = movie.streams.video[0]
        if (video.codec_context.name != "h264" or (video.width, video.height) != (width, height) or
                video.base_rate != fps or video.start_time != 0 or video.frames != frames or
                data.get("video_frames") != frames or video.duration is None or
                abs(float(video.duration * video.time_base) - allocated) > 1 / fps or
                abs(data["video_seconds"] - float(video.duration * video.time_base)) > 1e-6):
            raise ValueError(f"{key}: chapter video differs from its duration/quality metadata")
    return Source(key, path, data, frames, None, [])


def discover_sources(directory, settings, timeline_path, *, quality="preview"):
    timeline = load_video_timeline(timeline_path)
    allocations = dict(video_segments(timeline))
    paths = {}
    for metadata_path in directory.glob("*.render.json"):
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        scene = data.get("scene")
        if scene not in allocations:
            continue
        if scene in paths:
            raise ValueError(f"Duplicate render metadata for {clip_label(scene)}")
        paths[scene] = metadata_path.with_name(metadata_path.name.removesuffix(".render.json") + ".mp4")
    missing = sorted(set(allocations) - paths.keys(), key=str)
    if missing:
        raise FileNotFoundError(f"Missing English {quality} renders for active scenes: {missing}.")
    return [load_source(paths[scene], settings, expected_scene=scene,
                        allocated_seconds=allocations[scene], quality=quality)
            for scene in allocations]


def codec_signature(video):
    return (video.codec_context.name, video.width, video.height,
            video.codec_context.pix_fmt, video.codec_context.extradata)


def video_packets(sources, output_stream, time_base, *, fps=FPS):
    offset_frames = 0
    ticks_per_frame = Fraction(1, fps) / time_base
    if ticks_per_frame.denominator != 1:
        raise ValueError(f"Video time base cannot represent the exact {fps}fps frame grid")
    step = int(ticks_per_frame)
    expected_signature = None
    for source in sources:
        with av.open(str(source.path)) as movie:
            video = movie.streams.video[0]
            if video.base_rate != fps:
                raise ValueError(f"{clip_label(source.scene)}: frame rate differs from selected {fps}fps quality")
            signature = codec_signature(video)
            if expected_signature is not None and signature != expected_signature:
                raise ValueError(f"{clip_label(source.scene)}: H264 parameters differ; stream copy is unsafe")
            expected_signature = signature
            seen = set()
            previous_dts = None
            for packet in movie.demux(video):
                if packet.dts is None:
                    continue
                source_base = Fraction(packet.time_base)
                frame_index = round(packet.pts * source_base * fps)
                dts_index = round(packet.dts * source_base * fps)
                # Manim's beat concatenation can accumulate container ticks
                # (e.g. 55/15360s at 30fps). Allow up to a quarter-frame of
                # drift, safely below the half-frame rounding boundary, while
                # still rejecting missing/duplicate frames and invalid decode order.
                tolerance = Fraction(1, fps * 4)
                if (abs(Fraction(packet.pts) * source_base - Fraction(frame_index, fps)) > tolerance or
                        abs(Fraction(packet.dts) * source_base - Fraction(dts_index, fps)) > tolerance or
                        frame_index in seen):
                    raise ValueError(f"{clip_label(source.scene)}: irregular video packet timestamps")
                seen.add(frame_index)
                packet.pts = (offset_frames + frame_index) * step
                packet.dts = (offset_frames + dts_index) * step
                packet.duration = step
                packet.time_base = time_base
                packet.stream = output_stream
                if previous_dts is not None and packet.dts <= previous_dts:
                    raise ValueError("Non-monotonic H264 decoding timestamps")
                previous_dts = packet.dts
                yield packet
            if seen != set(range(source.frames)):
                raise ValueError(f"{clip_label(source.scene)}: missing or extra video frames")
        offset_frames += source.frames


def scene_audio(source, *, fps=FPS):
    if source.scene in CHAPTER_BY_KEY:
        samples = source.frames * SAMPLE_RATE // fps
        return np.zeros((2, samples), dtype=np.float32), {
            "decoded_samples": 0, "silence_padding_samples": samples,
            "discarded_aac_padding_samples": 0, "visual_only_chapter": True,
        }
    chunks = []
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=SAMPLE_RATE)
    with av.open(str(source.path)) as movie:
        for frame in movie.decode(audio=0):
            chunks.extend(part.to_ndarray() for part in resampler.resample(frame))
        chunks.extend(part.to_ndarray() for part in resampler.resample(None))
    pcm = np.concatenate(chunks, axis=1)
    samples = source.frames * SAMPLE_RATE // fps
    discarded = max(0, pcm.shape[1] - samples)
    if discarded and np.max(np.abs(pcm[:, samples:])) > 1e-4:
        raise ValueError(f"Scene {source.scene:02d}: non-silent AAC extends beyond its video allocation")
    padded = max(0, samples - pcm.shape[1])
    pcm = np.pad(pcm[:, :samples], ((0, 0), (0, padded)))
    return pcm, {"decoded_samples": pcm.shape[1] - padded + discarded,
                 "silence_padding_samples": padded, "discarded_aac_padding_samples": discarded}


def audio_packets(sources, output_stream, audit, *, fps=FPS):
    position = 0
    total_samples = sum(source.frames for source in sources) * SAMPLE_RATE // fps

    def timed(packets):
        for packet in packets:
            if packet.pts is None:
                raise ValueError("Encoded AAC packet has no timestamp")
            packet.duration = min(packet.duration, total_samples - packet.pts)
            if packet.duration > 0:
                yield packet

    for source in sources:
        pcm, details = scene_audio(source, fps=fps)
        audit.append({"scene": source.scene, "start_sample": position,
                      "allocated_samples": pcm.shape[1], **details})
        for left in range(0, pcm.shape[1], 4096):
            chunk = np.ascontiguousarray(pcm[:, left:left + 4096], dtype=np.float32)
            frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
            frame.sample_rate = SAMPLE_RATE
            frame.time_base = Fraction(1, SAMPLE_RATE)
            frame.pts = position + left
            yield from timed(output_stream.encode(frame))
        position += pcm.shape[1]
    yield from timed(output_stream.encode(None))


def mux_ordered(output, generators):
    active = [(index, next(generator, None)) for index, generator in enumerate(generators)]
    while any(packet is not None for _, packet in active):
        index, packet = min((item for item in active if item[1] is not None),
                            key=lambda item: item[1].dts * Fraction(item[1].time_base))
        output.mux(packet)
        active[index] = (index, next(generators[index], None))


def probe(path):
    with av.open(str(path)) as movie:
        video, audio = movie.streams.video[0], movie.streams.audio[0]
        info = {"video_codec": video.codec_context.name, "audio_codec": audio.codec_context.name,
                "width": video.width, "height": video.height,
                "video_frames": video.frames, "video_seconds": float(video.duration * video.time_base),
                "frame_rate": float(video.average_rate), "audio_seconds": float(audio.duration * audio.time_base),
                "audio_sample_rate": audio.codec_context.sample_rate, "streams": len(movie.streams)}
        video_packets_count = 0
        previous = {}
        for packet in movie.demux():
            if packet.dts is None:
                continue
            stream_id = packet.stream.index
            if stream_id in previous and packet.dts <= previous[stream_id]:
                raise ValueError("Combined stream has non-monotonic packet timestamps")
            previous[stream_id] = packet.dts
            video_packets_count += packet.stream.type == "video"
        info["video_packets"] = video_packets_count
        return info


def combine(sources, destination, settings, *, experiment=False, force=False,
            timeline_path=None, quality="preview"):
    width, height, fps, profile = PRESETS[quality]
    if any(source.metadata.get("quality", quality) != quality or
           source.metadata.get("frame_rate", fps) != fps for source in sources):
        raise ValueError("All source renders must match the selected quality and frame rate")
    total_frames = sum(source.frames for source in sources)
    if not experiment:
        timeline = load_video_timeline(timeline_path)
        segments = video_segments(timeline)
        if [source.scene for source in sources] != [key for key, _ in segments]:
            raise ValueError("Final combination requires all active scenes in timeline order with current allocations")
        expected_frames = {key: round(seconds * fps) for key, seconds in segments}
        if (any(source.frames != expected_frames[source.scene] for source in sources) or
                abs(total_frames / fps - float(timeline["target_total_seconds"])) > 1e-6):
            raise ValueError("Final combination requires all active scenes in timeline order with current allocations")
    destination = destination.resolve()
    outputs = [destination, destination.with_suffix(".srt"), destination.with_suffix(".vtt"),
               destination.with_suffix(".combine.json")]
    if not force and any(path.exists() for path in outputs):
        raise FileExistsError("Combined output exists; pass --force to replace this generated video")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / (".combine-" + uuid.uuid4().hex)
    staging.mkdir()
    staged_movie = staging / "combined.mp4"
    audio_audit = []
    try:
        with av.open(str(sources[0].path)) as first, av.open(str(staged_movie), "w", format="mp4") as output:
            video = output.add_stream_from_template(first.streams.video[0])
            video.time_base = Fraction(first.streams.video[0].time_base)
            audio = output.add_stream("aac", rate=SAMPLE_RATE)
            audio.layout = "stereo"
            audio.bit_rate = 192000
            mux_ordered(output, [iter(video_packets(sources, video, Fraction(video.time_base), fps=fps)),
                                 iter(audio_packets(sources, audio, audio_audit, fps=fps))])
        measured = probe(staged_movie)
        duration = total_frames / fps
        if (measured["video_frames"] != total_frames or measured["video_packets"] != total_frames or
                (measured["width"], measured["height"]) != (width, height) or
                measured["frame_rate"] != fps or
                abs(measured["video_seconds"] - duration) > 1e-6 or
                abs(measured["audio_seconds"] - duration) > 1 / SAMPLE_RATE or
                measured["streams"] != 2):
            raise ValueError(f"Combined {quality} video failed duration/frame/stream validation: {measured}")
        cues, rows, offset_frames = [], [], 0
        for source in sources:
            offset = offset_frames / fps
            cues.extend({**cue, "start": cue["start"] + offset, "end": cue["end"] + offset}
                        for cue in source.cues)
            rows.append({"scene": source.scene, "movie_path": str(source.path),
                         "movie_sha256": digest(source.path), "start_seconds": offset,
                         "video_seconds": source.frames / fps, "video_frames": source.frames,
                         "audio_path": str(source.track.audio_path) if source.track is not None else None,
                         "audio_sha256": digest(source.track.audio_path) if source.track is not None else None,
                         "render_metadata_sha256": digest(source.path.with_suffix(".render.json"))})
            offset_frames += source.frames
        write_subtitles(cues, staging)
        report = {"mode": "two-copy experiment" if experiment else f"final active-scene {quality}",
                  "quality": "480p15 preview only" if quality == "preview" else "1080p30 production",
                  "voice": settings.voice, "rate": settings.rate,
                  "language": settings.language, "pitch": settings.pitch, "volume": settings.volume,
                  "total_seconds": duration, "probe": measured, "sources": rows,
                  "subtitle_cues": len(cues), "audio_placement": audio_audit,
                  "video_encoding": f"H264 packet stream copy; exact {fps}fps frame grid",
                  "audio_encoding": "one continuous AAC stream; unchanged speech pace; silence padded to video allocations",
                  "visual_review": "not performed by combination tool", "listening_review": "not performed"}
        staged_report = staging / "combined.json"
        staged_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        for source, target in zip([staged_movie, staging / "subtitles.srt", staging / "subtitles.vtt", staged_report], outputs):
            source.replace(target)
        return report
    finally:
        for path in staging.iterdir():
            path.unlink()
        staging.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", choices=PRESETS, default="preview")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeline", type=Path, default=ROOT / "scripts/english_timeline.json")
    parser.add_argument("--voiceover-config", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--experiment-repeat", type=Path,
                        help="Validate joining two copies of one existing English render; never labels it the final video")
    args = parser.parse_args()
    settings = VoiceoverSettings.load(args.voiceover_config)
    if not settings.enabled or not settings.subtitles:
        parser.error("The combined English video requires voiceover and subtitles enabled")
    directory = args.input_dir or ROOT / "media/english/videos" / PRESETS[args.quality][3]
    destination = args.output or ROOT / f"media/english/mixup_english_{args.quality}.mp4"
    if args.experiment_repeat:
        sources = [load_source(args.experiment_repeat, settings, quality=args.quality)] * 2
        if args.output is None:
            destination = ROOT / "media/english/combination_experiment/scene_twice.mp4"
    else:
        sources = discover_sources(directory, settings, args.timeline, quality=args.quality)
    report = combine(sources, destination, settings, experiment=bool(args.experiment_repeat),
                     force=args.force, timeline_path=args.timeline, quality=args.quality)
    print(f"{destination}: {report['probe']['video_frames']} frames; "
          f"video {report['probe']['video_seconds']:.3f}s; audio {report['probe']['audio_seconds']:.3f}s; "
          f"{report['probe']['streams']} streams")


if __name__ == "__main__":
    main()
