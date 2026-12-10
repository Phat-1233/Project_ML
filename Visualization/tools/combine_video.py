"""Join all silent scene renders without re-encoding their H264 video."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import uuid

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, load_video_timeline, video_segments
from mixup_visuals.chapters import CHAPTER_BY_KEY, clip_label

PRESETS = {
    "preview": (854, 480, 15, "480p15"),
    "production": (1920, 1080, 30, "1080p30"),
}


@dataclass(frozen=True)
class Source:
    scene: int | str
    path: Path
    frames: int


def codec_signature(video):
    codec = video.codec_context
    return codec.name, codec.width, codec.height, codec.pix_fmt, codec.extradata


def frame_count(seconds, fps):
    seconds = float(seconds)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Scene allocations must be positive and finite")
    count = round(seconds * fps)
    if abs(count / fps - seconds) > 1e-6:
        raise ValueError(f"Allocation {seconds}s does not fit the {fps}fps frame grid")
    return count


def discover_sources(directory, quality, timeline=None):
    """Require exactly one current silent render for every active scene."""
    directory = Path(directory).resolve()
    timeline = load_video_timeline() if timeline is None else timeline
    width, height, fps, _ = PRESETS[quality]
    allocations = timeline["scenes"]
    if set(allocations) != {str(scene) for scene in ACTIVE_SCENE_IDS}:
        raise ValueError("Timeline must include exactly all active scenes")
    expected = {key: frame_count(seconds, fps) for key, seconds in video_segments(timeline)}
    if abs(sum(expected.values()) / fps - float(timeline["target_total_seconds"])) > 1e-6:
        raise ValueError("Scene allocations do not match the timeline total")
    sources = {}
    signature = None
    for sidecar in sorted(directory.glob("*.render.json")):
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        scene = data.get("scene")
        if type(scene) not in (int, str) or scene not in expected:
            raise ValueError(f"{sidecar.name}: invalid scene ID {scene!r}")
        if isinstance(scene, str):
            chapter = CHAPTER_BY_KEY[scene]
            if (data.get("kind") != "chapter" or data.get("chapter") != chapter.number or
                    data.get("before_scene") != chapter.before_scene):
                raise ValueError(f"{scene}: invalid chapter identification metadata")
        if scene in sources:
            raise ValueError(f"Duplicate render metadata for {clip_label(scene)}")
        path = sidecar.with_name(sidecar.name.removesuffix(".render.json") + ".mp4")
        prefix = f"{scene}_" if isinstance(scene, str) else f"scene{scene:02d}_"
        if not path.name.startswith(prefix):
            raise ValueError(f"{sidecar.name}: filename and scene ID disagree")
        if (data.get("quality") != quality or data.get("frame_rate") != fps
                or data.get("silent_preflight") is not True
                or data.get("voiceover_enabled") is not False
                or data.get("subtitles_enabled") is not False):
            raise ValueError(f"{clip_label(scene)}: a silent {quality} render is required")
        if (frame_count(data["allocated_video_seconds"], fps) != expected[scene]
                or data.get("video_frames") != expected[scene]):
            raise ValueError(f"{clip_label(scene)}: stale allocation/frame metadata; render again")
        with av.open(str(path)) as movie:
            if len(movie.streams) != 1 or len(movie.streams.video) != 1:
                raise ValueError(f"{clip_label(scene)}: exactly one silent video stream is required")
            video = movie.streams.video[0]
            duration = float(video.duration * video.time_base) if video.duration is not None else None
            if (video.codec_context.name != "h264"
                    or (video.width, video.height) != (width, height)
                    or video.base_rate != fps or video.start_time != 0
                    or video.frames != expected[scene] or duration is None
                    or abs(duration - expected[scene] / fps) > 1 / fps):
                raise ValueError(f"{clip_label(scene)}: actual video does not match {quality} metadata")
            if abs(float(data["video_seconds"]) - duration) > 1e-6:
                raise ValueError(f"{clip_label(scene)}: stale movie duration metadata; render again")
            current_signature = codec_signature(video)
            if signature is not None and current_signature != signature:
                raise ValueError(f"{clip_label(scene)}: H264 parameters differ; render all scenes at one quality")
            signature = current_signature
        sources[scene] = Source(scene, path, expected[scene])
    missing = sorted(set(expected) - sources.keys(), key=str)
    if missing:
        raise FileNotFoundError(f"Missing {quality} renders for active scenes: {missing}")
    return [sources[scene] for scene in expected]


def copy_packets(sources, output, stream, fps):
    """Restore Manim's small container-tick drift to the exact frame grid."""
    time_base = Fraction(stream.time_base)
    ticks = Fraction(1, fps) / time_base
    if ticks.denominator != 1:
        raise ValueError("Output time base cannot represent the selected frame rate")
    offset, previous_dts = 0, None
    signature = None
    for source in sources:
        with av.open(str(source.path)) as movie:
            video = movie.streams.video[0]
            current_signature = codec_signature(video)
            if signature is not None and current_signature != signature:
                raise ValueError(f"{clip_label(source.scene)}: H264 parameters changed during combination")
            signature = current_signature
            seen = set()
            for packet in movie.demux(video):
                if packet.dts is None:
                    continue
                if packet.pts is None or (not seen and not packet.is_keyframe):
                    raise ValueError(f"{clip_label(source.scene)}: missing timestamps or opening keyframe")
                base = Fraction(packet.time_base)
                frame = round(packet.pts * base * fps)
                decode_frame = round(packet.dts * base * fps)
                tolerance = Fraction(1, fps * 10)
                if (abs(packet.pts * base - Fraction(frame, fps)) > tolerance
                        or abs(packet.dts * base - Fraction(decode_frame, fps)) > tolerance
                        or frame in seen or not 0 <= frame < source.frames):
                    raise ValueError(f"{clip_label(source.scene)}: irregular or duplicate video frames")
                seen.add(frame)
                packet.pts = (offset + frame) * int(ticks)
                packet.dts = (offset + decode_frame) * int(ticks)
                packet.duration = int(ticks)
                packet.time_base = time_base
                packet.stream = stream
                if previous_dts is not None and packet.dts <= previous_dts:
                    raise ValueError("Non-monotonic decoding timestamps between scenes")
                previous_dts = packet.dts
                output.mux(packet)
            if seen != set(range(source.frames)):
                raise ValueError(f"{clip_label(source.scene)}: missing video frames")
        offset += source.frames


def validate_output(path, quality, expected_frames):
    width, height, fps, _ = PRESETS[quality]
    with av.open(str(path)) as movie:
        if len(movie.streams) != 1 or len(movie.streams.video) != 1:
            raise ValueError("Combined output must contain exactly one silent video stream")
        video = movie.streams.video[0]
        if (video.codec_context.name != "h264" or (video.width, video.height) != (width, height)
                or video.frames != expected_frames or video.average_rate != fps
                or video.start_time != 0 or video.duration is None
                or abs(float(video.duration * video.time_base) - expected_frames / fps) > 1e-6):
            raise ValueError("Combined output failed frame-count, duration or quality validation")
        seen, previous_dts = set(), None
        for packet in movie.demux(video):
            if packet.dts is None:
                continue
            if previous_dts is not None and packet.dts <= previous_dts:
                raise ValueError("Combined output has non-monotonic decoding timestamps")
            position = Fraction(packet.pts) * packet.time_base * fps
            if position.denominator != 1 or int(position) in seen:
                raise ValueError("Combined output has irregular frame timestamps")
            seen.add(int(position))
            previous_dts = packet.dts
        if seen != set(range(expected_frames)):
            raise ValueError("Combined output has missing or extra video frames")


def combine(sources, destination, quality, *, force=False, timeline=None):
    """Publish only a validated temporary output; never replace a source file."""
    timeline = load_video_timeline() if timeline is None else timeline
    segments = video_segments(timeline)
    if [source.scene for source in sources] != [key for key, _ in segments]:
        raise ValueError("Combination requires all active scenes in timeline order")
    if [source.frames for source in sources] != [frame_count(seconds, PRESETS[quality][2]) for _, seconds in segments]:
        raise ValueError("Combination requires current frame allocations for every clip")
    destination = Path(destination).resolve()
    if destination.suffix.lower() != ".mp4":
        raise ValueError("Output must be an .mp4 file")
    if destination in {source.path.resolve() for source in sources}:
        raise ValueError("Output cannot replace a source scene")
    if destination.exists() and not force:
        raise FileExistsError(f"Output exists: {destination}. Use --force to replace it")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(f".{destination.stem}.combine-{uuid.uuid4().hex}.mp4")
    fps = PRESETS[quality][2]
    total_frames = sum(source.frames for source in sources)
    try:
        with av.open(str(sources[0].path)) as first, av.open(str(staging), "w", format="mp4") as output:
            stream = output.add_stream_from_template(first.streams.video[0])
            stream.time_base = Fraction(1, fps * 1024)
            copy_packets(sources, output, stream, fps)
        validate_output(staging, quality, total_frames)
        if force:
            staging.replace(destination)
        else:
            staging.rename(destination)
        return {"path": str(destination), "frames": total_frames, "seconds": total_frames / fps,
                "quality": quality, "frame_rate": fps}
    finally:
        if staging.exists():
            staging.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", choices=PRESETS, default="preview")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    directory = args.input_dir or ROOT / "media/english_preflight/videos" / PRESETS[args.quality][3]
    destination = args.output or ROOT / "media" / f"mixup_{args.quality}.mp4"
    sources = discover_sources(directory, args.quality)
    result = combine(sources, destination, args.quality, force=args.force)
    print(f"{result['path']}: {result['frames']} frames; {result['seconds']:.3f}s; "
          f"{result['frame_rate']}fps; silent H264 stream copy")


if __name__ == "__main__":
    main()
