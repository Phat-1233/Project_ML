"""A short soundtrack must not move the following scene's audio/subtitles early."""

from fractions import Fraction
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import av
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import combine_preview as combine


def make_short_soundtrack_movie(path, video_seconds=2, audio_seconds=1, quality="preview"):
    """Independent video/audio lengths reproduce real scene-join gaps."""
    width, height, fps, _ = combine.PRESETS[quality]
    with av.open(str(path), "w") as movie:
        video = movie.add_stream("libx264", rate=fps)
        video.width, video.height, video.pix_fmt = width, height, "yuv420p"
        video.options = {"preset": "ultrafast", "crf": "35"}
        audio = movie.add_stream("aac", rate=48000)
        audio.layout = "stereo"
        for index in range(round(video_seconds * fps)):
            rgb = np.full((height, width, 3), (index * 7) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, fps)
            for packet in video.encode(frame):
                movie.mux(packet)
        for packet in video.encode(None):
            movie.mux(packet)
        samples = np.arange(round(audio_seconds * 48000))
        tone = (0.2 * np.sin(2 * np.pi * 440 * samples / 48000)).astype(np.float32)
        for left in range(0, len(tone), 4096):
            part = np.stack([tone[left:left + 4096], tone[left:left + 4096]])
            frame = av.AudioFrame.from_ndarray(part, format="fltp", layout="stereo")
            frame.sample_rate, frame.time_base, frame.pts = 48000, Fraction(1, 48000), left
            for packet in audio.encode(frame):
                movie.mux(packet)
        for packet in audio.encode(None):
            movie.mux(packet)


def packet_payloads(path):
    with av.open(str(path)) as movie:
        return [bytes(packet) for packet in movie.demux(video=0) if packet.dts is not None]


@pytest.mark.parametrize("video_seconds,audio_seconds,quality", [
    (2, 1, "preview"), (21, 20.904, "preview"), (2, 1, "production"),
])
def test_join_preserves_h264_packets_and_places_audio_and_subtitles_on_video_clock(tmp_path, video_seconds, audio_seconds, quality):
    width, height, fps, _ = combine.PRESETS[quality]
    source_path = tmp_path / "source.mp4"
    make_short_soundtrack_movie(source_path, video_seconds, audio_seconds, quality)
    source_path.with_suffix(".render.json").write_text(json.dumps({"scene": 1}), encoding="utf-8")
    audio_reference = tmp_path / "original-pcm.wav"
    audio_reference.write_bytes(b"original source reference")
    source = combine.Source(1, source_path, {"quality": quality, "frame_rate": fps}, video_seconds * fps,
                            SimpleNamespace(audio_path=audio_reference),
                            [{"start": 0.1, "end": 0.8, "text": "An English phrase."}])
    output = tmp_path / "joined.mp4"
    report = combine.combine([source, source], output, combine.VoiceoverSettings(), experiment=True, quality=quality)
    assert report["probe"]["video_frames"] == report["probe"]["video_packets"] == video_seconds * fps * 2
    assert (report["probe"]["width"], report["probe"]["height"]) == (width, height)
    assert report["probe"]["frame_rate"] == fps
    assert report["probe"]["video_seconds"] == report["probe"]["audio_seconds"] == video_seconds * 2
    assert report["probe"]["streams"] == 2
    assert packet_payloads(output) == packet_payloads(source_path) * 2
    with av.open(str(output)) as movie:
        assert sum(1 for _ in movie.decode(video=0)) == video_seconds * fps * 2
    with av.open(str(output)) as movie:
        pcm = np.concatenate([frame.to_ndarray() for frame in movie.decode(audio=0)], axis=1)[0]

    def rms(start, end):
        return np.sqrt(np.mean(pcm[round(start * 48000):round(end * 48000)] ** 2))

    assert rms(0.2, 0.8) > 0.05
    gap = video_seconds - audio_seconds
    assert rms(audio_seconds + gap * 0.6, audio_seconds + gap * 0.9) < 0.001
    assert rms(video_seconds + 0.2, video_seconds + 0.8) > 0.05
    assert rms(video_seconds + audio_seconds + gap * 0.6,
               video_seconds + audio_seconds + gap * 0.9) < 0.001
    cues = combine.parse_srt(output.with_suffix(".srt"))
    assert [cue["start"] for cue in cues] == [0.1, video_seconds + 0.1]
    assert [row["start_seconds"] for row in report["sources"]] == [0, video_seconds]
    assert report["audio_placement"][1]["start_sample"] == video_seconds * 48000
    assert report["mode"] == "two-copy experiment"


def test_final_combine_refuses_partial_scene_sets_before_creating_output(tmp_path):
    with pytest.raises(ValueError, match="all active scenes"):
        combine.combine([], tmp_path / "final.mp4", combine.VoiceoverSettings())
    assert not (tmp_path / "final.mp4").exists()


def test_loader_rejects_stale_rate_before_reading_audio(tmp_path):
    path = tmp_path / "scene01.mp4"
    settings = combine.VoiceoverSettings()
    path.with_suffix(".render.json").write_text(json.dumps({
        "scene": 1, "voice": settings.voice, "rate": "+20%",
        "pitch": settings.pitch, "volume": settings.volume,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="stale rate"):
        combine.load_source(path, settings)


@pytest.mark.parametrize("render_quality,requested_quality", [
    ("preview", "production"), ("production", "preview"),
])
def test_loader_rejects_other_quality_before_reading_audio(tmp_path, render_quality, requested_quality):
    path = tmp_path / "scene01.mp4"
    settings = combine.VoiceoverSettings()
    path.with_suffix(".render.json").write_text(json.dumps({
        "scene": 1, "voice": settings.voice, "rate": settings.rate,
        "pitch": settings.pitch, "volume": settings.volume,
        "quality": render_quality, "frame_rate": combine.PRESETS[render_quality][2],
        "silent_preflight": False, "voiceover_enabled": True, "subtitles_enabled": True,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match=f"{requested_quality} render is required"):
        combine.load_source(path, settings, quality=requested_quality)


def test_combine_refuses_mixed_quality_before_creating_output(tmp_path):
    sources = [combine.Source(1, tmp_path / "source.mp4",
                              {"quality": "preview", "frame_rate": 15},
                              30, None, [])]
    with pytest.raises(ValueError, match="selected quality"):
        combine.combine(sources, tmp_path / "production.mp4", combine.VoiceoverSettings(),
                        experiment=True, quality="production")
    assert not (tmp_path / "production.mp4").exists()


@pytest.mark.parametrize("quality", ["preview", "production"])
def test_loader_accepts_manim_container_tick_drift_at_selected_base_rate(tmp_path, monkeypatch, quality):
    width, height, fps, _ = combine.PRESETS[quality]
    path = tmp_path / "scene01.mp4"
    cache = tmp_path / "cache"
    cache.mkdir()
    settings = combine.VoiceoverSettings()
    audio_path = cache / "narration.wav"
    for suffix, text in ((".srt", "1\n00:00:00,100 --> 00:00:00,800\nEnglish phrase.\n"),
                         (".vtt", "WEBVTT\n")):
        path.with_suffix(suffix).write_text(text, encoding="utf-8")
        (cache / ("subtitles" + suffix)).write_text(text, encoding="utf-8")
    duration_ticks = 2 * 15360 - 1
    time_base = Fraction(1, 15360)
    path.with_suffix(".render.json").write_text(json.dumps({
        "scene": 1, "voice": settings.voice, "rate": settings.rate,
        "pitch": settings.pitch, "volume": settings.volume,
        "quality": quality, "frame_rate": fps, "silent_preflight": False,
        "voiceover_enabled": True, "subtitles_enabled": True,
        "allocated_video_seconds": 2, "video_frames": fps * 2,
        "audio_path": str(audio_path), "audio_seconds": 1,
        "subtitle_cues": 1, "video_seconds": float(duration_ticks * time_base),
    }), encoding="utf-8")
    video = SimpleNamespace(width=width, height=height, frames=fps * 2,
                            base_rate=Fraction(fps), average_rate=Fraction(fps * 2 * 15360, duration_ticks),
                            start_time=0, duration=duration_ticks, time_base=time_base,
                            codec_context=SimpleNamespace(name="h264"))
    audio = SimpleNamespace(start_time=0, codec_context=SimpleNamespace(name="aac"))
    monkeypatch.setattr(combine, "ensure_voiceover", lambda *a, **kw:
                        SimpleNamespace(audio_path=audio_path, duration=1))
    monkeypatch.setattr(combine.av, "open", lambda *a, **kw:
                        nullcontext(SimpleNamespace(streams=SimpleNamespace(video=[video], audio=[audio]))))
    loaded = combine.load_source(path, settings, quality=quality, allocated_seconds=2)
    assert loaded.frames == fps * 2


@pytest.mark.parametrize("fps", [15, 30])
def test_video_packets_restores_accumulated_drift_with_b_frames_and_scene_offsets(monkeypatch, fps):
    time_base = Fraction(1, 15360)
    step = 15360 // fps
    # Presentation order differs from decoding order for H264 B-frames.
    presentation = [0, 3, 1, 2, 6, 4, 5]
    video = SimpleNamespace(base_rate=fps, width=1920, height=1080,
                            codec_context=SimpleNamespace(name="h264", pix_fmt="yuv420p", extradata=b"h264"))

    def open_movie(*args):
        def demux(stream):
            for index, frame in enumerate(presentation):
                # Reproduce Scene 01's accumulated 55-tick drift after a join.
                drift = -55 if index >= 4 else 0
                yield SimpleNamespace(pts=frame * step + drift,
                                      dts=(index - 2) * step + drift, time_base=time_base)

        return nullcontext(SimpleNamespace(streams=SimpleNamespace(video=[video]), demux=demux))

    monkeypatch.setattr(combine.av, "open", open_movie)
    source = combine.Source(1, Path("scene01.mp4"), {}, len(presentation), None, [])
    stream = object()
    packets = list(combine.video_packets([source, source], stream, time_base, fps=fps))
    assert [packet.pts for packet in packets] == [
        (offset + frame) * step for offset in (0, 7) for frame in presentation
    ]
    assert [packet.dts for packet in packets] == [index * step for index in range(-2, 12)]
    assert all(packet.duration == step and packet.stream is stream for packet in packets)


@pytest.mark.parametrize("timestamps,frames,error", [
    ([0, 512, 1024 - 200], 3, "irregular video packet timestamps"),
    ([0, 512, 512 - 55], 3, "irregular video packet timestamps"),
    ([0, 1024], 3, "missing or extra video frames"),
    ([0, 512, 1024], 2, "missing or extra video frames"),
])
def test_video_packets_still_rejects_excessive_drift_and_missing_or_duplicate_frames(
        monkeypatch, timestamps, frames, error):
    time_base = Fraction(1, 15360)
    video = SimpleNamespace(base_rate=30, width=1920, height=1080,
                            codec_context=SimpleNamespace(name="h264", pix_fmt="yuv420p", extradata=b"h264"))
    packets = [SimpleNamespace(pts=value, dts=value, time_base=time_base) for value in timestamps]
    monkeypatch.setattr(combine.av, "open", lambda *args: nullcontext(SimpleNamespace(
        streams=SimpleNamespace(video=[video]), demux=lambda stream: iter(packets))))
    source = combine.Source(1, Path("scene01.mp4"), {}, frames, None, [])
    with pytest.raises(ValueError, match=error):
        list(combine.video_packets([source], object(), time_base, fps=30))


def test_discovery_ignores_metadata_outside_the_active_scene_sequence(tmp_path, monkeypatch):
    timeline = tmp_path / "timeline.json"
    allocations = {str(number): {"video_seconds": 1} for number in combine.ACTIVE_SCENE_IDS}
    timeline.write_text(json.dumps({"target_total_seconds": len(allocations), "scenes": allocations}), encoding="utf-8")
    for number in combine.ACTIVE_SCENE_IDS:
        (tmp_path / f"scene{number:02d}.render.json").write_text(json.dumps({"scene": number}), encoding="utf-8")
    # Duplicate obsolete metadata must not block assembling the active sequence.
    (tmp_path / "obsolete14.render.json").write_text(json.dumps({"scene": 14}), encoding="utf-8")
    monkeypatch.setattr(combine, "load_source", lambda path, settings, **kw: kw["expected_scene"])
    assert combine.discover_sources(tmp_path, combine.VoiceoverSettings(), timeline) == list(combine.ACTIVE_SCENE_IDS)
