"""Curve/robot synchronization, independent state, layout and clip placement."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from manim import ImageMobject, MarkupText, Text, tempconfig
from mixup_visuals.chapter_journey import (
    CHECKPOINT_PROGRESS, ROBOT_OFFSET, ChapterJourney, ChapterTransitionScene, journey_path,
)
from mixup_visuals.chapters import CHAPTERS
from mixup_visuals.theme import MIXUP
from mixup_visuals.video_timeline import load_video_timeline, video_segments
from test_scene10_timing import _install_animation_clock


@pytest.fixture
def layout_config(tmp_path):
    with tempconfig({'media_dir': str(tmp_path), 'text_dir': str(tmp_path / 'texts'),
                     'frame_width': 128 / 9, 'frame_height': 8, 'dry_run': True,
                     'write_to_movie': False, 'save_last_frame': False}):
        yield


@pytest.mark.parametrize('chapter', range(1, 6))
def test_chapter_layout_has_fixed_checkpoints_native_robot_and_no_text_overlap(layout_config, chapter):
    journey = ChapterJourney(chapter)
    assert not any(isinstance(obj, ImageMobject) for obj in journey.all.get_family())
    curve = journey_path()
    for position, value, dot in zip(journey.positions, CHECKPOINT_PROGRESS, journey.checkpoints):
        np.testing.assert_allclose(position, curve.point_from_proportion(value))
        np.testing.assert_allclose(dot.get_center(), position)
    texts = [obj for obj in journey.all.get_family() if isinstance(obj, (Text, MarkupText))]
    for text in texts:
        assert -6.6 < text.get_left()[0] < text.get_right()[0] < 6.6
        assert -3.6 < text.get_bottom()[1] < text.get_top()[1] < 3.65
    for index, first in enumerate(texts):
        for second in texts[index + 1:]:
            dx = min(first.get_right()[0], second.get_right()[0]) - max(first.get_left()[0], second.get_left()[0])
            dy = min(first.get_top()[1], second.get_top()[1]) - max(first.get_bottom()[1], second.get_bottom()[1])
            assert dx <= 0 or dy <= 0
    assert journey.robot.get_top()[1] < journey.title.get_bottom()[1]
    for index, bar in enumerate(journey.bars):
        assert (bar.get_fill_color().to_hex() == MIXUP) == (index < chapter)
    assert journey.metadata.indicator.endswith(f'{chapter:02d} / 05')


@pytest.mark.parametrize('chapter', range(2, 6))
def test_completed_curve_and_upright_robot_share_one_progress_at_every_step(layout_config, chapter):
    journey = ChapterJourney(chapter - 1)
    initial = journey.completed.get_all_points().copy()
    width, height = journey.robot.width, journey.robot.height
    values = np.linspace(CHECKPOINT_PROGRESS[chapter - 2], CHECKPOINT_PROGRESS[chapter - 1], 61)
    for value in values:
        journey.progress.set_value(value)
        journey._sync_motion()
        expected = journey.path.point_from_proportion(value)
        np.testing.assert_allclose(journey.completed.get_end(), expected, atol=1e-10)
        np.testing.assert_allclose(journey.robot.get_center() - ROBOT_OFFSET, expected, atol=1e-10)
        np.testing.assert_allclose(journey.completed.get_start(), journey.positions[0], atol=1e-10)
        assert journey.robot.width == pytest.approx(width)
        assert journey.robot.height == pytest.approx(height)
    assert initial.shape == journey.completed.get_all_points().shape
    # The canonical path changes curvature: a single straight line cannot pass.
    points = journey.path.get_points()
    p0, p1, p2, p3 = points
    def curvature_sign(t):
        first = 3 * ((1-t)**2*(p1-p0) + 2*(1-t)*t*(p2-p1) + t*t*(p3-p2))
        second = 6 * ((1-t)*(p2-2*p1+p0) + t*(p3-2*p2+p1))
        return first[0]*second[1] - first[1]*second[0]
    assert curvature_sign(.05) * curvature_sign(.95) < 0


@pytest.mark.parametrize('chapter', range(1, 6))
@pytest.mark.parametrize('fps', (15, 30))
def test_independent_transition_restores_previous_state_and_cleans_up(layout_config, monkeypatch, chapter, fps):
    from manim import config
    config.frame_rate = fps
    scene = ChapterTransitionScene()
    scene.CHAPTER = chapter
    _install_animation_clock(monkeypatch, scene, fps)
    scene.construct()
    assert scene.time == pytest.approx(3.6)
    assert scene.journey.chapter == chapter
    expected = ChapterJourney(chapter)
    for name in ('robot', 'completed', 'checkpoints', 'rings', 'bars'):
        np.testing.assert_allclose(getattr(scene.journey, name).get_all_points(),
                                   getattr(expected, name).get_all_points(), atol=1e-9)
    assert scene.journey.title.original_text == CHAPTERS[chapter - 1].title
    assert not scene.journey.motion.updaters
    assert scene.journey.progress not in scene.mobjects
    assert not scene.get_mobject_family_members() or all(
        not obj.has_points() and not obj.updaters for obj in scene.get_mobject_family_members())


def test_full_sequence_includes_five_silent_chapters_and_keeps_opening_scenes_adjacent():
    timeline = load_video_timeline()
    sequence = [key for key, _ in video_segments(timeline)]
    assert sequence == ['chapter01', 0, 1, 2, 'chapter02', 3, 4, 'chapter03', 5, 6,
                        'chapter04', 7, 8, 9, 'chapter05', 10, 11, 12, 13]
    assert timeline['scenes']['0']['end_seconds'] == timeline['scenes']['1']['start_seconds']
    assert timeline['target_total_seconds'] == pytest.approx(602.2666666666667)
    assert sum(item['video_seconds'] for item in timeline['chapter_transitions'].values()) == 18
    assert timeline['scenes']['13']['video_seconds'] == 32.2


def test_all_render_routes_chapters_in_timeline_order_without_narration_changes(monkeypatch):
    import render
    calls = []
    monkeypatch.setattr(sys, 'argv', ['render.py', '--all'])
    monkeypatch.setattr(render, 'render_scene', lambda number, *args: calls.append(number))
    monkeypatch.setattr(render, 'render_chapter', lambda number, *args: calls.append(f'chapter{number:02d}'))
    render.main()
    assert calls == [key for key, _ in video_segments(load_video_timeline())]


def test_chapter_clip_adds_silence_and_offsets_next_audio_and_subtitles(tmp_path):
    import av
    import json
    from types import SimpleNamespace
    import combine_preview as combine
    from test_combine_preview import make_short_soundtrack_movie, packet_payloads
    from mixup_visuals.voiceover import VoiceoverSettings
    voice = tmp_path / 'voiced.mp4'
    make_short_soundtrack_movie(voice, video_seconds=3.6, audio_seconds=1)
    voice.with_suffix('.render.json').write_text('{}')
    chapter = tmp_path / 'chapter01_transition.mp4'
    with av.open(str(voice)) as source, av.open(str(chapter), 'w') as output:
        target = output.add_stream_from_template(source.streams.video[0])
        for packet in source.demux(video=0):
            if packet.dts is not None:
                packet.stream = target
                output.mux(packet)
    data = {'scene': 'chapter01', 'kind': 'chapter', 'chapter': 1, 'before_scene': 0,
            'quality': 'preview', 'frame_rate': 15, 'allocated_video_seconds': 3.6,
            'video_frames': 54, 'video_seconds': 3.6, 'voiceover_enabled': False,
            'subtitles_enabled': False, 'subtitle_cues': 0}
    chapter.with_suffix('.render.json').write_text(json.dumps(data))
    settings = VoiceoverSettings()
    chapter_source = combine.load_source(chapter, settings, expected_scene='chapter01', allocated_seconds=3.6)
    original = tmp_path / 'narration.wav'
    original.write_bytes(b'unchanged-original-cache-reference')
    voiced = combine.Source(0, voice, {'quality': 'preview', 'frame_rate': 15}, 54,
                            SimpleNamespace(audio_path=original),
                            [{'start': .1, 'end': .8, 'text': 'Original narration.'}])
    output = tmp_path / 'joined.mp4'
    report = combine.combine([chapter_source, voiced], output, settings, experiment=True)
    assert report['total_seconds'] == 7.2
    assert report['sources'][0]['audio_path'] is None
    assert report['audio_placement'][1]['start_sample'] == 172800
    assert combine.parse_srt(output.with_suffix('.srt'))[0]['start'] == 3.7
    assert packet_payloads(output) == packet_payloads(chapter) + packet_payloads(voice)
    with av.open(str(output)) as movie:
        pcm = np.concatenate([frame.to_ndarray() for frame in movie.decode(audio=0)], axis=1)[0]
    assert np.sqrt(np.mean(pcm[4800:158400] ** 2)) < .001
    assert np.sqrt(np.mean(pcm[182400:206400] ** 2)) > .05

    # Exercise the silent pipeline's discovery and complete 19-clip ordering
    # with short fixture videos, without rendering the original video scenes.
    import shutil
    import combine_video as silent
    fixture_timeline = {
        'scenes': {str(i): {'video_seconds': 3.6} for i in range(14)},
        'chapter_transitions': {c.key: {'video_seconds': 3.6} for c in CHAPTERS},
        'target_total_seconds': 68.4,
    }
    directory = tmp_path / 'silent_clips'
    directory.mkdir()
    for key, _ in video_segments(fixture_timeline):
        name = f'{key}_test' if isinstance(key, str) else f'scene{key:02d}_test'
        clip = directory / f'{name}.mp4'
        shutil.copyfile(chapter, clip)
        metadata = {**data, 'scene': key, 'silent_preflight': True}
        if isinstance(key, str):
            number = int(key.removeprefix('chapter'))
            metadata.update(chapter=number, before_scene=CHAPTERS[number - 1].before_scene)
        else:
            metadata['kind'] = 'scene'
        clip.with_suffix('.render.json').write_text(json.dumps(metadata))
    sources = silent.discover_sources(directory, 'preview', fixture_timeline)
    result = silent.combine(sources, tmp_path / 'silent_complete.mp4', 'preview', timeline=fixture_timeline)
    assert result['frames'] == 1026 and result['seconds'] == 68.4
    assert [source.scene for source in sources][:3] == ['chapter01', 0, 1]
