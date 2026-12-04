"""Check Beta semantics, displayed samples and Scene 07's speech boundaries."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Indicate, Scene, tempconfig

from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.mixup_strength import (
    BETA_ALPHAS, BetaDensityPlot, MixedSampleStrip, beta_density, sample_lambdas,
)
from mixup_visuals.voiceover import SceneVoiceover, VoiceoverSettings


PARAGRAPH_STARTS = (0.1, 4.375, 12.9375, 23.225, 28.1, 33.6625, 40.15)
SENTENCE_STARTS = (
    0.1, 4.375, 12.9375, 18.35, 23.225, 28.1, 33.6625, 40.15, 44.8125,
)
ACTUAL_TIMES = (
    0, 4.375, 12.9375, 18.35, 23.225, 28.1, 33.6625, 40.15, 44.8125, 53.424,
)


@pytest.mark.parametrize("alpha", BETA_ALPHAS)
def test_beta_density_matches_the_symmetric_distribution(alpha):
    weights = np.array([0.001, 0.05, 0.2, 0.5, 0.8, 0.95, 0.999])

    density = beta_density(weights, alpha)

    np.testing.assert_allclose(density, beta.pdf(weights, alpha, alpha), rtol=1e-11)
    np.testing.assert_allclose(density, beta_density(1 - weights, alpha), rtol=1e-11)


def test_density_keeps_true_endpoint_singularities_and_uniform_height():
    assert np.isposinf(beta_density(0, 0.2))
    assert np.isposinf(beta_density(1, 0.2))
    np.testing.assert_array_equal(beta_density(np.linspace(0, 1, 9), 1), np.ones(9))
    np.testing.assert_array_equal(beta_density(np.array([0, 1]), 8), [0, 0])
    assert beta_density(0.5, 8) > 3


@pytest.mark.parametrize("alpha", [0, -0.2, np.nan, np.inf, -np.inf])
def test_beta_never_accepts_the_erm_limit_as_a_distribution(alpha):
    with pytest.raises(ValueError):
        beta_density(0.5, alpha)
    with pytest.raises(ValueError):
        sample_lambdas(alpha)


def test_seeded_samples_are_repeatable_and_change_concentration_with_alpha():
    small = sample_lambdas(0.2, count=4096)
    uniform = sample_lambdas(1, count=4096)
    large = sample_lambdas(8, count=4096)

    np.testing.assert_array_equal(small, sample_lambdas(0.2, count=4096))
    assert len(sample_lambdas(0.2)) == 7
    for samples in (small, uniform, large):
        assert np.all((samples >= 0) & (samples <= 1))
        assert np.all(np.diff(samples) >= 0)
        assert samples.mean() == pytest.approx(0.5, abs=0.025)
    assert np.mean((small < 0.1) | (small > 0.9)) > 0.6
    assert np.mean((large > 0.35) & (large < 0.65)) > 0.7
    assert np.mean((uniform > 0.35) & (uniform < 0.65)) == pytest.approx(0.3, abs=0.04)
    # Random uniform draws are not relabeled evenly spaced quantiles.
    assert np.std(np.diff(uniform)) > 1e-5


def test_plot_clips_infinite_tails_and_places_samples_on_its_shared_axis(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        plot = BetaDensityPlot()
        plot.scale(0.75).move_to([0.4, 0.6, 0])
        for alpha in BETA_ALPHAS:
            curve = plot.curve_for(alpha)
            points = curve.get_all_points()
            assert len(points)
            assert np.all(np.isfinite(points))
            y_coordinates = [plot.axes.p2c(point)[1] for point in points]
            assert min(y_coordinates) >= -1e-7
            assert max(y_coordinates) <= 4 + 1e-7
            if alpha < 1:
                start, end = plot.axes.p2c(curve.get_start()), plot.axes.p2c(curve.get_end())
                assert 0 < start[0] < end[0] < 1
                assert start[1] == pytest.approx(4)
                assert end[1] == pytest.approx(4)
        weights = sample_lambdas(0.2)
        markers = plot.markers_for(weights)

    assert len(markers) == len(weights)
    for marker, weight in zip(markers, weights):
        np.testing.assert_allclose(marker.get_center(), plot.axes.c2p(weight, 0), atol=1e-7)


def test_sample_strip_updates_real_pixels_without_moving_cards_or_changing_sources(tmp_path):
    cat = np.array([[[240, 20, 80], [5, 255, 0]], [[80, 0, 50], [190, 80, 10]]], dtype=np.uint8)
    dog = np.array([[[20, 140, 60], [250, 0, 100]], [[0, 250, 50], [10, 80, 200]]], dtype=np.uint8)
    original_cat, original_dog = cat.copy(), dog.copy()
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        strip = MixedSampleStrip(cat, dog, sample_lambdas(0.2))
        strip.scale(0.72).move_to([0.5, -1.5, 0])
        frame_positions = [frame.get_center().copy() for frame in strip.frames]
        image_positions = [image.get_center().copy() for image in strip.images]
        strip.images[0].set_opacity(0.4)
        first_alpha = strip.images[0].get_pixel_array()[:, :, 3].copy()
        weights = sample_lambdas(8)

        strip.set_weights(weights)

    np.testing.assert_array_equal(strip.weights, weights)
    for image, frame, weight, frame_position, image_position in zip(
        strip.images, strip.frames, weights, frame_positions, image_positions,
    ):
        np.testing.assert_array_equal(
            image.get_pixel_array()[:, :, :3], mixup_pixels(cat, dog, weight),
        )
        np.testing.assert_allclose(frame.get_center(), frame_position)
        np.testing.assert_allclose(image.get_center(), image_position)
    np.testing.assert_array_equal(strip.images[0].get_pixel_array()[:, :, 3], first_alpha)
    np.testing.assert_array_equal(cat, original_cat)
    np.testing.assert_array_equal(dog, original_dog)


def test_sample_images_remain_visible_after_highlighting_their_frames(tmp_path):
    cat = np.full((6, 6, 3), [255, 0, 0], dtype=np.uint8)
    dog = np.full((6, 6, 3), [0, 0, 255], dtype=np.uint8)
    weights = (0.2, 0.5, 0.8)

    class HighlightedStripScene(Scene):
        def construct(self):
            self.strip = MixedSampleStrip(cat, dog, weights, width=8, card_size=1.5)
            self.add(self.strip)
            self.wait(0.2, frozen_frame=False)
            self.play(Indicate(self.strip.frames), run_time=0.4)
            self.wait(0.2, frozen_frame=False)

    with tempconfig({
        "renderer": "cairo", "pixel_width": 320, "pixel_height": 180,
        "frame_width": 128 / 9, "frame_height": 8, "frame_rate": 5,
        "media_dir": str(tmp_path), "output_file": "highlighted_strip",
        "background_color": "#000000", "write_to_movie": True,
        "save_last_frame": False, "disable_caching": True,
        "verbosity": "ERROR", "progress_bar": "none",
    }):
        scene = HighlightedStripScene()
        scene.render()
        movie_path = Path(scene.renderer.file_writer.movie_file_path)

    with av.open(str(movie_path)) as movie:
        frames = [frame.to_ndarray(format="rgb24") for frame in movie.decode(video=0)]

    # Indicate lifts a nested frame group into the scene. Opaque card backgrounds
    # must stay behind the raster images in actual Cairo/encoded output.
    assert len(frames) >= 4
    for frame in (frames[0], frames[-1]):
        for image, weight in zip(scene.strip.images, weights):
            x, y, _ = image.get_center()
            column = round((x + 64 / 9) / (128 / 9) * 320)
            row = round((4 - y) / 8 * 180)
            painted_rgb = frame[row - 1:row + 2, column - 1:column + 2].mean(axis=(0, 1))
            expected_rgb = mixup_pixels(cat, dog, weight)[0, 0]
            np.testing.assert_allclose(painted_rgb, expected_rgb, atol=8)


def bare_scene(track, *, enabled=True):
    from scene07_mixup_strength import Scene07MixupStrength

    scene = Scene07MixupStrength.__new__(Scene07MixupStrength)
    scene.renderer = SimpleNamespace(time=0, camera=SimpleNamespace(background_color=None))
    scene.voiceover_settings = VoiceoverSettings(enabled=enabled)
    scene.prepare_narration = Mock(return_value=track)
    scene._add_captions = Mock()
    for name in (
        "_add_chrome", "_remove_fixed_ratio", "_introduce_beta", "_show_small_alpha",
        "_recover_erm", "_show_uniform", "_show_large_alpha", "_summarize", "_transition",
    ):
        setattr(scene, name, Mock())
    return scene


def voiceover_track(*, cached=True, paragraphs=PARAGRAPH_STARTS, sentences=SENTENCE_STARTS):
    return SceneVoiceover(
        Path("scene07.wav") if cached else None, 53.424 if cached else 45,
        [{"start": 0.1, "end": 4.375, "text": "Mixup strength."}] if cached else [],
        [{"start": start} for start in paragraphs] if cached else [],
        [{"start": start} for start in sentences] if cached else [], 45,
    )


@pytest.mark.parametrize("enabled,cached", [(True, True), (False, True), (False, False)])
def test_scene07_uses_its_full_audio_timeline_even_when_muted(enabled, cached):
    track = voiceover_track(cached=cached)
    scene = bare_scene(track, enabled=enabled)

    scene.construct()

    scene.prepare_narration.assert_called_once_with(7)
    scene._add_captions.assert_called_once_with(track.cues)
    assert scene._actual_times == (ACTUAL_TIMES if cached else scene.NOMINAL_TIMES)
    assert scene.narration_time(15) == (18.35 if cached else 15)
    assert scene.narration_time(19) == (23.225 if cached else 19)
    assert scene.narration_time(41) == (44.8125 if cached else 41)
    assert scene.narration_time(45) == track.duration


@pytest.mark.parametrize("paragraphs,sentences", [
    ((), SENTENCE_STARTS),
    (PARAGRAPH_STARTS[:-1], SENTENCE_STARTS),
    (PARAGRAPH_STARTS, ()),
    (PARAGRAPH_STARTS, SENTENCE_STARTS[:-1]),
])
def test_scene07_rejects_missing_speech_boundaries_before_drawing(paragraphs, sentences):
    scene = bare_scene(voiceover_track(paragraphs=paragraphs, sentences=sentences))

    with pytest.raises(ValueError, match="timestamp|paragraph|sentence"):
        scene.construct()

    scene._add_captions.assert_not_called()
    scene._add_chrome.assert_not_called()


def test_scene07_is_available_through_the_shared_render_command():
    from render import SCENES
    from scene07_mixup_strength import Scene07MixupStrength

    assert SCENES[7] == (Scene07MixupStrength, "scene07_mixup_strength")
