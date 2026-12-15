"""Exercise seeded sampling and Scene 06's speech-aligned ending."""

from pathlib import Path
from math import ceil
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Scene, tempconfig
from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.label_interpolation import LambdaSlider
from mixup_visuals.regularization import regularization_handoff
from mixup_visuals.theme import ACCENT, label
from mixup_visuals.video_timeline import load_video_timeline
from scene06_label_interpolation import Scene06LabelInterpolation
from scene07_regularization import Scene07Regularization


def test_scene06_allocation_leaves_a_half_second_hold_after_the_audio():
    allocation = load_video_timeline()["scenes"]["6"]
    assert round(allocation["video_seconds"] * 15) == ceil((allocation["audio_seconds"] + 0.5) * 15)
    assert 0.5 <= allocation["video_seconds"] - allocation["audio_seconds"] < 0.5 + 1 / 15
    assert "handoff_start_seconds" not in allocation


@pytest.mark.parametrize("fps", [15, 30])
def test_sampling_uses_real_beta_draws_and_ends_without_the_handoff(monkeypatch, tmp_path, fps):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True, "frame_rate": fps}):
        scene = Scene06LabelInterpolation()
        scene._narration_origin = 0
        scene.video_duration = load_video_timeline()["scenes"]["6"]["video_seconds"]
        hold_frames = round(scene.FINAL_HOLD_SECONDS * fps)
        sampling_end = scene.video_duration - hold_frames / fps
        actual = (*[value * 1.1 for value in scene.NOMINAL_TIMES[:21]],
                  55, 58.4, 62, 64.6, sampling_end, scene.video_duration)
        scene.configure_timeline(scene.NOMINAL_TIMES, actual)
        scene.renderer.time = 55
        scene._add_chrome()
        scene.remove(scene.diagram.inputs, scene.input_names, scene.lambda_note)
        scene.add(scene.diagram.cat, scene.diagram.result, scene.diagram.dog)
        for card, x in ((scene.diagram.cat, -4.05), (scene.diagram.result, 0), (scene.diagram.dog, 4.05)):
            card.shift(np.array([x, 0.7, 0]) - card[0].get_center())
        scene.slider = LambdaSlider(scene.diagram.weight, width=4.1).move_to([0, -1.8, 0])
        scene.question = label("Why lambda = 0.7?", 28, ACCENT).move_to([0, -0.75, 0])
        scene.add(scene.slider, scene.question)

        def play_without_rendering(_, *pending, **kwargs):
            animations = scene.compile_animations(*pending, **kwargs)
            for animation in animations:
                animation._setup_scene(scene)
                animation.begin()
            for progress in (0, 0.3, 0.7, 1):
                for animation in animations:
                    animation.interpolate(progress)
                scene.update_mobjects(0)
            for animation in animations:
                animation.finish()
                animation.clean_up_from_scene(scene)
            scene.update_mobjects(0)
            scene.renderer.time += kwargs["run_time"]

        monkeypatch.setattr(Scene, "play", play_without_rendering)
        scene.wait = lambda duration, **kwargs: setattr(scene.renderer, "time", scene.time + duration)
        batches = []
        sample_until = scene._sample_until

        def capture_samples(alpha, boundary):
            sample_until(alpha, boundary)
            expected = np.random.default_rng(scene.SAMPLE_SEED).beta(alpha, alpha, scene.SAMPLE_COUNT)
            np.testing.assert_allclose(
                [dot.get_center() for dot in scene.sample_trail],
                [scene.slider.track.point_from_proportion(value) for value in expected],
            )
            assert scene.diagram.weight.get_value() == pytest.approx(expected[-1])
            assert scene.slider.value_label.get_value() == pytest.approx(expected[-1])
            np.testing.assert_allclose(scene.slider.knob.get_center(), scene.sample_trail[-1].get_center())
            np.testing.assert_array_equal(
                scene.diagram.image.get_pixel_array()[:, :, :3],
                mixup_pixels(scene.diagram.cat_pixels, scene.diagram.dog_pixels, expected[-1]),
            )
            assert len(scene.sample_trail) == scene.SAMPLE_COUNT
            batches.append(scene.sample_trail)

        scene._sample_until = capture_samples
        scene._random_sampling()
        scene._control_strength()
        assert len(batches) == 3
        assert all(batch not in scene.get_mobject_family_members() for batch in batches[:-1])
        assert round(scene.time * fps) == round(sampling_end * fps)
        assert not hasattr(scene, "handoff_points")
        family = scene.get_mobject_family_members()
        assert scene.diagram.image in family
        assert scene.diagram.cat[1] in family
        assert scene.diagram.dog[1] in family
        assert scene.slider in family
        assert scene.sample_trail in family
        assert scene.beta_formula in family
        assert scene.beat_title in family


def test_chrome_has_no_dataset_tag_or_isolated_question_and_keeps_caption_clearance(tmp_path):
    with tempconfig({"media_dir": str(tmp_path), "dry_run": True}):
        scene = Scene06LabelInterpolation()
        scene._add_chrome()
        texts = [part.text for part in scene.get_mobject_family_members() if hasattr(part, "text")]
        assert "CIFAR-10 · 10 classes" not in texts
        assert "?" not in texts
        assert scene.source.get_y() == pytest.approx(-3.22)
        caption = label("By adjusting the hyperparameter alpha,", scene.CAPTION_FONT_SIZE)
        caption.move_to([0, scene.CAPTION_Y, 0])
        assert scene.source.get_bottom()[1] - caption.get_top()[1] > 0.15
        assert caption.get_bottom()[1] > -3.9
        next_scene = Scene07Regularization()
        next_scene._add_chrome()
        points, names = regularization_handoff()
        for actual, expected in zip(next_scene.seed_points, points):
            np.testing.assert_allclose(actual.points, expected.points)
        assert [name.text for name in next_scene.seed_names] == [name.text for name in names]
