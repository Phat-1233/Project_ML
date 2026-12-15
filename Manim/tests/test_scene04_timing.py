"""Keep spoken source-card pulses and the modalities footer readable."""

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import Scene, tempconfig
from manim.animation.animation import prepare_animation

from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.mixup_intro import MixupDiagram
from mixup_visuals.theme import label
from scene04_mixup_intro import Scene04MixupIntro


ACTUAL_TIMES = (0, 10.1, 19.8375, 27.2375, 33.3375, 43.5, 46.9375, 54.3125, 58.224)
PHRASES = (
    ("a cat image", 21.9575, 22.7775),
    ("a dog image", 23.0975, 23.9175),
)


def bare_scene():
    scene = Scene04MixupIntro.__new__(Scene04MixupIntro)
    scene.renderer = SimpleNamespace(time=ACTUAL_TIMES[2])
    scene._narration_origin = 0
    scene.sync_events = []
    scene.voiceover_track = SimpleNamespace(audio_path=Path("english.wav"))
    scene.configure_timeline(scene.NOMINAL_TIMES, ACTUAL_TIMES)
    scene._timing_segment = 2
    scene._hold_to = Mock()
    return scene


@pytest.mark.parametrize("fps", [15, 30])
def test_source_pulses_follow_spoken_phrases_while_both_weight_changes_run(
    monkeypatch, tmp_path, fps,
):
    scene = bare_scene()
    # Use acoustic onsets, including punctuation on the final token.
    scene._speech_words = [
        {"text": token + ("," if index == len(phrase.split()) - 1 else ""),
         "start": start + index * (end - start) / len(phrase.split()),
         "end": start + (index + 1) * (end - start) / len(phrase.split())}
        for phrase, start, end in PHRASES
        for index, token in enumerate(phrase.split())
    ]
    played = []

    def capture_play(_, animation, **kwargs):
        played.append((animation, kwargs["run_time"]))

    monkeypatch.setattr(Scene, "play", capture_play)
    with tempconfig({"media_dir": str(tmp_path), "frame_rate": fps}):
        scene.diagram = MixupDiagram(cat_weight=0.5)
        scene._show_image_example()

    scene._hold_to.assert_called_once_with(17)
    assert len(played) == 1
    animation, actual_duration = played[0]
    beat_start = ACTUAL_TIMES[2]
    time_scale = actual_duration / animation.max_end_time
    cat_pulse, dog_pulse = animation.animations[1:]
    for sequence, (_, spoken_start, spoken_end), card in zip(
        (cat_pulse, dog_pulse), PHRASES, (scene.diagram.cat, scene.diagram.dog),
    ):
        delay, pulse = sequence.animations
        assert pulse.mobject is card
        assert beat_start + delay.run_time * time_scale == pytest.approx(
            spoken_start, abs=0.5 / fps,
        )
        assert beat_start + (delay.run_time + pulse.run_time) * time_scale == pytest.approx(
            spoken_end, abs=0.5 / fps,
        )

    # Exercise the complete composition, including Succession boundaries.
    # Two deferred .animate builders on one tracker would lose the 0.25 target.
    rgb_before = [card[1].get_pixel_array()[:, :, :3].copy()
                  for card in (scene.diagram.cat, scene.diagram.dog)]
    cat_middle = (cat_pulse.animations[0].run_time
                  + cat_pulse.animations[1].run_time / 2) / animation.max_end_time
    dog_middle = (dog_pulse.animations[0].run_time
                  + dog_pulse.animations[1].run_time / 2) / animation.max_end_time
    between = (cat_pulse.run_time + dog_pulse.animations[0].run_time) / (
        2 * animation.max_end_time
    )
    fake_scene = SimpleNamespace()
    animation._setup_scene(fake_scene)
    animation.begin()
    weights = {}
    for alpha in sorted({0.25, 0.5, cat_middle, between, 0.75, dog_middle, 1.0}):
        animation.interpolate(alpha)
        scene.diagram.group.update(0)
        weights[alpha] = scene.diagram.weight.get_value()
        for card, original_rgb in zip((scene.diagram.cat, scene.diagram.dog), rgb_before):
            np.testing.assert_array_equal(card[1].get_pixel_array()[:, :, :3], original_rgb)
        np.testing.assert_array_equal(
            scene.diagram.image.get_pixel_array()[:, :, :3],
            mixup_pixels(rgb_before[0], rgb_before[1], weights[alpha]),
        )
        cat_alpha = scene.diagram.cat[1].get_pixel_array()[:, :, 3]
        dog_alpha = scene.diagram.dog[1].get_pixel_array()[:, :, 3]
        if alpha == cat_middle:
            assert cat_alpha.max() < 100
            assert dog_alpha.min() == 255
        elif alpha == dog_middle:
            assert dog_alpha.max() < 100
            assert cat_alpha.min() == 255
        elif alpha in (between, 1.0):
            assert cat_alpha.min() == dog_alpha.min() == 255
    animation.finish()
    assert weights[0.25] == pytest.approx(0.375)
    assert weights[0.5] == pytest.approx(0.25)
    assert weights[0.75] == pytest.approx(0.375)
    assert weights[1.0] == pytest.approx(0.5)
    assert scene.narration_time(45) == 58.224


def test_modalities_footer_clears_labels_and_subtitles_then_returns(tmp_path):
    scene = bare_scene()
    scene.add = Mock()
    fake_scene = SimpleNamespace(get_mobject_family_members=lambda: [], add=lambda *args: None)

    def finish_play(*animations, **kwargs):
        for pending in animations:
            animation = prepare_animation(pending)
            animation._setup_scene(fake_scene)
            animation.begin()
            animation.interpolate(1)
            animation.finish()

    scene.play = finish_play
    with tempconfig({"media_dir": str(tmp_path)}):
        scene.diagram = MixupDiagram()
        scene.full_center = scene.diagram.group.get_center().copy()
        scene.source = label("CIFAR-10 · Krizhevsky, 2009", 14).move_to([0, -2.72, 0])
        scene.paper = label("Zhang et al., ICLR 2018", 17).move_to([0, 2.22, 0])
        scene.note = label("Mix inputs + labels", 26)
        subtitle = label("and tabular data", 21).move_to([0, -3.43, 0])
        original_source_y = scene.source.get_y()
        scene.voiceover_track = SimpleNamespace(audio_path=None)
        scene._show_data_types()

        assert min(caption.get_bottom()[1] for caption in scene.modalities.captions) > (
            scene.source.get_top()[1] + 0.1
        )
        assert scene.source.get_bottom()[1] > subtitle.get_top()[1] + 0.1

        scene._learn_between_samples()
    assert scene.source.get_y() == pytest.approx(original_source_y)
