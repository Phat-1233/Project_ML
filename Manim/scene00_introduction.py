"""Scene 00 — An experimental hook, timed to its own final English audio."""

import json
from pathlib import Path

from manim import FadeIn, FadeOut, Group, Transform, config, smooth

from mixup_visuals.introduction_data import load_intro_assets
from mixup_visuals.introduction_visuals import CAPTION_Y, IntroductionLayout
from mixup_visuals.narrated_scene import NarratedScene
from mixup_visuals.mixup_intro import pulse_card
from mixup_visuals.theme import ACCENT, BACKGROUND

TRIGGERS = (
    "These eight images", "correctly classifies",
    "nearly one hundred percent confidence", "But what happens",
    "blend each pair of images together", "Surprisingly",
    "neither of the original images", "almost absolute confidence",
    "Why does this happen",
    "To understand this behavior",
    "let's first look at what we want a machine learning model to achieve",
    "and how we train it to achieve that goal",
)


class Scene00Introduction(NarratedScene):
    CAPTION_Y = CAPTION_Y

    def prepare_narration(self, scene_id):
        if getattr(self, "silent_preflight", False):
            return super().prepare_narration(scene_id)
        # Voiced or explicitly subtitled runs require the final recording.
        preflight = getattr(self, "silent_preflight", False)
        self.silent_preflight = False
        try:
            track = super().prepare_narration(scene_id)
        except (FileNotFoundError, ValueError) as exc:
            raise type(exc)(f"{exc} Prepare Scene00 before rendering: "
                            r".\.venv\Scripts\python.exe Visualization\tools\append_voiceover.py --scene 0 --paragraphs 1 --start 21. "
                            r"For missing/corrupt alignment or subtitles with valid audio, run "
                            r".\.venv\Scripts\python.exe Visualization\tools\prepare_captions.py --scene 0 --force") from exc
        finally:
            self.silent_preflight = preflight
        # Voiced and explicitly subtitled runs use the final alignment.
        # No storyboard or other recording can supply a missing trigger.
        if not track.audio_path:
            from mixup_visuals.voiceover import cache_key
            from mixup_visuals.narration import load_narrations
            settings = self.voiceover_settings
            directory = settings.cache_dir / "scene00" / cache_key(
                load_narrations(settings.spec_path)[0], settings)
            raise FileNotFoundError(
                f"Scene00 requires valid audio/alignment/subtitles in {directory}. "
                r"Run .\.venv\Scripts\python.exe Visualization\tools\append_voiceover.py --scene 0 --paragraphs 1 --start 21")
        return track

    def construct(self):
        track = self.prepare_narration(0)
        if track.audio_path:
            # Resolve every exact occurrence before animating a voiced run.
            spans = {phrase: self.phrase_span(phrase, occurrence=1) for phrase in TRIGGERS}
        else:
            # This small storyboard is versioned independently of the audio cache.
            path = Path(__file__).resolve().parent / "scripts/english_sync_00.json"
            triggers = json.loads(path.read_text(encoding="utf-8"))["triggers"]
            spans = {item["english"]: (item["start"], item["end"])
                     for item in triggers if item["occurrence"] == 1}
        onsets = [spans[phrase][0] for phrase in TRIGGERS]
        self.configure_timeline([0, *onsets, self.video_duration],
                                [0, *onsets, self.video_duration])
        self.camera.background_color = BACKGROUND
        self.layout = IntroductionLayout(load_intro_assets())
        self._add_captions(track.cues)
        # Let viewers see the eight source images while the soundtrack warms
        # up with its one second of signed PCM silence before the first word.
        self.play_speech(
            FadeIn(self.layout.headline), FadeIn(self.layout.source),
            *(FadeIn(card.picture) for card in self.layout.originals), run_time=.45,
        )
        self._hold_to(onsets[0])
        self._hold_to(onsets[1])
        self.play_speech(*(FadeIn(card.prediction) for card in self.layout.originals), run_time=.35)
        # Consolidate each entire source card before moving it. Images, labels,
        # confidences and checkmarks must share one animation transform.
        self.add(*self.layout.originals)
        self._hold_to(onsets[2])
        confidence = Group(*(card.confidence for card in self.layout.originals))
        self.play_speech(pulse_card(confidence, run_time=.36), run_time=.36)
        self._hold_to(onsets[3])
        self.play_speech(
            *self.layout.expansion_animations(),
            Transform(self.layout.headline, self.layout.expanded_headline), run_time=.55,
        )
        self._hold_to(onsets[4])
        temporary = Group(*(card.image.copy() for row in self.layout.rows for card in (row[0], row[2])))
        self.add(*temporary)
        self.play_speech(*(copy.animate.move_to(self.layout.rows[index // 2][1].image)
                           for index, copy in enumerate(temporary)), run_time=.60)
        self.play_speech(
            *(FadeOut(copy) for copy in temporary),
            *(FadeIn(card.picture) for card in self.layout.middles), run_time=.22,
        )
        self.remove(*temporary)
        self._hold_to(onsets[5])
        self.play_speech(*(FadeIn(card.predicted_class) for card in self.layout.middles), run_time=.35)
        # Explicitly anchor/record the clause describing the outside classes.
        self._hold_to(onsets[6])
        self._hold_to(onsets[7])
        self.play_speech(*(FadeIn(card.confidence) for card in self.layout.middles), run_time=.35)
        self._hold_to(onsets[8])
        self.play_speech(FadeIn(self.layout.question), run_time=.30)
        self._finish_transition(spans)

    def _finish_transition(self, spans):
        # Preserve the final experimental keyframe throughout the question and
        # its pause. Each new beat follows this recording's own word alignment.
        start = spans[TRIGGERS[9]][0]
        message_start = spans[TRIGGERS[10]][0]
        training_start = spans[TRIGGERS[11]][0]
        self._hold_to(start)
        cards = Group(*(card for row in self.layout.rows for card in row))
        # Middle-card components were revealed separately. Consolidate their
        # entire family so FadeOut also removes every picture/prediction leaf.
        self.add(cards)
        fade_frames = (round(message_start * config.frame_rate)
                       - round((self.time - self._narration_origin) * config.frame_rate))
        self.play_speech(
            FadeOut(cards),
            FadeOut(self.layout.headline), FadeOut(self.layout.question),
            run_time=fade_frames / config.frame_rate,
        )
        self._hold_to(message_start)
        # The source remains visible until all twelve corresponding cards are
        # gone. Reveal the message only after that to avoid text/image overlap.
        self.play_speech(FadeOut(self.layout.source),
                         FadeIn(self.layout.transition_message), run_time=.45)
        self._hold_to(training_start)
        self.play_speech(self.layout.transition_message.model_word.animate.set_color(ACCENT),
                         run_time=.4, rate_func=smooth)
        self._hold_to(self.video_duration)
        # Scene01 starts on this exact question and continues the model reveal.
