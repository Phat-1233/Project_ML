"""Narration, captions and frame-aligned timing shared by independent scenes."""

from bisect import bisect_right
import math
import re

from manim import Scene, Text, VGroup, config

from mixup_visuals.captions import split_caption_cues
from mixup_visuals.theme import FONT, FOREGROUND
from mixup_visuals.voiceover import SceneVoiceover, VoiceoverSettings, ensure_voiceover
from mixup_visuals.narration import load_narrations
from mixup_visuals.video_timeline import load_video_timeline


class NarratedScene(Scene):
    """Attach English speech to a budgeted video timeline.

    Call ``prepare_narration`` at the start of ``construct``, then configure
    matching nominal/speech boundaries. Explicit ``play(run_time=...)`` values
    can shorten within a speech-anchored beat, but never lengthen just because
    speech is longer. The last boundary belongs to the video allocation.
    """

    CAPTION_FONT_SIZE = 21
    CAPTION_Y = -3.43

    def prepare_narration(self, scene_id: int):
        self.scene_id = scene_id
        self.voiceover_settings = getattr(self, "voiceover_settings", None) or VoiceoverSettings.load()
        if getattr(self, "silent_preflight", False):
            narration = load_narrations(self.voiceover_settings.spec_path)[scene_id]
            self.voiceover_track = SceneVoiceover(None, narration.expected_duration, [], [], [], narration.expected_duration)
        else:
            self.voiceover_track = ensure_voiceover(scene_id, self.voiceover_settings,
                                                   allow_synthesis=False)
        self._narration_origin = self.time
        timeline = load_video_timeline()
        allocations = timeline["scenes"]
        if str(scene_id) not in allocations:
            raise ValueError(f"Scene {scene_id:02d} is not in the active video timeline")
        self.video_duration = float(allocations[str(scene_id)]["video_seconds"])
        if self.voiceover_track.audio_path and self.voiceover_track.duration > self.video_duration + 0.001:
            raise ValueError(
                f"Scene {scene_id:02d}: English audio {self.voiceover_track.duration:.3f}s exceeds "
                f"its video allocation {self.video_duration:.3f}s. Update the video timeline; "
                "audio must never be trimmed or individually retimed."
            )
        self._speech_words = [word for cue in self.voiceover_track.cues for word in cue.get("words", [])]
        self.sync_events = []
        if self.voiceover_settings.enabled and self.voiceover_track.audio_path:
            self.add_sound(str(self.voiceover_track.audio_path))
        return self.voiceover_track

    @staticmethod
    def _tokens(text):
        return re.findall(r"\w+(?:[.'’−-]\w+)*", text.casefold())

    def phrase_span(self, phrase: str, occurrence: int = 1):
        """Resolve an exact English phrase against this recording's word cues.

        Punctuation/case are ignored; words, order and occurrence are not.
        No nominal timestamp or Vietnamese recording can satisfy a missing cue.
        """
        if occurrence < 1:
            raise ValueError("Phrase occurrence must be one-based")
        target = self._tokens(phrase)
        tokens, owners = [], []
        for index, word in enumerate(self._speech_words):
            current = self._tokens(word["text"])
            tokens.extend(current)
            owners.extend([index] * len(current))
        hits = [i for i in range(len(tokens) - len(target) + 1)
                if target and tokens[i:i + len(target)] == target]
        if len(hits) < occurrence:
            raise ValueError(
                f"Scene {getattr(self, 'scene_id', '?')}: English trigger {phrase!r} "
                f"occurrence {occurrence} not found ({len(hits)} matches). Check final word alignment."
            )
        index = hits[occurrence - 1]
        onset = float(self._speech_words[owners[index]]["start"])
        end = float(self._speech_words[owners[index + len(target) - 1]]["end"])
        event = {"phrase": phrase, "occurrence": occurrence, "start": onset, "end": end,
                 "matches": len(hits), "source": "final_english_word_alignment"}
        if event not in self.sync_events:
            self.sync_events.append(event)
        return onset, end

    def phrase_time(self, phrase: str, occurrence: int = 1):
        return self.phrase_span(phrase, occurrence)[0]

    def nominal_time(self, actual_time: float):
        """Invert the local phrase-anchor map, including positions within beats."""
        index = min(len(self._actual_times) - 2,
                    max(0, bisect_right(self._actual_times, actual_time) - 1))
        actual_start, actual_end = self._actual_times[index:index + 2]
        start, end = self._nominal_times[index:index + 2]
        return start + (actual_time - actual_start) / (actual_end - actual_start) * (end - start)

    def play_speech(self, *animations, run_time: float, **kwargs):
        """Play a phrase-duration effect in actual seconds without beat scaling."""
        frames = max(1, round(run_time * config.frame_rate))
        return super().play(*animations,
                            run_time=frames / config.frame_rate - (1e-8 if frames > 1 else 0),
                            **kwargs)

    def configure_timeline(self, nominal_times, actual_times):
        """Pair visual beats with final English phrase onsets and a video end."""
        if len(nominal_times) != len(actual_times) or len(nominal_times) < 2:
            raise ValueError("A narration timeline needs matching boundary lists")
        if any(b <= a for a, b in zip(nominal_times, nominal_times[1:])):
            raise ValueError("Nominal narration boundaries must increase")
        if any(b <= a for a, b in zip(actual_times, actual_times[1:])):
            raise ValueError("Speech boundaries must increase")
        if any(not math.isfinite(float(value)) for value in (*nominal_times, *actual_times)):
            raise ValueError("Timeline boundaries must be finite")
        if hasattr(self, "video_duration") and abs(actual_times[-1] - self.video_duration) > 1e-6:
            raise ValueError("The last English beat must equal the allocated video duration")
        self._nominal_times = tuple(nominal_times)
        self._actual_times = tuple(actual_times)
        self._timing_segment = 0

    def narration_time(self, nominal_time: float) -> float:
        """Translate a storyboard time to a time relative to this scene."""
        index = min(len(self._nominal_times) - 2,
                    max(0, bisect_right(self._nominal_times, nominal_time) - 1))
        start, end = self._nominal_times[index:index + 2]
        actual_start, actual_end = self._actual_times[index:index + 2]
        return actual_start + (nominal_time - start) / (end - start) * (actual_end - actual_start)

    def play(self, *args, **kwargs):
        # Scene.wait calls self.play with a Wait animation and no run_time kwarg;
        # those durations are already measured against the audio clock.
        if hasattr(self, "_timing_segment") and "run_time" in kwargs:
            index = self._timing_segment
            nominal_start, nominal_end = self._nominal_times[index:index + 2]
            actual_start, actual_end = self._actual_times[index:index + 2]
            factor = min(1.0, (actual_end - actual_start) / (nominal_end - nominal_start))
            frames = max(1, round(kwargs["run_time"] * factor * config.frame_rate))
            # np.arange can otherwise include an extra frame at a float endpoint.
            kwargs["run_time"] = frames / config.frame_rate - (1e-8 if frames > 1 else 0)
        return super().play(*args, **kwargs)

    def _hold_to(self, nominal_deadline: float):
        deadline = self._narration_origin + self.narration_time(nominal_deadline)
        frames = round(deadline * config.frame_rate) - round(self.time * config.frame_rate)
        if frames < 0:
            raise ValueError(
                f"Animation overran speech boundary {deadline:.3f}s by {-frames} frames"
            )
        if frames:
            settings = getattr(self, "voiceover_settings", None)
            track = getattr(self, "voiceover_track", None)
            frozen = bool(settings is not None and
                          (not settings.subtitles or not getattr(track, "cues", [])))
            # Cairo freezes int(duration / frame_dt) frames, while animated waits
            # use arange. The opposite endpoint nudges keep both paths exact.
            duration = frames / config.frame_rate + (1e-8 if frozen else -(1e-8 if frames > 1 else 0))
            self.wait(duration, frozen_frame=frozen)
        self._timing_segment = min(
            len(self._nominal_times) - 2,
            max(0, bisect_right(self._nominal_times, nominal_deadline) - 1),
        )

    def _add_captions(self, cues):
        """Reveal one centered phrase word by word at acoustic speech onsets."""
        if not self.voiceover_settings.subtitles or not cues:
            return
        has_audio = bool(getattr(getattr(self, "voiceover_track", None), "audio_path", None))
        if has_audio and any(not cue.get("words") for cue in cues):
            raise FileNotFoundError(
                "Progressive subtitles need word_timing.json beside the existing audio. "
                "Run: python Visualization/tools/prepare_captions.py (no audio is generated)."
            )
        # Measure actual glyph width before choosing breaks. The complete line
        # is positioned once, so revealing another word never recenters it.
        measured = {}

        def caption_text(text):
            if text not in measured:
                measured[text] = Text(text.replace("*", ""), font=FONT, font_size=self.CAPTION_FONT_SIZE,
                                      color=FOREGROUND,
                                      disable_ligatures=True)
            return measured[text]

        phrases = split_caption_cues(cues, preview=not has_audio)
        cues = []
        for phrase in phrases:
            if caption_text(phrase["text"]).width <= 12.7:
                cues.append(phrase)
            else:
                cues.extend(split_caption_cues(
                    [phrase], fits=lambda text: caption_text(text).width <= 12.7))
        captions = []
        word_groups = []
        for cue in cues:
            caption = caption_text(cue["text"]).copy()
            if caption.width > 12.7:
                # Only a single indivisible token can reach this fallback.
                caption.scale_to_fit_width(12.7)
            captions.append(caption.move_to([0, self.CAPTION_Y, 0]).set_z_index(20).set_opacity(0))
            display_text = cue["text"].replace("*", "")
            groups = [caption[match.start():match.end()]
                      for match in re.finditer(r"\S+", display_text)]
            if len(groups) != len(cue["words"]):
                raise ValueError("Caption Markdown presentation changed the aligned word count")
            word_groups.append(groups)
        active = [-1, -1]
        starts = [cue["start"] for cue in cues]
        word_starts = [[word["start"] for word in cue["words"]] for cue in cues]
        # Cairo snapshots the flattened mobject family at each play's start.
        # Removing a caption from this group inside an updater leaves its old
        # glyphs in that snapshot until the play ends. Keep the family stable
        # and change visibility so only the active phrase is ever painted.
        holder = VGroup(*captions).set_z_index(20)

        def update_caption(group):
            elapsed = self.time - self._narration_origin
            index = bisect_right(starts, elapsed) - 1
            current = index if index >= 0 and elapsed < cues[index]["end"] else -1
            if current != active[0]:
                if active[0] >= 0:
                    captions[active[0]].set_opacity(0)
                active[:] = [current, -1]
            if current >= 0:
                count = bisect_right(word_starts[current], elapsed)
                if count != active[1]:
                    # Keep every glyph in Cairo's snapshot throughout a play;
                    # change opacity only, including at phrase replacements.
                    captions[current].set_opacity(0)
                    for word in word_groups[current][:count]:
                        word.set_opacity(1)
                    active[1] = count

        holder.add_updater(update_caption)
        update_caption(holder)
        self.add(holder)

