"""Nonuniform English acoustic cues shared by standalone-scene timing tests."""

from pathlib import Path

from mixup_visuals.voiceover import SceneVoiceover


def english_track(scene_id, anchors, *, cached=True, duration=43.8, video_duration=45):
    words = [{"text": token, "start": onset + index * 0.04,
              "end": onset + (index + 1) * 0.04}
             for phrase, onset in anchors
             for index, token in enumerate(phrase.split())]
    cues = [{"start": words[0]["start"], "end": words[-1]["end"],
             "text": " ".join(word["text"] for word in words), "words": words}] if cached else []
    return SceneVoiceover(Path(f"english_scene{scene_id:02d}.wav") if cached else None,
                          duration if cached else video_duration, cues,
                          [{"start": 0.1}] if cached else [], [], video_duration)


def bind_english_track(scene, track, video_duration=45):
    scene.voiceover_track = track
    scene.video_duration = video_duration
    scene._speech_words = [word for cue in track.cues for word in cue.get("words", [])]
    scene.sync_events = []
