"""Small shared adapters for phrase-anchored English animation beats."""


def configure_english_timeline(scene, nominal_times, phrases):
    """Resolve interior anchors from final word timing, keeping the video end.

    Silent layout previews use storyboard anchors. A voiced preview must find
    every phrase; no historic audio, paragraph count, or fallback can satisfy it.
    An anchor can be ``(phrase, occurrence)`` for a repeated source phrase.
    """
    if len(phrases) != len(nominal_times) - 2:
        raise ValueError("Each interior English beat needs one phrase anchor")
    if scene.voiceover_track.audio_path:
        actual = [0]
        for anchor in phrases:
            phrase, occurrence = anchor if isinstance(anchor, tuple) else (anchor, 1)
            actual.append(scene.phrase_time(phrase, occurrence))
        actual.append(scene.video_duration)
    else:
        actual = [*nominal_times[:-1], scene.video_duration]
        if nominal_times[-2] >= scene.video_duration:
            actual = [value * scene.video_duration / nominal_times[-1]
                      for value in nominal_times]
    scene.configure_timeline(nominal_times, actual)


def hold_phrase(scene, phrase, nominal_fallback, occurrence=1):
    """Reach this recording's phrase onset; fallback is for silent layout only."""
    nominal = nominal_fallback
    if scene.voiceover_track.audio_path:
        nominal = scene.nominal_time(scene.phrase_time(phrase, occurrence))
    scene._hold_to(nominal)


def phrase_run_time(scene, phrase, nominal_fallback, occurrence=1):
    """Express an acoustic phrase duration in the current beat's play units."""
    if not scene.voiceover_track.audio_path:
        return nominal_fallback
    start, end = scene.phrase_span(phrase, occurrence)
    index = scene._timing_segment
    nominal_start, nominal_end = scene._nominal_times[index:index + 2]
    actual_start, actual_end = scene._actual_times[index:index + 2]
    factor = min(1.0, (actual_end - actual_start) / (nominal_end - nominal_start))
    return (end - start) / factor
