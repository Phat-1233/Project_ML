"""Semantic breaks and exact acoustic timing for one-line progressive captions."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.captions import MAX_CHARACTERS, MAX_WORDS, phrase_ranges, split_caption_cues
from mixup_visuals.narration import load_narrations, split_sentences
from mixup_visuals.word_alignment import load_word_cues, save_word_cues, source_word_timings


def test_all_script_phrases_preserve_text_and_fit_one_readable_line():
    narrations = load_narrations(ROOT / "scripts/Mixup_Scene_Specification_EN.md")
    for narration in narrations.values():
        for text in split_sentences(narration.text):
            words = text.split()
            phrases = [" ".join(words[a:b]) for a, b in phrase_ranges(text)]
            assert " ".join(phrases).split() == words
            assert all("\n" not in part and len(part.split()) <= MAX_WORDS
                       and (len(part) <= MAX_CHARACTERS or len(part.split()) == 1)
                       for part in phrases)


def test_meaningful_clause_break_keeps_technical_units_together():
    text = "Mô hình học tốt trên dữ liệu huấn luyện, nhưng chưa chắc tổng quát hóa tốt."
    parts = [" ".join(text.split()[a:b]) for a, b in phrase_ranges(text)]
    assert parts == ["Mô hình học tốt trên dữ liệu huấn luyện,", "nhưng chưa chắc tổng quát hóa tốt."]
    text = "Nguyên lý này được gọi là Empirical Risk Minimization, viết tắt là ERM."
    parts = [" ".join(text.split()[a:b]) for a, b in phrase_ranges(text)]
    assert any("Empirical Risk Minimization" in part for part in parts)


def test_actual_font_width_can_force_an_additional_break():
    text = "Mô hình học tốt trên dữ liệu huấn luyện."
    parts = [" ".join(text.split()[a:b])
             for a, b in phrase_ranges(text, fits=lambda part: len(part) <= 24)]
    assert all(len(part) <= 24 for part in parts)
    assert " ".join(parts) == text


def test_restrictive_clause_does_not_leave_a_noun_phrase_or_auxiliary_hanging():
    text = "Những gì chúng ta có chỉ là một tập hữu hạn các mẫu huấn luyện."
    parts = [" ".join(text.split()[a:b]) for a, b in phrase_ranges(text)]
    assert parts == ["Những gì chúng ta có", "chỉ là một tập hữu hạn các mẫu huấn luyện."]


def test_irregular_acoustic_onsets_are_preserved_across_phrase_changes_and_gaps():
    text = "Mô hình học tốt trên dữ liệu huấn luyện, nhưng chưa chắc tổng quát hóa tốt."
    starts = [0.2 + i * i / 30 for i in range(len(text.split()))]
    words = [{"text": word, "start": start, "end": start + 0.04}
             for word, start in zip(text.split(), starts)]
    cue = {"text": text, "start": 0.1, "end": starts[-1] + 0.5, "words": words}
    phrases = split_caption_cues([cue])
    assert [word for part in phrases for word in part["words"]] == words
    assert phrases[0]["start"] == starts[0]
    assert phrases[0]["end"] == phrases[1]["start"] == starts[9]
    assert phrases[-1]["end"] == cue["end"]
    with pytest.raises(ValueError, match="Word timestamps"):
        split_caption_cues([{k: v for k, v in cue.items() if k != "words"}])


def test_alignment_fragments_reassemble_exact_vietnamese_words_and_punctuation():
    cue = {"text": "Hệ số 0.7 & ERM.", "start": 1.0, "end": 3.0}
    raw = [
        {"word": " Hệ", "start": 1.1, "end": 1.2},
        {"word": " số", "start": 1.3, "end": 1.4},
        {"word": " 0", "start": 1.5, "end": 1.6},
        {"word": ".7", "start": 1.6, "end": 1.8},
        {"word": " &", "start": 1.9, "end": 2.0},
        {"word": " ERM.", "start": 2.1, "end": 2.5},
    ]
    words = source_word_timings(cue, raw)
    assert [word["text"] for word in words] == cue["text"].split()
    assert words[2] == {"text": "0.7", "start": 1.5, "end": 1.8}
    with pytest.raises(ValueError, match="Incomplete"):
        source_word_timings(cue, raw[:-1])
    with pytest.raises(ValueError, match="differs"):
        source_word_timings(cue, [{**raw[0], "word": "Khác"}, *raw[1:]])
    with pytest.raises(ValueError, match="Invalid"):
        source_word_timings(cue, [{**raw[0], "start": float("nan")}, *raw[1:]])


def test_sidecar_is_bound_to_unchanged_audio_and_original_sentence_timestamps(tmp_path):
    audio = tmp_path / "narration.wav"
    audio.write_bytes(b"original recording stays intact")
    cues = [{"text": "Học máy.", "start": 0.1, "end": 1.0}]
    word_cues = [{**cues[0], "words": [
        {"text": "Học", "start": 0.2, "end": 0.5},
        {"text": "máy.", "start": 0.7, "end": 0.9},
    ]}]
    assert load_word_cues(audio, cues) is None
    save_word_cues(audio, cues, word_cues, model_name="base")
    assert load_word_cues(audio, cues) == word_cues
    assert audio.read_bytes() == b"original recording stays intact"
    with pytest.raises(ValueError, match="different audio or text"):
        load_word_cues(audio, [{**cues[0], "end": 1.1}])
    data_path = audio.with_name("word_timing.json")
    data = json.loads(data_path.read_text(encoding="utf-8"))
    data["sentences"][0]["words"][0]["text"] = "Đổi"
    data_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        load_word_cues(audio, cues)
