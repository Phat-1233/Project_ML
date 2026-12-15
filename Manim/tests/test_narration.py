"""Script integrity matters: audio, subtitles, and beats share this text."""

from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.narration import load_narrations, sentence_spans, split_sentences
from mixup_visuals.video_timeline import ACTIVE_SCENE_IDS, load_video_timeline


SPEC = ROOT / "scripts" / "Mixup_Scene_Specification_EN.md"


def test_specification_parts_and_subsections_follow_the_scene_order():
    source = SPEC.read_text(encoding="utf-8")
    assert re.findall(r"^# PHẦN (\d+) ", source, re.MULTILINE) == [str(i) for i in range(6)]
    scenes = load_narrations(SPEC)
    subsections = ("1.1.", "1.2.", "2.1.", "2.2.", "3.1.", "3.2.",
                   "4.1.", "4.2.", "4.3.", "5.1.", "5.2.", "5.2.", "5.5.")
    for number, subsection in zip(ACTIVE_SCENE_IDS[1:], subsections):
        assert scenes[number].title.startswith(subsection)


def test_english_scenes_preserve_original_narration_and_active_timeline():
    source = SPEC.read_text(encoding="utf-8")
    scenes = load_narrations(SPEC)
    assert list(scenes) == list(ACTIVE_SCENE_IDS)
    timeline = load_video_timeline()
    assert set(ACTIVE_SCENE_IDS) == set(scenes)
    for scene_id in ACTIVE_SCENE_IDS:
        assert scenes[scene_id].expected_duration == timeline["scenes"][str(scene_id)]["target_seconds"]
    # Independent extraction checks words/punctuation/escapes against the source.
    for scene_id, scene in scenes.items():
        section = re.search(
            rf"^## Scene {scene_id:02d} .*?^### Narration\s*\n(.*?)^### Visual elements",
            source, flags=re.MULTILINE | re.DOTALL,
        ).group(1)
        expected = section.replace("*Transition:*", "")
        assert scene.text.split() == expected.split()
        assert scene.title
        assert scene.expected_duration > 0
    assert scenes[1].paragraphs[-1] == (
        "This principle is called Empirical Risk Minimization, or ERM."
    )
    assert "x sub i and x sub j" in scenes[5].text
    assert "Suppose lambda is 0.7." in scenes[5].paragraphs


def test_modified_narration_and_duration_are_read_from_spec(tmp_path):
    changed = SPEC.read_text(encoding="utf-8").replace(
        "In machine learning,", "In this machine learning lesson,", 1,
    ).replace("**Thời lượng:** 35 giây", "**Thời lượng:** 41.5 giây", 1)
    spec = tmp_path / "spec.md"
    spec.write_text(changed, encoding="utf-8")
    scenes = load_narrations(spec)
    assert scenes[1].text.startswith("In this machine learning lesson,")
    assert scenes[1].expected_duration == 41.5
    assert scenes[2].text == load_narrations(SPEC)[2].text


@pytest.mark.parametrize("source,expected", [
    ("Lambda bằng 0.7. Cat bằng 5.6%. Dog bằng 4.2%.",
     ["Lambda bằng 0.7.", "Cat bằng 5.6%.", "Dog bằng 4.2%."]),
    (r"Hệ số bằng 1\. Đầu vào (x\_i) giữ nguyên.",
     [r"Hệ số bằng 1\.", r"Đầu vào (x\_i) giữ nguyên."]),
    ("  Câu đầu!\n\nCâu tiếp?  Đoạn cuối chưa có dấu  ",
     ["Câu đầu!", "Câu tiếp?", "Đoạn cuối chưa có dấu"]),
    (r"Công thức $a. b$ được giữ. Tiếp tục.",
     [r"Công thức $a. b$ được giữ.", "Tiếp tục."]),
    ("Xem Fig. 2. Ví dụ e.g. không tách.",
     ["Xem Fig. 2.", "Ví dụ e.g. không tách."]),
    ('“Câu đầu.” Câu tiếp.', ['“Câu đầu.”', 'Câu tiếp.']),
])
def test_sentence_spans_keep_exact_text(source, expected):
    assert split_sentences(source) == expected
    spans = sentence_spans(source)
    assert [source[start:end] for start, end in spans] == expected


def test_actual_sentences_preserve_every_nonwhitespace_character():
    for scene in load_narrations(SPEC).values():
        sentences = split_sentences(scene.text)
        assert "".join("".join(sentences).split()) == "".join(scene.text.split())
        assert all(sentence.strip() == sentence for sentence in sentences)


@pytest.mark.parametrize("body,error", [
    ("# No scenes\n", "No scene headings"),
    ("## Scene 01 — Test\n### Narration\nWords.\n", "needs Narration and Thời lượng"),
    ("## Scene 01 — Test\n**Thời lượng:** 1 giây\n### Narration\n\n### Visual elements\n", "empty Narration"),
    ("## Scene 01 — Test\n**Thời lượng:** 0 giây\n### Narration\nWords.\n", "positive duration"),
    ("## Scene 01 — Test\n**Thời lượng:** 1 giây\n### Narration\nWords.\n"
     "## Scene 01 — Duplicate\n**Thời lượng:** 1 giây\n### Narration\nWords.\n", "Duplicate Scene"),
])
def test_invalid_spec_fails_before_render(tmp_path, body, error):
    spec = tmp_path / "spec.md"
    spec.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_narrations(spec)
