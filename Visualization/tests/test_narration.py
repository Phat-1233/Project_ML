"""Script integrity matters: audio, subtitles, and beats share this text."""

from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.narration import load_narrations, sentence_spans, split_sentences


SPEC = ROOT / "scripts" / "Mixup_Scene_Specification.md"


def test_all_13_scenes_preserve_original_narration():
    source = SPEC.read_text(encoding="utf-8")
    scenes = load_narrations(SPEC)
    assert list(scenes) == list(range(1, 14))
    assert sum(scene.expected_duration for scene in scenes.values()) == 545
    # Independent extraction checks words/punctuation/escapes against the source.
    for scene_id, scene in scenes.items():
        section = re.search(
            rf"^## Scene {scene_id:02d} .*?^### Narration\s*\n(.*?)^### Visual elements",
            source, flags=re.MULTILINE | re.DOTALL,
        ).group(1)
        expected = section.replace("*Câu chuyển tiếp nguyên văn:*", "")
        assert scene.text.split() == expected.split()
        assert scene.title
        assert scene.expected_duration > 0
    assert scenes[1].text.endswith(
        "Nhưng liệu việc đạt được sai số thấp trên tập huấn luyện có đảm bảo "
        "khả năng tổng quát hóa của mô hình hay không?"
    )
    assert r"(x\_i)" in scenes[5].text
    assert r"1\." in scenes[5].text


def test_modified_narration_and_duration_are_read_from_spec(tmp_path):
    changed = SPEC.read_text(encoding="utf-8").replace(
        "Trong học máy,", "Trong bài học máy,", 1,
    ).replace("**Thời lượng:** 35 giây", "**Thời lượng:** 41.5 giây", 1)
    spec = tmp_path / "spec.md"
    spec.write_text(changed, encoding="utf-8")
    scenes = load_narrations(spec)
    assert scenes[1].text.startswith("Trong bài học máy,")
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
