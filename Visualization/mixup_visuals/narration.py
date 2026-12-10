"""Read the spoken script directly from the scene specification.

The specification is the source of truth: no paraphrasing, pronunciation
substitutions, or manual subtitle copy is maintained here.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import re


@dataclass(frozen=True)
class SceneNarration:
    scene_id: int
    title: str
    paragraphs: tuple[str, ...]
    expected_duration: float
    leading_silence_seconds: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.leading_silence_seconds) or self.leading_silence_seconds < 0:
            raise ValueError("Audio lead-in must be finite and nonnegative")

    @property
    def text(self) -> str:
        return "\n\n".join(self.paragraphs)


_SCENE_HEADING = re.compile(r"^## Scene (\d+)\s*[—–-]\s*(.+)$", re.MULTILINE)
_DURATION = re.compile(r"\*\*Thời lượng:\*\*\s*(\d+(?:\.\d+)?)\s*giây")
_AUDIO_LEAD_IN = re.compile(r"^\*\*Audio lead-in:\*\*\s*(.+)$", re.MULTILINE)
_NARRATION = re.compile(r"^### Narration\s*$", re.MULTILINE)
_NEXT_SECTION = re.compile(r"^#{1,3}\s+", re.MULTILINE)
_TRANSITION_LABEL = "*Câu chuyển tiếp nguyên văn:*"


def load_narrations(spec_path: Path) -> dict[int, SceneNarration]:
    """Extract each scene's original Narration and planned duration.

    Blank lines separate paragraphs. The transition annotation names a script
    section and is not spoken; the transition itself stays in the narration.
    Fail early on malformed scenes instead of rendering a silent scene.
    """
    source = Path(spec_path).read_text(encoding="utf-8-sig")
    headings = list(_SCENE_HEADING.finditer(source))
    if not headings:
        raise ValueError(f"No scene headings found in {spec_path}")
    result: dict[int, SceneNarration] = {}
    for index, heading in enumerate(headings):
        scene_id = int(heading.group(1))
        if scene_id in result:
            raise ValueError(f"Duplicate Scene {scene_id:02d} in {spec_path}")
        end = headings[index + 1].start() if index + 1 < len(headings) else len(source)
        section = source[heading.end():end]
        narration_heading = _NARRATION.search(section)
        duration = _DURATION.search(section)
        if narration_heading is None or duration is None:
            raise ValueError(f"Scene {scene_id:02d} needs Narration and Thời lượng")
        narration_start = narration_heading.end()
        following_section = _NEXT_SECTION.search(section, narration_start)
        narration_end = following_section.start() if following_section else len(section)
        body = section[narration_start:narration_end].strip()
        # Remove only the exact editorial label, never the following words.
        body = "\n".join(line for line in body.splitlines()
                         if line.strip() not in {_TRANSITION_LABEL, "*Transition:*"})
        paragraphs = tuple(part.strip() for part in re.split(r"\n\s*\n", body)
                           if part.strip())
        if not paragraphs:
            raise ValueError(f"Scene {scene_id:02d} has empty Narration")
        expected_duration = float(duration.group(1))
        if expected_duration <= 0:
            raise ValueError(f"Scene {scene_id:02d} needs a positive duration")
        lead_in = _AUDIO_LEAD_IN.search(section[:narration_heading.start()])
        lead_seconds = 0.0
        if lead_in:
            value = re.fullmatch(r"(\d+(?:\.\d+)?)s", lead_in.group(1).strip())
            if value is None:
                raise ValueError(f"Scene {scene_id:02d}: Audio lead-in must be nonnegative seconds, e.g. 2s")
            lead_seconds = float(value.group(1))
        result[scene_id] = SceneNarration(
            scene_id, heading.group(2).strip(), paragraphs, expected_duration, lead_seconds,
        )
    return result


_SENTENCE_END = re.compile(r'''[.!?]+["'”’»\)\]]*(?=\s|$)''')
_ABBREVIATIONS = frozenset({
    "dr.", "mr.", "mrs.", "ms.", "prof.", "fig.", "eq.", "vs.",
    "e.g.", "i.e.", "v.v.", "v.d.",
})


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return exact sentence slices, excluding separating whitespace.

    A period only ends a sentence before whitespace/end of text, so decimal
    numbers such as ``0.7`` and ``5.6%`` stay intact. Punctuation inside inline
    or display math is ignored. Markdown escapes remain part of every slice.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    math_ranges = [match.span() for match in re.finditer(
        r"(?<!\\)\$\$[\s\S]*?(?<!\\)\$\$|(?<!\\)\$[^$]*?(?<!\\)\$", text,
    )]
    for ending in _SENTENCE_END.finditer(text):
        if any(left <= ending.start() < right for left, right in math_ranges):
            continue
        token_start = text.rfind(" ", start, ending.start()) + 1
        token = text[token_start:ending.end()].strip().lower()
        if token in _ABBREVIATIONS:
            continue
        while start < ending.end() and text[start].isspace():
            start += 1
        if start < ending.end():
            spans.append((start, ending.end()))
        start = ending.end()
    while start < len(text) and text[start].isspace():
        start += 1
    end = len(text.rstrip())
    if start < end:
        spans.append((start, end))
    return spans


def split_sentences(text: str) -> list[str]:
    return [text[start:end] for start, end in sentence_spans(text)]
