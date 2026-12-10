"""Single-line, meaning-aware caption chunks; no audio or rendering dependencies."""

from functools import lru_cache
import re


MAX_CHARACTERS = 68
MAX_WORDS = 14

# Keep common Vietnamese units and the script's English technical terms intact.
# These affect break positions only; displayed text always comes from Narration.
_UNITS = (
    "học máy", "mục tiêu", "chúng ta", "xây dựng", "mô hình", "khả năng",
    "dự đoán", "dữ liệu", "quan sát", "tổng quát hóa", "lý thuyết",
    "sai số kỳ vọng", "sai số", "nhỏ nhất", "phân phối", "thực tế",
    "tuy nhiên", "biết trước", "tập hữu hạn", "hữu hạn", "huấn luyện", "vì vậy",
    "thay vì", "tối thiểu hóa", "hàm mất mát", "trung bình", "nguyên lý",
    "viết tắt", "đảm bảo", "giống nhau", "khác nhau", "kết quả", "chỉ là",
    "điều đó", "điều này", "có thể", "không thể", "chưa từng", "không được",
    "ràng buộc", "ngoài ra", "nói cách khác", "nói một cách khác",
    "Empirical Risk Minimization", "Expected Risk", "Data Augmentation",
    "Input Interpolation", "Label Interpolation", "one-hot", "soft label",
    "Empirical Risk", "neural network", "neural networks", "training set",
    "training samples", "training examples", "training points", "training error",
    "test error", "data augmentation", "Beta distribution", "mixing ratio",
    "mixing coefficient", "mixing strength", "loss gradient norms", "soft labels",
    "expected loss", "data distribution", "pixel values", "RGB color channel",
    "PreAct ResNet-18", "one minus lambda", "zero to one",
)
_UNIT_PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(unit) for unit in _UNITS) + r")(?!\w)",
    re.IGNORECASE,
)
_CLAUSE_START = re.compile(
    r"(?:nhưng|tuy nhiên|vì vậy|thay vì|chúng ta|mà|để|khi|nếu|hay|"
    r"trên những|trên tập|trên toàn bộ|chỉ là|bằng cách|mô hình|ngoài|đồng thời|do đó|điều này|"
    r"but|while|where|when|if|because|instead|rather than|so|however|in contrast|"
    r"as a result|in other words|with|without|by|and that's)\b",
    re.IGNORECASE,
)
_DEPENDENT = frozenset((
    "của", "và", "hoặc", "là", "một", "các", "những", "trên", "với",
    "để", "từ", "theo", "bằng", "được", "có", "sự", "về", "cho", "trong",
    "chỉ", "chưa", "đang", "sẽ", "rất", "cũng",
    "a", "an", "the", "and", "or", "of", "to", "in", "at", "for", "from",
    "with", "than", "by", "that", "these", "those", "its", "their", "our",
    "can", "may", "will", "does", "not", "is", "are", "was", "were",
))


def phrase_ranges(text, *, fits=None):
    """Return word-index ranges, preferring clauses and complete word groups.

    ``fits`` optionally measures the actual font width in the renderer. Dynamic
    programming avoids leaving a tiny trailing fragment after a greedy wrap.
    A single unusually long token is kept whole and may be scaled by the caller.
    """
    tokens = list(re.finditer(r"\S+", text))
    if not tokens:
        return []
    protected = [match.span() for match in _UNIT_PATTERN.finditer(text)]

    def boundary_cost(index):
        if index == len(tokens):
            return 0
        position = tokens[index].start()
        previous = tokens[index - 1].group()
        if any(left < position < right for left, right in protected):
            return 1000
        if previous[-1:] in ",;:—–":
            return 0
        # In "những gì chúng ta có / chỉ là ...", "có" is a complete
        # predicate rather than an auxiliary that must stay with the next word.
        if re.match(r"chỉ là\b", text[position:], re.IGNORECASE):
            return 1
        if previous.casefold() in _DEPENDENT:
            return 40
        prefix = text[:position].rstrip().casefold()
        if prefix.endswith(("có thể", "khả năng", "bằng cách", "chưa chắc")):
            return 40
        if _CLAUSE_START.match(text, position):
            return 1
        return 9

    @lru_cache(None)
    def solve(start):
        if start == len(tokens):
            return 0, ()
        best = (float("inf"), ())
        for end in range(start + 1, min(len(tokens), start + MAX_WORDS) + 1):
            part = text[tokens[start].start():tokens[end - 1].end()]
            if end > start + 1 and (len(part) > MAX_CHARACTERS or
                                    (fits is not None and not fits(part))):
                break
            remaining, ranges = solve(end)
            # Prefer readable phrases of about 45 characters, with a cost per
            # line so punctuation does not turn every short intro into a flash.
            cost = 4 + ((len(part) - 45) / 30) ** 2 + boundary_cost(end)
            # Prefer a real clause boundary when both sides of a comma have
            # enough words; keep short introductions attached to their clause.
            for comma in range(start + 5, end - 3):
                if tokens[comma].group().endswith((",", ";", ":")):
                    cost += 8
            if end - start < 3 and len(tokens) >= 3:
                cost += 8
            candidate = (cost + remaining, ((start, end), *ranges))
            if candidate[0] < best[0]:
                best = candidate
        return best

    return list(solve(0)[1])


def preview_words(cue):
    """Estimated timings for an explicitly silent, uncached storyboard only."""
    tokens = cue["text"].split()
    step = (cue["end"] - cue["start"]) / max(1, len(tokens))
    return [{"text": token, "start": cue["start"] + index * step,
             "end": cue["start"] + (index + 1) * step}
            for index, token in enumerate(tokens)]


def split_caption_cues(cues, *, fits=None, preview=False):
    """Split cues without changing text or estimating real speech timestamps."""
    result = []
    for cue in cues:
        words = cue.get("words")
        if not words:
            if not preview:
                raise ValueError("Word timestamps are required for progressive captions")
            words = preview_words(cue)
        text = " ".join(word["text"] for word in words)
        if text.split() != cue["text"].split():
            raise ValueError("Caption words differ from the original narration")
        for start, end in phrase_ranges(text, fits=fits):
            part = words[start:end]
            onset = max(cue["start"], part[0]["start"])
            # Hold the finished phrase until the next phrase starts; retain
            # sentence gaps. Never overlap the old and new lines.
            stop = min(cue["end"], words[end]["start"] if end < len(words) else cue["end"])
            if onset >= stop:
                raise ValueError("A caption phrase has no display duration; check word alignment")
            result.append({"start": onset, "end": stop,
                           "text": " ".join(word["text"] for word in part),
                           "words": [dict(word) for word in part]})
    return result
