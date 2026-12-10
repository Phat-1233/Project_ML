"""Chapter metadata shared by Manim, the timeline, rendering and combination."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chapter:
    number: int
    label: str
    title: str
    subtitle: str
    before_scene: int
    seconds: float = 3.6

    @property
    def key(self):
        return f"chapter{self.number:02d}"

    @property
    def indicator(self):
        return f"MIXUP • CHAPTER {self.number:02d} / 05"


CHAPTERS = (
    Chapter(1, "Problem", "The Problem with ERM",
            "Why minimizing training error is not enough?", 0),
    Chapter(2, "Idea", "The Mixup Idea",
            "Learning from combinations of training examples", 3),
    Chapter(3, "Math", "The Mathematics of Mixup",
            "Interpolating inputs and their corresponding labels", 5),
    Chapter(4, "Mechanism", "Why Mixup Works",
            "Regularization and improved generalization", 7),
    Chapter(5, "Results", "Experimental Evidence",
            "Evaluating Mixup under different learning conditions", 10),
)
CHAPTER_BY_KEY = {chapter.key: chapter for chapter in CHAPTERS}


def chapter_metadata(number):
    if type(number) is not int or not 1 <= number <= len(CHAPTERS):
        raise ValueError("Chapter index must be an integer from 1 to 5")
    return CHAPTERS[number - 1]


def clip_label(key):
    return f"Chapter {CHAPTER_BY_KEY[key].number:02d}" if key in CHAPTER_BY_KEY else f"Scene {key:02d}"
