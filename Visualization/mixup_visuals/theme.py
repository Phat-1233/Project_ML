"""Shared colors, typography, and safe-area conventions (16:9)."""

from manim import Text

BACKGROUND = "#10151F"
FOREGROUND = "#EDF2F7"
MUTED = "#9BA8BB"
CAT = "#5DAEFF"
DOG = "#FFAD66"
ERM = "#B9C2D0"
ACCENT = "#E8D69C"
PANEL = "#1C2635"
FONT = "Arial"


def label(value: str, size: float = 24, color: str = FOREGROUND) -> Text:
    return Text(value, font=FONT, font_size=size, color=color)
