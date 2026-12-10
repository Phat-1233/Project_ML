"""Shared semantic colors, typography, and safe-area conventions (16:9)."""

from manim import Text

# Core palette: class colors stay separate from method colors.
BACKGROUND = "#121417"
CAT_COLOR = "#86E3CE"
DOG_COLOR = "#FF70B7"
TEXT = "#F1F3F5"

# Supporting colors.
ERM_COLOR = "#A0A0AB"
MIXUP_COLOR = "#36C7F4"
SECONDARY_TEXT = "#9298A3"
GRID_COLOR = "#30343C"
HIGHLIGHT_COLOR = "#F6E228"
CLASS_C_COLOR = HIGHLIGHT_COLOR
ERROR_COLOR = "#F6E228"
# Cards share the video background; borders provide their separation.
PANEL_COLOR = BACKGROUND

# Semantic names used by scenes and reusable components.
CAT = CAT_COLOR
DOG = DOG_COLOR
FOREGROUND = TEXT
MUTED = SECONDARY_TEXT
ERM = ERM_COLOR
MIXUP = MIXUP_COLOR
ACCENT = HIGHLIGHT_COLOR
PANEL = PANEL_COLOR
FONT = "Arial"


def label(value: str, size: float = 24, color: str = FOREGROUND,
          *, t2c: dict[str, str] | None = None) -> Text:
    return Text(value, font=FONT, font_size=size, color=color, t2c=t2c)
