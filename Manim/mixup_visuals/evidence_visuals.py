"""Paper evidence visuals using the existing theme and verified specification data."""

import numpy as np
from manim import Axes, Line, Rectangle, VGroup
from mixup_visuals.theme import ERM, MIXUP, MUTED, FOREGROUND, PANEL, label

ARCHITECTURES = ("PreAct ResNet-18", "WideResNet-28-10", "DenseNet-BC-190")
PAPER_ERRORS = {
    "CIFAR-10": ((5.6, 4.2), (3.8, 2.7), (3.7, 2.7)),
    "CIFAR-100": ((25.6, 21.1), (19.4, 17.5), (19.0, 16.8)),
}


def method_legend(*, y=2.25):
    items = VGroup()
    for index, (name, color) in enumerate((("ERM", ERM), ("Mixup", MIXUP))):
        swatch = Rectangle(width=0.3, height=0.16, fill_color=color,
                           fill_opacity=1, stroke_width=0)
        text = label(name, 19, color).next_to(swatch, np.array([1, 0, 0]), buff=0.12)
        items.add(VGroup(swatch, text).move_to([4.25 + index * 1.25, y, 0]))
    return items


class ExperimentalBarChart:
    """The two exact Figure 3(a) series; both axes begin at zero."""

    def __init__(self, dataset):
        self.dataset = dataset
        maximum, step = (7, 1) if dataset == "CIFAR-10" else (30, 5)
        self.axes = Axes(x_range=[0, 10.5, 1], y_range=[0, maximum, step],
                         x_length=10.3, y_length=3.25, tips=False,
                         axis_config={"color": MUTED, "stroke_width": 1.3},
                         x_axis_config={"include_ticks": False},
                         y_axis_config={"include_numbers": True, "font_size": 18})
        self.axes.move_to([0.25, 0.1, 0])
        y_title = label("Test error (%) · lower is better", 20, FOREGROUND)
        y_title.move_to([-3.5, 2.1, 0])
        self.architecture_labels = VGroup()
        self.bars = {"erm": VGroup(), "mixup": VGroup()}
        self.values = {"erm": VGroup(), "mixup": VGroup()}
        for index, (name, pair) in enumerate(zip(ARCHITECTURES, PAPER_ERRORS[dataset])):
            center = 1.6 + index * 3.5
            short_name = name.replace("PreAct ResNet-18", "PreAct\nResNet-18").replace("-28-10", "\n28-10").replace("-BC-190", "\nBC-190")
            architecture = label(short_name, 20, FOREGROUND)
            architecture.move_to(self.axes.c2p(center, 0) + np.array([0, -0.47, 0]))
            self.architecture_labels.add(architecture)
            for method, value, offset, color in zip(("erm", "mixup"), pair,
                                                    (-0.37, 0.37), (ERM, MIXUP)):
                bottom = self.axes.c2p(center + offset, 0)
                top = self.axes.c2p(center + offset, value)
                bar = Rectangle(width=0.6, height=max(top[1] - bottom[1], 0.01),
                                fill_color=color, fill_opacity=0.9,
                                stroke_color=color, stroke_width=1.0)
                bar.move_to((bottom + top) / 2)
                value_label = label(f"{value:.1f}", 22, color)
                value_label.move_to(top + np.array([0, 0.18, 0]))
                self.bars[method].add(bar)
                self.values[method].add(value_label)
        self.base = VGroup(self.axes, y_title, self.architecture_labels)
        self.all = VGroup(self.base, *self.bars.values(), *self.values.values())

