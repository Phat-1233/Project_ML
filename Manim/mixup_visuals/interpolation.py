"""Pixel interpolation on a shared uint8 RGB scale, without changing inputs."""

import numpy as np


def mixup_pixels(cat: np.ndarray, dog: np.ndarray, cat_weight: float) -> np.ndarray:
    """Blend corresponding RGB pixels; round only for the displayed image.

    ``cat_weight`` always belongs to Cat, including in subsequent scenes.
    Requiring equally shaped uint8 arrays keeps both inputs on the same scale.
    """
    if not np.isfinite(cat_weight) or not 0 <= cat_weight <= 1:
        raise ValueError("Cat weight must be finite and between 0 and 1")
    if cat.shape != dog.shape or cat.ndim != 3 or cat.shape[-1] != 3:
        raise ValueError("Mixup needs equally shaped RGB images")
    if cat.dtype != np.uint8 or dog.dtype != np.uint8:
        raise ValueError("Both RGB images must use the same uint8 [0, 255] scale")
    mixed = cat_weight * cat.astype(np.float64) + (1 - cat_weight) * dog
    return np.rint(mixed).astype(np.uint8)
