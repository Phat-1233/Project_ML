"""The shared, original CIFAR-10 Cat/Dog pixels used throughout the video."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


ASSETS = Path(__file__).resolve().parents[1] / "assets/cifar10"
TRAIN_INDICES = {"cat": 21739, "dog": 28144}
LAMBDA_CONVENTION = "lambda*Cat + (1-lambda)*Dog"


def canonical_image_path(kind):
    if kind not in TRAIN_INDICES:
        raise ValueError(f"Unknown canonical source: {kind!r}")
    return ASSETS / f"train_{kind}_0.png"


def load_canonical_pair():
    """Validate source identity and return immutable, unmodified RGB arrays."""
    manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    if manifest["canonical_pair"]["lambda_convention"] != LAMBDA_CONVENTION:
        raise ValueError("Canonical pair lambda convention mismatch")
    records = {record["file"]: record for record in manifest["images"]}
    pixels = []
    for name, symbol, class_id in (("cat", "x_i", 3), ("dog", "x_j", 5)):
        path = canonical_image_path(name)
        info = records[path.name]
        if (manifest["canonical_pair"][symbol] != path.name
                or info["index"] != TRAIN_INDICES[name]
                or info["batch"] != "data_batch_3"
                or info["batch_index"] != TRAIN_INDICES[name] % 10000
                or info["class_id"] != class_id or info["split"] != "train"):
            raise ValueError(f"Canonical source identity mismatch: {name}")
        with Image.open(path) as source:
            if source.mode != "RGB" or source.size != (32, 32):
                raise ValueError("Canonical sources must be original 32x32 RGB")
            array = np.array(source)
        if (hashlib.sha256(array.tobytes()).hexdigest() != info["pixel_sha256"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != info["file_sha256"]):
            raise ValueError(f"Canonical source hash mismatch: {name}")
        array.setflags(write=False)
        pixels.append(array)
    return tuple(pixels)
