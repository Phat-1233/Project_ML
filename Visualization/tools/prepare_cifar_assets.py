"""Export a fixed, documented subset of the project's local CIFAR-10 data.

Run only on the trusted CIFAR Python batches already used by this repository.
No download, augmentation, or modification of the original pixels is performed.
"""

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT.parent / "Source/data/cifar-10-batches-py"
sys.path.insert(0, str(ROOT))

from mixup_visuals.canonical_pair import TRAIN_INDICES
from scripts.sync_canonical_pair import synchronize


def export(data_dir: Path) -> None:
    output = ROOT / "assets/cifar10"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with (data_dir / "data_batch_3").open("rb") as handle:
        canonical_batch = pickle.load(handle, encoding="bytes")
    canonical_images = canonical_batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    for batch_name, split, count in [("data_batch_1", "train", 3), ("test_batch", "unseen", 1)]:
        batch_path = data_dir / batch_name
        with batch_path.open("rb") as handle:
            batch = pickle.load(handle, encoding="bytes")
        images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        labels = np.asarray(batch[b"labels"])
        for class_id, name in [(3, "cat"), (5, "dog")]:
            for number, index in enumerate(np.flatnonzero(labels == class_id)[:count]):
                filename = f"{split}_{name}_{number}.png"
                source_batch, source_index = batch_name, int(index)
                pixels = images[index]
                if split == "train" and number == 0:
                    # Replace only each main endpoint. Keep examples 1/2 and
                    # the unseen cards identical to the original subset.
                    index = TRAIN_INDICES[name]
                    source_batch, source_index = "data_batch_3", index % 10000
                    if canonical_batch[b"labels"][source_index] != class_id:
                        raise ValueError(f"Unexpected CIFAR-10 class at train[{index}]")
                    pixels = canonical_images[source_index]
                    exported = ROOT / f"assets/scene08_predictions/images/{name}.png"
                    with Image.open(exported) as image:
                        if not np.array_equal(pixels, np.array(image)):
                            raise ValueError(f"Local CIFAR-10 source differs from selected Scene 08 {name}")
                    (output / filename).write_bytes(exported.read_bytes())
                else:
                    Image.fromarray(pixels).save(output / filename)
                records.append({
                    "file": filename, "batch": source_batch, "index": int(index),
                    "class_id": class_id, "class": name, "split": split,
                    "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                })
    manifest = {
        "dataset": "CIFAR-10", "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "citation": "Alex Krizhevsky, Learning Multiple Layers of Features from Tiny Images, 2009.",
        "canonical_pair": {"x_i": "train_cat_0.png", "x_j": "train_dog_0.png"},
        "note": "Unseen cards are from test_batch; predictions in the scene are illustrative, not measured.",
        "images": records,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    synchronize()
    print(f"Exported {len(records)} unmodified 32x32 images to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    export(parser.parse_args().data_dir)
