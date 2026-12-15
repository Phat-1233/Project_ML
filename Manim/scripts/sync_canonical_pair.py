"""Synchronize the shared pair with Scene 08 and audit every derived pixel.

No rendering, inference, downloads, or changes to the original inference export.
The scene helpers generate blends/crops dynamically; canonical_pair.json records
their expected results, including all 101 display samples and both RGB demos.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mixup_visuals.canonical_pair import LAMBDA_CONVENTION, TRAIN_INDICES
from mixup_visuals.interpolation import mixup_pixels

SHARED = ROOT / "assets/cifar10"
EXPORT = ROOT / "assets/scene08_predictions"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def expected_outputs():
    exported = json.loads((EXPORT / "manifest.json").read_text(encoding="utf-8"))
    selection = exported["selection"]
    source = ROOT / "assets" / selection["source_directory"]
    if sha256((source / "manifest.json").read_bytes()) != selection["source_manifest_sha256"]:
        raise ValueError("Selected candidate manifest hash mismatch")
    manifest = json.loads((SHARED / "manifest.json").read_text(encoding="utf-8"))
    outputs, pixels, endpoints = {}, {}, {}
    for name, class_id in (("cat", 3), ("dog", 5)):
        info = exported["images"][name]
        index = TRAIN_INDICES[name]
        if (info["index"] != index or info["class_id"] != class_id
                or info["split"] != "train" or info["batch"] != "data_batch_3"):
            raise ValueError(f"Scene 08 no longer uses the selected source: {name}")
        path = EXPORT / info["exported_file"]
        content = path.read_bytes()
        if (sha256(content) != exported["artifacts_sha256"][info["exported_file"]]
                or content != (source / info["exported_file"]).read_bytes()):
            raise ValueError(f"Selected candidate image artifact mismatch: {name}")
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (32, 32):
                raise ValueError("Expected original CIFAR-10 RGB 32x32 images")
            pixels[name] = np.array(image)
        if sha256(pixels[name].tobytes()) != info["pixel_sha256"]:
            raise ValueError(f"Selected candidate pixel hash mismatch: {name}")
        filename = f"train_{name}_0.png"
        outputs[SHARED / filename] = content
        record = next(row for row in manifest["images"] if row["file"] == filename)
        record.update({
            "batch": "data_batch_3", "index": index, "batch_index": index % 10000,
            "class_id": class_id, "class": name, "split": "train",
            "pixel_sha256": info["pixel_sha256"], "file_sha256": sha256(content),
        })
        endpoints[name] = dict(record)
    manifest["canonical_pair"] = {
        "x_i": "train_cat_0.png", "x_j": "train_dog_0.png",
        "cat_train_index": TRAIN_INDICES["cat"], "dog_train_index": TRAIN_INDICES["dog"],
        "lambda_convention": LAMBDA_CONVENTION,
        "selection_source": selection["source_directory"],
        "selection_manifest_sha256": selection["source_manifest_sha256"],
        "derivations": "canonical_pair.json",
    }
    manifest["index_convention"] = (
        "index is zero-based within the complete split; batch_index is zero-based within the named batch. "
        "For data_batch_1 and test_batch the two indices are equal."
    )
    outputs[SHARED / "manifest.json"] = json_bytes(manifest)
    cat, dog = pixels["cat"], pixels["dog"]
    samples = []
    for weight in np.arange(101) / 100:
        exact = weight * cat.astype(np.float64) + (1 - weight) * dog
        displayed = mixup_pixels(cat, dog, float(weight))
        samples.append({"lambda": float(weight),
                        "exact_float64_sha256": sha256(exact.astype("<f8").tobytes()),
                        "display_rgb_sha256": sha256(displayed.tobytes())})
    demos = []
    for row, column in ((16, 16), (20, 20)):
        weight = 0.7
        exact = weight * cat.astype(np.float64) + (1 - weight) * dog
        displayed = mixup_pixels(cat, dog, weight)
        crop = (slice(row - 2, row + 3), slice(column - 2, column + 3))
        demos.append({
            "scene": "05" if row == 20 else "pixel helper default",
            "pixel": [row, column], "lambda": weight,
            "cat_rgb": cat[row, column].tolist(), "dog_rgb": dog[row, column].tolist(),
            "exact_rgb": exact[row, column].tolist(),
            "display_rgb": displayed[row, column].tolist(),
            "crop_bounds": [row - 2, row + 3, column - 2, column + 3],
            "crop_pixel_sha256": {name: sha256(array[crop].tobytes())
                                   for name, array in (("cat", cat), ("dog", dog), ("mix", displayed))},
        })
    derivations = {
        "schema_version": 1, "dataset": "CIFAR-10", "split": "train",
        "lambda_convention": LAMBDA_CONVENTION, "endpoints": endpoints,
        "selection_source": selection["source_directory"],
        "selection_manifest_sha256": selection["source_manifest_sha256"],
        "display_arithmetic": {
            "exact": "lambda*Cat.astype(float64) + (1-lambda)*Dog; RGB scale 0..255",
            "quantization": "numpy.rint on the computed float64 (nearest, ties to even), then uint8; display only",
            "exact_hash_encoding": "C-order HWC, little-endian float64",
            "inference": "Original export mixes float32 tensors /255 before Normalize, without uint8 rounding; unchanged.",
        },
        "display_interpolations": samples, "pixel_visualizations": demos,
        "augmentation_pixel_sha256": {
            "cat_horizontal_flip": sha256(cat[:, ::-1].tobytes()),
            "cat_rotate_and_scale_source": sha256(cat.tobytes()),
        },
        "runtime_derivations": {
            "scenes04_06": "MixupDiagram computes full RGB at every tracker value",
            "scene05": "PixelInterpolation reads (20,20) and nearest-neighbor 5x5 patches",
            "scene08": "PairedPredictionInputs uses the shared pair after verifying the original inference export",
            "scene13": "Full-image interpolation at lambda 0.75, 0.5, 0.25",
        },
    }
    outputs[SHARED / "canonical_pair.json"] = json_bytes(derivations)
    checksums = {path.relative_to(SHARED).as_posix(): sha256(content)
                 for path, content in outputs.items()}
    for record in manifest["images"]:
        if record["file"] not in checksums:
            checksums[record["file"]] = sha256((SHARED / record["file"]).read_bytes())
    outputs[SHARED / "checksums.json"] = json_bytes(checksums)
    # This optional report describes current Scene 10 thumbnails. Historical
    # before_changes/preservation baselines elsewhere in reports stay intact.
    report_path = ROOT / "reports/scene10_data_provenance.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for row in report["intro_images"]:
            for name, info in endpoints.items():
                if row["file"] != f"Visualization/assets/cifar10/{info['file']}":
                    continue
                row.update({
                    "training_index": info["index"], "batch": info["batch"],
                    "batch_index": info["batch_index"],
                    "file_sha256": info["file_sha256"], "pixel_sha256": info["pixel_sha256"],
                    "manifest_sha256": sha256(outputs[SHARED / "manifest.json"]),
                    "manifest_pixel_checksum_verified": True, "manifest_file_checksum_verified": True,
                    "original_export": f"scene08_predictions/images/{name}.png",
                    "identity_verification": (
                        "Shared video pair matches the selected Scene 08 candidate's original RGB and "
                        "artifact hashes; index uses the complete CIFAR-10 training split."
                    ),
                })
        outputs[report_path] = json_bytes(report)
    return outputs


def synchronize(*, check=False):
    outputs = expected_outputs()
    stale = [path for path, content in outputs.items()
             if not path.is_file() or path.read_bytes() != content]
    if check:
        if stale:
            raise ValueError("Unsynchronized canonical assets: " + ", ".join(str(p.relative_to(ROOT)) for p in stale))
    else:
        for path in stale:
            path.write_bytes(outputs[path])
    print(f"Canonical Cat[{TRAIN_INDICES['cat']}] / Dog[{TRAIN_INDICES['dog']}]: "
          f"{len(outputs)} files checked, {0 if check else len(stale)} updated; "
          "101 full-image blends and two RGB/crop demos verified. No video rendered.")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate without writing files")
    args = parser.parse_args()
    synchronize(check=args.check)
