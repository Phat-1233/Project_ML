"""Prepare Scene00 from the team's existing CIFAR-100 experiment exports.

Uses the PNGs and provenance/checksums recorded from candidates.json/info.json.
It does not download datasets, infer predictions or render any frame.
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
from mixup_visuals.introduction_data import (
    ASSETS, EXPERIMENT, digest, load_intro_assets, midpoint_pixels, selected_predictions,
)

def exported_pixels(path):
    pixels = np.asarray(Image.open(path))
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"Expected RGB experiment export: {path}")
    factor, remainder = divmod(pixels.shape[0], 32)
    if remainder or not factor or pixels.shape[1] != pixels.shape[0]:
        raise ValueError(f"Expected square nearest-neighbor export: {path}")
    native = pixels[::factor, ::factor]
    if not np.array_equal(pixels, native.repeat(factor, 0).repeat(factor, 1)):
        raise ValueError(f"Export contains resampling/cropping beyond nearest-neighbor: {path}")
    return native


def write_asset(path, payload):
    """Idempotent preparation without overwriting a different existing asset."""
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite an existing different asset: {path}")
        return
    path.write_bytes(payload)


def prepare(experiment=EXPERIMENT, output=ASSETS):
    import io
    experiment, output = map(Path, (experiment, output))
    source = json.loads((experiment / "candidates.json").read_text(encoding="utf-8"))
    rows = selected_predictions(source)
    sheets = [path for name in ("candidates.webp", "candidates.png")
              if (path := experiment / name).is_file()]
    if not sheets:
        raise FileNotFoundError(f"Missing candidates.webp or candidates.png in {experiment}")
    files, checks, provenance, pending = {}, [], [], {}

    def add(name, pixels):
        stream = io.BytesIO()
        if name.endswith(".npy"):
            np.save(stream, pixels, allow_pickle=False)
        else:
            Image.fromarray(pixels).save(stream, format="PNG")
        pending[name] = stream.getvalue()
        files[name] = hashlib.sha256(pending[name]).hexdigest()

    for row in rows:
        number = row["pair"]
        pair = source["pairs"][number - 1]
        folder = experiment / f"pair{number:02d}"
        if json.loads((folder / "info.json").read_text(encoding="utf-8")) != pair:
            raise ValueError(f"Pair #{number}: info.json differs from candidates.json")
        endpoints = []
        for side, symbol, boundary in (("left", "j", "0.0"), ("right", "i", "1.0")):
            record = row[side]
            index = record["training_index"]
            expected_label = pair[f"y_{symbol}"]
            pixels = exported_pixels(folder / f"x_{symbol}.png")
            if not np.array_equal(pixels, exported_pixels(folder / f"mix_lambda{boundary}.png")):
                raise ValueError(f"Pair #{number}: exported endpoint pixels differ")
            add(record["file"], pixels)
            endpoints.append(pixels)
            provenance.append({"file": record["file"], "split": "train", "training_index": index,
                               "class_from_experiment": expected_label,
                               "source_file": f"pair{number:02d}/x_{symbol}.png",
                               "export_sha256": digest(folder / f"x_{symbol}.png"),
                               "native_rgb_recovery": "Exact inverse of nearest-neighbor expansion; no RGB changes.",
                               "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()})
        exact = midpoint_pixels(*endpoints)
        exported_midpoint = exported_pixels(folder / "mix_lambda0.5.png")
        error = np.abs(exported_midpoint.astype(float) - exact)
        if error.max() > .5:
            raise ValueError(f"Pair #{number}: experimental midpoint inconsistent with source pixels")
        add(row["middle"]["file"], np.rint(exact).astype(np.uint8))
        add(f"pair{number:02d}_midpoint.npy", exact)
        checks.append({"pair": number, "candidate_info_equal": True,
                       "midpoint_export_sha256": digest(folder / "mix_lambda0.5.png"),
                       "midpoint_export_max_rgb_difference": float(error.max()),
                       "endpoint_labels_and_indices_verified_against_candidates_and_info": True,
                       "full_dataset_independently_verified": False})
    # Store an ERM-only evidence snapshot: no Mixup predictions feed this scene.
    evidence = {"config": {key: source["config"][key] for key in
                           ("dataset", "model", "erm_weights", "seed")},
                "pairs": [{key: value for key, value in pair.items()
                           if key not in ("mixup", "mixup_pred", "mixup_pred_at_0.5")}
                          for pair in source["pairs"]]}
    manifest = {
        "version": 2, "dataset": "CIFAR-100", "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "citation": "Alex Krizhevsky, Learning Multiple Layers of Features from Tiny Images, 2009.",
        "experiment_source": experiment.resolve().relative_to(ROOT.parent).as_posix(),
        "identity_verification": "Training indices/classes come from the supplied candidates.json and matching pairXX/info.json. Original dataset was not independently downloaded or re-indexed; use existing exports as requested.",
        "candidates_sha256": digest(experiment / "candidates.json"),
        "candidate_sheets": {path.name: digest(path) for path in sheets},
        "sheet_note": "Supplied sheet is candidates.png; no candidates.webp was supplied. Inspected as a reference only.",
        "indexing": "Zero-based original CIFAR-100 train order; fine_labels; left=x_j, right=x_i.",
        "preprocessing": {
            "source": "Existing RGB x_j/x_i PNGs, no crop, flip, color change or augmentation. Recover native 32×32 by exact inverse of their 8× nearest-neighbor expansion.",
            "reference": "Source/cifar/data.py uses affine channel normalization, which commutes with equal-weight interpolation. Experiment generation code was not supplied; consistency is checked directly against exported endpoints and midpoint PNGs.",
            "midpoint": "(left.astype(float32) + right.astype(float32)) / 2; exact float32 saved as .npy.",
            "display": "np.rint(exact_midpoint).astype(uint8) once for PNG; nearest-neighbor in Manim.",
            "export_check": "256px experiment exports are exact 8× nearest-neighbor expansions. Exact computed midpoint differs from the supplied midpoint display by at most 0.5 RGB levels; display quantization is recorded separately.",
        },
        "evidence": evidence, "pairs": rows, "images": provenance, "checks": checks, "files": files,
    }
    # Validate inputs completely before writing any assets; commit manifest last.
    output.mkdir(parents=True, exist_ok=True)
    for name, payload in pending.items():
        write_asset(output / name, payload)
    payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    manifest_path = output / "manifest.json"
    if manifest_path.is_file() and manifest_path.read_bytes() != payload:
        # Preserve the previous scene's provenance when its selected pairs or
        # source directory change. Existing image/cache files stay untouched.
        write_asset(output / f"manifest.{digest(manifest_path)[:12]}.json", manifest_path.read_bytes())
    temporary = output / "manifest.json.tmp"
    temporary.write_bytes(payload)
    temporary.replace(manifest_path)
    load_intro_assets(output)
    print(f"Verified {2 * len(rows)} original images, {len(rows)} exact float midpoints "
          f"and {len(rows)} display PNGs: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=EXPERIMENT)
    parser.add_argument("--output-dir", type=Path, default=ASSETS)
    args = parser.parse_args()
    prepare(args.experiment_dir, args.output_dir)
