"""Audit the video pair and preserved examples without rendering any scene."""

import ast
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manim import ValueTracker, tempconfig

from mixup_visuals.interpolation import mixup_pixels
from mixup_visuals.label_interpolation import CAT_INDEX, DOG_INDEX, interpolate_labels
from mixup_visuals.mixup_intro import MixupDiagram
from mixup_visuals.prediction_behavior import PairedPredictionInputs, load_predictions


CIFAR10 = ROOT / "assets/cifar10"
CANDIDATE = ROOT / "assets/scene08_between/candidate01_cat21739_dog28144"
PIXEL_HASHES = {
    "cat": "57e57cca7b142955d4c13894184b833c662f949611a473080fdcb4bf805f4386",
    "dog": "1ebec95d50f9d76d86743c872f165f9f40d3fef689464493fc7e88cac967063c",
}
OLD_PIXEL_HASHES = {
    "e3124e2ceeca867b52ad29e3305ce39c0d7c3acb98c87c3c6833e0fdf6730fb2",
    "d920bc307dde0dcd3b8df0b3bf667dd0d08fa44ee827f8caf616722a65e06d25",
}
AUXILIARY_FILE_HASHES = {
    "train_cat_1.png": "13df9943b0bbe94a00a88a43fda857b00a5cfd562bf84eb016d5cd5021525d3b",
    "train_cat_2.png": "c874dfc83a2b9df88619949994d2cbe3c674130d53bb989533815bd8a6a0dd05",
    "train_dog_1.png": "88e249a66ae96d7a73c6e7a941d39538375a2bcbe41256a33a9e1e01ef3003eb",
    "train_dog_2.png": "e7cc5f7f6896a4bdc8dacd18541d3850d381bd34316743f64c4b252db0618711",
    "unseen_cat_0.png": "bc1876dae20d9c63afe538f3f5893a4e552ead5a06b677b09a0da1e6dbb83b13",
    "unseen_dog_0.png": "606273233b5e5ee4042483d88aacfb29dc0704d62ac316718865777e4a83aab6",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rgb(path):
    with Image.open(path) as image:
        assert image.mode == "RGB"
        assert image.size == (32, 32)
        return np.array(image)


@pytest.fixture(scope="module")
def pair():
    return {animal: rgb(CIFAR10 / f"train_{animal}_0.png") for animal in ("cat", "dog")}


def test_shared_endpoints_are_the_selected_scene08_pair_with_frozen_source_hashes(pair):
    manifest = json.loads((CIFAR10 / "manifest.json").read_text(encoding="utf-8"))
    records = {record["file"]: record for record in manifest["images"]}
    assert manifest["dataset"] == "CIFAR-10"
    assert manifest["canonical_pair"]["x_i"] == "train_cat_0.png"
    assert manifest["canonical_pair"]["x_j"] == "train_dog_0.png"
    for animal, index, class_id in (("cat", 21739, 3), ("dog", 28144, 5)):
        pixels = pair[animal]
        record = records[f"train_{animal}_0.png"]
        np.testing.assert_array_equal(pixels, rgb(CANDIDATE / f"images/{animal}.png"))
        assert hashlib.sha256(pixels.tobytes()).hexdigest() == PIXEL_HASHES[animal]
        assert record["pixel_sha256"] == PIXEL_HASHES[animal]
        assert record["index"] == index
        assert record["class_id"] == class_id
        assert record["batch"] == "data_batch_3"
        assert record["split"] == "train"


def test_shared_endpoints_match_canonical_local_cifar_training_order_when_available(pair):
    batch_path = ROOT.parent / "Source/data/cifar-10-batches-py/data_batch_3"
    if not batch_path.exists():
        pytest.skip("Full CIFAR-10 is optional; frozen endpoint hashes are checked separately")
    assert sha256(batch_path) == "0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9"
    # Only load the trusted canonical repository batch after verifying its hash.
    with batch_path.open("rb") as handle:
        batch = pickle.load(handle, encoding="bytes")
    pixels = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    for animal, local_index, class_id in (("cat", 1739, 3), ("dog", 8144, 5)):
        assert batch[b"labels"][local_index] == class_id
        np.testing.assert_array_equal(pair[animal], pixels[local_index])


@pytest.mark.parametrize("filename,expected", AUXILIARY_FILE_HASHES.items())
def test_other_training_and_unseen_examples_are_byte_identical(filename, expected):
    assert sha256(CIFAR10 / filename) == expected


def test_scene00_source_and_all_manifested_cifar100_assets_are_unchanged():
    assert sha256(ROOT / "scene00_introduction.py") == (
        "ac1c0851f6e067910ac5de00881b47f05eb0e22eb7148f79acd9eccf97345503")
    directory = ROOT / "assets/cifar100"
    assert sha256(directory / "manifest.json") == (
        "f271d1396713ec5c4ec4c867364f891e0ec101adeb4ef1d846a48d0d1cceadc3")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] == "CIFAR-100"
    for filename, expected in manifest["files"].items():
        assert sha256(directory / filename) == expected


def test_recorded_scene08_inputs_and_shared_images_have_identical_pixels(pair):
    predictions = load_predictions()
    assert predictions.manifest["lambda_convention"] == "lambda*Cat + (1-lambda)*Dog"
    for animal in ("cat", "dog"):
        np.testing.assert_array_equal(getattr(predictions, f"{animal}_pixels"), pair[animal])
        assert predictions.manifest["images"][animal]["index"] == {"cat": 21739, "dog": 28144}[animal]


def test_all_101_interpolations_and_training_targets_use_lambda_for_cat(pair):
    cat, dog = pair["cat"], pair["dog"]
    original_cat, original_dog = cat.copy(), dog.copy()
    hashes = set()
    for weight in np.arange(101) / 100:
        displayed = mixup_pixels(cat, dog, float(weight))
        # Independently bound each displayed channel by the unquantized convex sum.
        exact = weight * cat.astype(np.float64) + (1 - weight) * dog.astype(np.float64)
        assert displayed.dtype == np.uint8
        assert displayed.shape == (32, 32, 3)
        assert np.max(np.abs(displayed.astype(float) - exact)) <= 0.5 + 1e-12
        target = interpolate_labels(float(weight))
        assert CAT_INDEX == 3 and DOG_INDEX == 5
        assert target[CAT_INDEX] == weight
        assert target[DOG_INDEX] == 1 - weight
        assert target.sum() == 1
        assert np.count_nonzero(np.delete(target, [CAT_INDEX, DOG_INDEX])) == 0
        hashes.add(hashlib.sha256(displayed.tobytes()).hexdigest())
    assert len(hashes) == 101
    np.testing.assert_array_equal(mixup_pixels(cat, dog, 1), cat)
    np.testing.assert_array_equal(mixup_pixels(cat, dog, 0), dog)
    np.testing.assert_array_equal(cat, original_cat)
    np.testing.assert_array_equal(dog, original_dog)


def test_scene13_retains_the_three_ordered_cat_weights_and_new_pair_blends(pair):
    tree = ast.parse((ROOT / "scene13_conclusion.py").read_text(encoding="utf-8"))
    weights = [ast.literal_eval(node.iter.args[1]) for node in ast.walk(tree)
               if isinstance(node, ast.For) and isinstance(node.iter, ast.Call)
               and isinstance(node.iter.func, ast.Name) and node.iter.func.id == "zip"
               and len(node.iter.args) == 2]
    assert weights == [(0.75, 0.5, 0.25)]
    source = (ROOT / "scene13_conclusion.py").read_text(encoding="utf-8")
    assert 'self.cat, self.dog = image_card("cat"), image_card("dog")' in source
    assert "mixup_pixels(cat_pixels, dog_pixels, weight)" in source
    for weight, expected_center in zip(weights[0], ((37, 36, 31), (72, 70, 62), (107, 103, 93))):
        actual = mixup_pixels(pair["cat"], pair["dog"], weight)
        assert tuple(actual[16, 16]) == expected_center


def test_derivation_manifest_binds_all_blends_and_pixel_crops_to_the_shared_pair(pair):
    metadata = json.loads((CIFAR10 / "canonical_pair.json").read_text(encoding="utf-8"))
    assert metadata["lambda_convention"] == "lambda*Cat + (1-lambda)*Dog"
    cat, dog = pair["cat"], pair["dog"]
    samples = metadata["display_interpolations"]
    assert [entry["lambda"] for entry in samples] == list(np.arange(101) / 100)
    for entry in samples:
        weight = entry["lambda"]
        exact = weight * cat.astype(np.float64) + (1 - weight) * dog.astype(np.float64)
        displayed = mixup_pixels(cat, dog, weight)
        assert hashlib.sha256(exact.astype("<f8").tobytes()).hexdigest() == entry["exact_float64_sha256"]
        assert hashlib.sha256(displayed.tobytes()).hexdigest() == entry["display_rgb_sha256"]
    assert [demo["pixel"] for demo in metadata["pixel_visualizations"]] == [[16, 16], [20, 20]]
    for demo in metadata["pixel_visualizations"]:
        row, column = demo["pixel"]
        weight = demo["lambda"]
        exact = weight * cat.astype(np.float64) + (1 - weight) * dog.astype(np.float64)
        displayed = mixup_pixels(cat, dog, weight)
        assert demo["cat_rgb"] == cat[row, column].tolist()
        assert demo["dog_rgb"] == dog[row, column].tolist()
        assert demo["exact_rgb"] == exact[row, column].tolist()
        assert demo["display_rgb"] == displayed[row, column].tolist()
        r0, r1, c0, c1 = demo["crop_bounds"]
        assert (r1 - r0, c1 - c0) == (5, 5)
        assert (r0 + 2, c0 + 2) == (row, column)
        for name, array in (("cat", cat), ("dog", dog), ("mix", displayed)):
            assert hashlib.sha256(array[r0:r1, c0:c1].tobytes()).hexdigest() == demo["crop_pixel_sha256"][name]


def test_shared_checksum_file_covers_endpoints_manifest_and_derived_metadata():
    checksums = json.loads((CIFAR10 / "checksums.json").read_text(encoding="utf-8"))
    assert {"train_cat_0.png", "train_dog_0.png", "manifest.json", "canonical_pair.json"} <= checksums.keys()
    assert set(AUXILIARY_FILE_HASHES) <= checksums.keys()
    for filename, expected in checksums.items():
        assert sha256(CIFAR10 / filename) == expected


@pytest.mark.parametrize("kind", ["mixup_diagram", "paired_prediction_inputs"])
def test_runtime_image_updaters_reproduce_all_101_recorded_blends_after_transform(pair, tmp_path, kind):
    metadata = json.loads((CIFAR10 / "canonical_pair.json").read_text(encoding="utf-8"))
    with tempconfig({"media_dir": str(tmp_path), "text_dir": str(tmp_path / "texts"),
                     "tex_dir": str(tmp_path / "Tex"), "write_to_movie": False,
                     "save_last_frame": False, "dry_run": True}):
        if kind == "mixup_diagram":
            view = MixupDiagram()
            weight = view.weight
            images = [view.image]
            source_images = [view.cat[1], view.dog[1]]
            outputs = view.result
        else:
            recorded = load_predictions()
            weight = ValueTracker(1)
            view = PairedPredictionInputs(weight, recorded.cat_pixels, recorded.dog_pixels)
            images = list(view.images)
            source_images = [view.source_cat[1], view.source_dog[1]]
            outputs = view.outputs
        outputs.scale(0.8).shift([0.2, 0.1, 0])
        centers = [image.get_center().copy() for image in images]
        dimensions = [(image.width, image.height) for image in images]
        for image in images:
            image.pixel_array[:, :, 3] = 128
        for entry in metadata["display_interpolations"]:
            weight.set_value(entry["lambda"])
            outputs.update(0)
            if kind == "mixup_diagram":
                view.bar.update(0)
                for fill, fraction in ((view.cat_fill, weight.get_value()),
                                       (view.dog_fill, 1 - weight.get_value())):
                    if fraction > 0:
                        assert fill.width == pytest.approx(view.bar_outline.width * fraction)
                    assert fill.get_fill_opacity() == pytest.approx(float(fraction > 0))
            for image, center, (width, height) in zip(images, centers, dimensions):
                actual = image.get_pixel_array()
                assert hashlib.sha256(actual[:, :, :3].tobytes()).hexdigest() == entry["display_rgb_sha256"]
                assert np.all(actual[:, :, 3] == 128)
                np.testing.assert_array_equal(image.get_center(), center)
                assert image.width == width and image.height == height
            for image, animal in zip(source_images, ("cat", "dog")):
                np.testing.assert_array_equal(image.get_pixel_array()[:, :, :3], pair[animal])
        assert not view.cat_pixels.flags.writeable
        assert not view.dog_pixels.flags.writeable


def test_no_active_native_asset_contains_either_old_main_endpoint():
    stale = []
    for path in (ROOT / "assets").rglob("*.png"):
        with Image.open(path) as image:
            if image.size == (32, 32):
                digest = hashlib.sha256(np.asarray(image.convert("RGB")).tobytes()).hexdigest()
                if digest in OLD_PIXEL_HASHES:
                    stale.append(str(path.relative_to(ROOT)))
    assert not stale, f"Old main pair still exported in active assets: {stale}"


def test_canonical_sync_check_passes_without_rewriting_assets():
    tracked_directories = (CIFAR10, ROOT / "assets/scene08_predictions")
    before = {str(path): sha256(path) for directory in tracked_directories
              for path in directory.rglob("*") if path.is_file()}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/sync_canonical_pair.py"), "--check"],
        cwd=ROOT.parent, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    after = {str(path): sha256(path) for directory in tracked_directories
             for path in directory.rglob("*") if path.is_file()}
    assert after == before
