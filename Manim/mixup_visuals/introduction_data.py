"""Scene00's selected ERM evidence; preparation and rendering share validation."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets/cifar100"
EXPERIMENT = ROOT.parent / "Source/results/intro_element"
PREPARE_COMMAND = (r".\.venv\Scripts\python.exe "
                   r"Visualization\tools\prepare_intro_assets.py")
# Order is deliberately x_j, midpoint, x_i: the exports use the reverse of
# the intro's left-to-right order. These are acceptance criteria, not results
# inferred from pixels or invented model outputs.
SELECTED = (
    (1, 7758, "spider", .9994, 27735, "orange", .9992, "bowl", 1.0),
    (8, 28909, "chimpanzee", .9999, 9059, "rose", .9941, "aquarium_fish", .9999),
    (3, 22868, "butterfly", 1.0, 7627, "mushroom", .9999, "squirrel", 1.0),
    (7, 8545, "bicycle", 1.0, 31376, "lion", 1.0, "leopard", .9999),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def confidence_text(value):
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Confidence must be finite and between zero and one")
    return "≈100%" if value == 1.0 else f"{value * 100:.2f}%"


def display_class(value):
    return value.replace("_", " ").capitalize()


def midpoint_pixels(left, right):
    """Keep exact half-integer RGB values until the final display conversion."""
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != (32, 32, 3) or right.shape != left.shape:
        raise ValueError("Intro inputs must be matching 32×32 RGB images")
    if left.dtype != np.uint8 or right.dtype != np.uint8:
        raise ValueError("Intro source pixels must be unmodified uint8 RGB")
    return (left.astype(np.float32) + right.astype(np.float32)) / 2


def selected_predictions(source):
    """Read only ERM outputs, checking all indices, endpoints and confidences."""
    if source["config"]["dataset"] != "cifar100" or source["config"]["model"] != "preact_resnet18":
        raise ValueError("Scene00 requires CIFAR-100 / PreAct ResNet-18 evidence")
    result = []
    for number, li, lc, lp, ri, rc, rp, mc, mp in SELECTED:
        pair = source["pairs"][number - 1]
        grid = pair["lambdas"]
        if any(grid.count(value) != 1 for value in (0.0, .5, 1.0)):
            raise ValueError(f"Pair #{number}: endpoints/midpoint must be unique")
        a, m, b = (grid.index(value) for value in (0.0, .5, 1.0))
        actual = (pair["train_index_j"], pair["y_j"], pair["erm"]["p_y_j"][a],
                  pair["train_index_i"], pair["y_i"], pair["erm"]["p_y_i"][b],
                  pair["erm_pred"][m], pair["erm"]["p_third"][m])
        if actual != (li, lc, lp, ri, rc, rp, mc, mp):
            raise ValueError(f"Pair #{number}: evidence differs from requested Scene00: {actual}")
        if (pair["erm_pred"][a] != lc or pair["erm_pred"][b] != rc or
                pair["erm_third_class_at_0.5"] != mc or pair["erm_conf_at_0.5"] != mp or
                mc in (lc, rc)):
            raise ValueError(f"Pair #{number}: inconsistent ERM predictions")
        def record(index, name, confidence, filename):
            return {"training_index": index, "predicted_class": display_class(name),
                    "confidence": confidence, "confidence_text": confidence_text(confidence),
                    "file": filename}
        result.append({"pair": number,
                       "left": record(li, lc, lp, f"train_{lc}_{li}.png"),
                       "middle": record(None, mc, mp, f"pair{number:02d}_midpoint.png"),
                       "right": record(ri, rc, rp, f"train_{rc}_{ri}.png")})
    return result


def load_intro_assets(directory=ASSETS):
    """Fail closed offline; never download, regenerate or repair during render."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = selected_predictions(manifest["evidence"])
        if manifest["pairs"] != expected or manifest["dataset"] != "CIFAR-100":
            raise ValueError("Selected evidence or image records disagree")
        required = {row[side]["file"] for row in expected for side in ("left", "middle", "right")}
        required.update(f"pair{row['pair']:02d}_midpoint.npy" for row in expected)
        if set(manifest["files"]) != required:
            raise ValueError("Incomplete Scene00 asset manifest")
        for name, checksum in manifest["files"].items():
            if Path(name).name != name or digest(directory / name) != checksum:
                raise ValueError(f"Missing/corrupt asset {directory / name}")
        for row in expected:
            images = [np.asarray(Image.open(directory / row[side]["file"]))
                      for side in ("left", "middle", "right")]
            exact = midpoint_pixels(images[0], images[2])
            saved = np.load(directory / f"pair{row['pair']:02d}_midpoint.npy", allow_pickle=False)
            if (not np.array_equal(exact, saved) or
                    not np.array_equal(np.rint(exact).astype(np.uint8), images[1])):
                raise ValueError(f"Pair #{row['pair']}: midpoint pixel verification failed")
        return manifest
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Invalid Scene00 assets at {manifest_path}: {exc}. "
                         f"Prepare before rendering: {PREPARE_COMMAND}") from exc
