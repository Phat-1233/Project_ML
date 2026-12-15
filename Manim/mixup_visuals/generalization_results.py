"""Measured final-checkpoint errors for Scene 09, packaged with Kaggle provenance."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path


RESULTS_DIR = Path(__file__).resolve().parents[1] / "assets/results/scene09_generalization"
RESULTS_PATH = RESULTS_DIR / "generalization_gap.json"
METHODS = ("erm", "mixup")
CHECKPOINT_SHA256 = {
    "erm": "7ef2ac445e1dad2da9e9b9d4fafa3cc04fc3b89e657aa65fc294f1d361b1e8ad",
    "mixup": "131a7b413b2073c6c2239b8fbe4b4eb23feb2053d1583af6ccd04122b3a92935",
}


@dataclass(frozen=True)
class GeneralizationRecord:
    dataset: str
    architecture: str
    method: str
    alpha: float
    seed: int
    epoch: int
    checkpoint_type: str
    train_samples: int
    test_samples: int
    train_correct: int
    test_correct: int
    train_acc: float
    train_err: float
    test_acc: float
    test_err: float
    generalization_gap: float

    def error(self, split: str) -> float:
        if split not in ("train", "test"):
            raise ValueError(f"Unknown data split: {split}")
        return getattr(self, f"{split}_err")

    def samples(self, split: str) -> int:
        self.error(split)
        return getattr(self, f"{split}_samples")

    def errors(self, split: str) -> int:
        return self.samples(split) - getattr(self, f"{split}_correct")


@dataclass(frozen=True)
class GeneralizationResults:
    records: tuple[GeneralizationRecord, ...]
    source_path: Path
    provenance_path: Path
    sha256: str

    def record(self, method: str) -> GeneralizationRecord:
        for record in self.records:
            if record.method == method:
                return record
        raise KeyError(f"Missing measured generalization result: {method}")


def load_generalization_results(path=None) -> GeneralizationResults:
    """Validate counts, units and final-checkpoint provenance without running models.

    Use the reviewed, packaged export even when Source/results exists locally.
    Never fill missing measurements with toy errors or a different checkpoint.
    """
    path = Path(path if path is not None else RESULTS_PATH).resolve()
    provenance_path = path.with_name("provenance.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != provenance["artifact_sha256"]["generalization_gap.json"]:
        raise ValueError("Scene 09 result checksum does not match its inference provenance")
    if payload.get("units") != {
        "accuracy_and_error": "percent", "generalization_gap": "percentage points",
    }:
        raise ValueError("Scene 09 expects percentage errors and a gap in percentage points")
    rows = payload["results"]
    if rows != provenance["results"]:
        raise ValueError("Scene 09 measurements differ from the provenance results")
    if len(rows) != 2 or {row["method"] for row in rows} != set(METHODS):
        raise ValueError("Scene 09 requires exactly one ERM and one Mixup result")
    records = []
    for method in METHODS:
        row = next(row for row in rows if row["method"] == method)
        expected = {"dataset": "cifar10", "architecture": "preact_resnet18",
                    "seed": 0, "epoch": 200, "checkpoint_type": "final",
                    "alpha": 0.0 if method == "erm" else 1.0,
                    "train_samples": 50_000, "test_samples": 10_000}
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{method}: incompatible Scene 09 evaluation protocol")
        record = GeneralizationRecord(**row)
        for split in ("train", "test"):
            correct, samples = row[f"{split}_correct"], row[f"{split}_samples"]
            if type(correct) is not int or type(samples) is not int or not 0 <= correct <= samples:
                raise ValueError(f"{method}/{split}: invalid prediction counts")
            accuracy = 100.0 * correct / samples
            for key, expected_value in ((f"{split}_acc", accuracy), (f"{split}_err", 100.0 - accuracy)):
                if not math.isfinite(row[key]) or not math.isclose(row[key], expected_value, rel_tol=0, abs_tol=1e-9):
                    raise ValueError(f"{method}: {key} does not match the full-dataset counts")
        if not math.isfinite(record.generalization_gap) or not math.isclose(
                record.generalization_gap, record.test_err - record.train_err, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{method}: gap must be test error minus training error")
        checkpoint = provenance["checkpoints"][method]
        if (checkpoint["checkpoint_sha256"] != CHECKPOINT_SHA256[method]
                or any(checkpoint.get(key) != expected[key] for key in (
                    "dataset", "architecture", "seed", "epoch", "checkpoint_type", "alpha"))
                or not all(checkpoint.get(key) is True for key in (
                    "strict_state_dict_load", "model_state_unchanged_verified", "checkpoint_file_unchanged_verified"))):
            raise ValueError(f"{method}: final-checkpoint identity or inference verification failed")
        history = checkpoint["verification"]["history"]
        if history.get("status") != "match" or not math.isclose(
                history["measured_test_err_percent"], record.test_err, rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{method}: resolve the final-epoch history comparison before using it in Scene 09")
        records.append(record)
    return GeneralizationResults(tuple(records), path, provenance_path, digest)
