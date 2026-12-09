"""Kiểm tra bộ đọc dữ liệu UCR (experiments/ucr_data.py) bằng file giả, không cần mạng.

    cd Source
    python -m pytest tests/test_ucr_data.py -q
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import ucr_data  # noqa: E402
from ucr_data import load_ucr  # noqa: E402

X_TR = np.array([[0.5, 1.0, -1.0], [2.0, 0.0, 1.5], [1.0, 1.0, 1.0]], dtype=np.float32)
L_TR = ["-1", "1", "1"]
X_TE = np.array([[0.0, 0.0, 0.0], [3.0, 2.0, 1.0]], dtype=np.float32)
L_TE = ["1.0", "-1.0"]  # cách ghi khác train nhưng cùng nhãn


def _write(root: Path, name: str, fmt: str):
    root.mkdir(parents=True, exist_ok=True)
    for split, X, L in [("TRAIN", X_TR, L_TR), ("TEST", X_TE, L_TE)]:
        p = root / f"{name}_{split}.{fmt}"
        if fmt == "ts":
            lines = ["# comment", f"@problemName {name}", "@univariate true", "@classLabel true -1 1", "@data"]
            lines += [",".join(map(str, x)) + ":" + l for x, l in zip(X, L)]
        elif fmt == "tsv":
            lines = ["\t".join([l, *map(str, x)]) for x, l in zip(X, L)]
        else:  # txt kiểu cũ: cách nhau bằng dấu cách
            lines = ["  ".join([l, *map(str, x)]) for x, l in zip(X, L)]
        p.write_text("\n".join(lines) + "\n")


def test_three_formats_same_result():
    for fmt in ["ts", "tsv", "txt"]:
        with tempfile.TemporaryDirectory() as d:
            _write(Path(d) / "nested", "Toy", fmt)
            r = load_ucr("Toy", data_dir=d, ucr_dir=d)
            assert r.classes == ["-1", "1"]
            assert r.y_train.tolist() == [0, 1, 1] and r.y_test.tolist() == [1, 0]
            assert np.allclose(r.X_train, X_TR) and np.allclose(r.X_test, X_TE)
            assert r.num_classes == 2 and r.length == 3
            assert r.source.startswith("ucr_dir")


def test_cache_used_before_download():
    with tempfile.TemporaryDirectory() as d:
        _write(Path(d) / "UCR" / "Toy", "Toy", "tsv")
        old = ucr_data.KAGGLE_INPUT
        ucr_data.KAGGLE_INPUT = Path(d) / "khong_co"
        try:
            r = load_ucr("Toy", data_dir=d)
        finally:
            ucr_data.KAGGLE_INPUT = old
        assert r.source.startswith("cache")


def test_expected_shape_check():
    with tempfile.TemporaryDirectory() as d:
        _write(Path(d), "ECG200", "tsv")  # sai kích thước so với ECG200 thật
        try:
            load_ucr("ECG200", data_dir=d, ucr_dir=d)
        except ValueError as e:
            assert "DataSummary" in str(e)
        else:
            raise AssertionError("phải báo lỗi khi kích thước không khớp")
        load_ucr("ECG200", data_dir=d, ucr_dir=d, check=False)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("OK", k)
