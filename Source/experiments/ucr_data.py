"""Nạp dữ liệu chuỗi thời gian UCR cho exp36_ucr.py (chỉ cần numpy).

Thứ tự tìm dữ liệu (nguồn thực tế được in ra và ghi vào config.json của mỗi lần chạy):
  1. --ucr-dir nếu có truyền
  2. /kaggle/input/** (khi đã Add Input một Kaggle Dataset chứa file UCR)
  3. <data-dir>/UCR/<tên>/ (bản đã tải ở lần chạy trước)
  4. Tải zip từ timeseriesclassification.com (trên Kaggle cần bật Internet: On).
     Thực tế (12/2026) trang này trả về 403 khi tải bằng code -> nên upload tay, xem kaggle/README.md.

Đọc được 3 định dạng file: .tsv (UCR 2018), .txt (nhãn ở cột đầu), .ts (aeon).
Giữ nguyên split train/test gốc của UCR, không chuẩn hóa thêm (dữ liệu UCR đã
được z-normalize theo từng chuỗi).
"""
from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Lấy từ DataSummary.csv của UCR Archive 2018: (số mẫu train, test, số lớp, độ dài chuỗi).
# Dùng để kiểm tra đã nạp đúng dữ liệu.
EXPECTED = {
    "ECG200": (100, 100, 2, 96),
    "ECG5000": (500, 4500, 5, 140),
    "FordA": (3601, 1320, 2, 500),
}

URLS = [
    "https://timeseriesclassification.com/aeon-toolkit/{name}.zip",
    "https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip",
    "http://www.timeseriesclassification.com/Downloads/{name}.zip",
]
KAGGLE_INPUT = Path("/kaggle/input")
EXTS = (".tsv", ".txt", ".ts")


@dataclass
class UCRData:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    classes: list
    source: str
    files: tuple

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def length(self) -> int:
        return self.X_train.shape[1]


# ---- đọc file ----
def _canon_label(s: str) -> str:
    """'1', '1.0', ' 1' -> '1' để nhãn train/test khớp nhau dù khác cách ghi."""
    s = s.strip()
    try:
        v = float(s)
        return str(int(v)) if v.is_integer() else repr(v)
    except ValueError:
        return s


def _read_ts(path: Path):
    rows, labels, in_data = [], [], False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if not in_data:
                in_data = s.lower().startswith("@data")
                continue
            *dims, lab = s.split(":")
            if len(dims) != 1:
                raise ValueError(f"{path}: chỉ hỗ trợ chuỗi 1 chiều (univariate)")
            rows.append([float(v) for v in dims[0].split(",")])
            labels.append(lab)
    return rows, labels


def _read_table(path: Path):
    """Mỗi dòng: nhãn rồi tới các giá trị; cách nhau bởi tab, dấu cách hoặc dấu phẩy."""
    rows, labels = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = re.split(r"[,\s]+", s)
            labels.append(parts[0])
            rows.append([float(v) for v in parts[1:]])
    return rows, labels


def read_split(path) -> tuple[np.ndarray, list]:
    path = Path(path)
    rows, labels = _read_ts(path) if path.suffix == ".ts" else _read_table(path)
    lens = {len(r) for r in rows}
    if len(lens) != 1:
        raise ValueError(f"{path}: các chuỗi dài không bằng nhau {sorted(lens)[:5]}")
    X = np.asarray(rows, dtype=np.float32)
    if np.isnan(X).any():
        raise ValueError(f"{path}: có giá trị thiếu (NaN)")
    return X, [_canon_label(l) for l in labels]


# ---- tìm / tải ----
def _find(root: Path, name: str):
    if not root.is_dir():
        return None
    for ext in EXTS:
        tr = sorted(root.rglob(f"{name}_TRAIN{ext}"))
        for t in tr:
            te = t.with_name(f"{name}_TEST{ext}")
            if te.exists():
                return t, te
    return None


def _download(name: str, dest: Path) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    errors = []
    for tpl in URLS:
        url = tpl.format(name=name)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for m in z.namelist():  # bỏ qua đường dẫn lạ trong zip
                    if m.startswith("/") or ".." in Path(m).parts:
                        continue
                    z.extract(m, dest)
            return url
        except Exception as e:  # thử URL kế tiếp
            errors.append(f"  {url}: {e}")
    raise RuntimeError(
        f"Không tải được {name}.\n" + "\n".join(errors) +
        "\nCách sửa: (a) Kaggle -> Settings -> Internet: On, hoặc "
        "(b) Add Input một dataset chứa file "
        f"{name}_TRAIN/{name}_TEST (.tsv/.txt/.ts), hoặc truyền --ucr-dir."
    )


def load_ucr(name: str, data_dir: str = "./data", ucr_dir: str | None = None,
             check: bool = True) -> UCRData:
    cache = Path(data_dir) / "UCR" / name
    found, source = None, None
    if ucr_dir:
        found = _find(Path(ucr_dir), name)
        if not found:
            raise FileNotFoundError(f"Không thấy {name}_TRAIN/_TEST trong --ucr-dir={ucr_dir}")
        source = "ucr_dir"
    if not found:
        found, source = _find(KAGGLE_INPUT, name), "kaggle_input"
    if not found:
        found, source = _find(cache, name), "cache"
    if not found:
        url = _download(name, cache)
        found, source = _find(cache, name), f"download {url}"
        if not found:
            raise FileNotFoundError(f"Đã tải {url} nhưng không thấy file {name}_TRAIN/_TEST trong zip")

    tr_path, te_path = found
    Xtr, ltr = read_split(tr_path)
    Xte, lte = read_split(te_path)

    def key(c):  # nhãn số thì xếp theo số, không thì theo chữ
        try:
            return (0, float(c), "")
        except ValueError:
            return (1, 0.0, c)

    classes = sorted(set(ltr), key=key)
    idx = {c: i for i, c in enumerate(classes)}
    unknown = set(lte) - set(idx)
    if unknown:
        raise ValueError(f"{name}: tập test có nhãn không có trong train: {sorted(unknown)}")
    ytr = np.array([idx[c] for c in ltr], dtype=np.int64)
    yte = np.array([idx[c] for c in lte], dtype=np.int64)

    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError(f"{name}: độ dài train {Xtr.shape[1]} khác test {Xte.shape[1]}")
    if check and name in EXPECTED:
        got = (len(ytr), len(yte), len(classes), Xtr.shape[1])
        if got != EXPECTED[name]:
            raise ValueError(f"{name}: (train, test, lớp, độ dài) = {got}, "
                             f"khác DataSummary của UCR {EXPECTED[name]}. Sai file dữ liệu?")

    return UCRData(name, Xtr, ytr, Xte, yte, classes,
                   f"{source}: {tr_path.parent}", (str(tr_path), str(te_path)))
