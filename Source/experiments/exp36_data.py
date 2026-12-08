"""Mục 3.6: tải, làm sạch và chia 7 bộ dữ liệu UCI cho thí nghiệm dữ liệu bảng.

Bài báo (Bảng 4) chỉ nêu tên 6 bộ: Abalone, Arcene, Arrhythmia, Htru2, Iris, Phishing.
UCI có HAI bộ tên "Phishing" nên ta chạy cả hai rồi xem bộ nào khớp bài báo hơn:
    phishing_websites  (UCI id 327, 11 055 dòng, 30 đặc trưng, 2 lớp)
    website_phishing   (UCI id 379,  1 353 dòng,  9 đặc trưng, 3 lớp)

Ví dụ (chạy từ thư mục Source):
    python experiments/exp36_data.py --data-dir ./data            # tải + in bảng kiểm tra
    python experiments/exp36_data.py --data-dir ./data --no-download   # chỉ đọc file đã có

Những gì bài báo KHÔNG nói và cách nhóm chọn (cần ghi trong báo cáo):
  * Chia train/test: mỗi seed chia ngẫu nhiên 80/20, giữ tỉ lệ lớp (phân tầng).
    Riêng Arcene dùng tập train/valid chính thức (100/100) vì UCI không công bố
    nhãn tập test; với Arcene, seed chỉ đổi khởi tạo mạng và thứ tự batch.
  * Abalone: dự đoán số vòng (rings) như bài toán phân loại 28 lớp (các giá trị có mặt
    trong dữ liệu). Lỗi ERM 74% trong Bảng 4 chỉ hợp lý với cách này.
  * Hai chế độ tiền xử lý (`--preprocess`):
      raw          chỉ làm những gì BẮT BUỘC để mạng nhận được dữ liệu: mã hóa one-hot
                   cột chữ (giới tính của Abalone), điền giá trị thiếu (Arrhythmia) bằng
                   trung vị của tập train.
      standardized thêm bước chuẩn hóa z-score: x' = (x - mean_train) / std_train.
    Bảng 4 có dấu hiệu tác giả KHÔNG chuẩn hóa (Arcene: lỗi ERM 57.6% còn tệ hơn đoán
    toàn bộ là lớp đông nhất), nên `raw` là chế độ gần bài báo nhất.
  * Mọi thống kê (trung vị, mean, std) chỉ tính trên tập TRAIN rồi áp cho tập test,
    để không rò rỉ thông tin từ test sang train.
"""
from __future__ import annotations

import argparse
import io
import shutil
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

UCI = "https://archive.ics.uci.edu"
OLD = f"{UCI}/ml/machine-learning-databases"

# Kết quả bài báo, Bảng 4 (lỗi phân loại %, ERM / mixup). Bài báo chỉ ghi "Phishing"
# nên cả hai bộ phishing được so với cùng một dòng.
PAPER_TABLE4 = {
    "abalone": (74.0, 73.6),
    "arcene": (57.6, 48.0),
    "arrhythmia": (56.6, 46.3),
    "htru2": (2.0, 2.0),
    "iris": (21.3, 17.3),
    "phishing_websites": (16.3, 15.2),
    "website_phishing": (16.3, 15.2),
}

# Kích thước mong đợi theo trang mô tả của UCI: (số dòng, số cột đặc trưng gốc, số lớp có mặt).
# Dùng để kiểm tra file tải về có đúng không. Abalone 8 cột gốc -> 10 sau one-hot giới tính.
EXPECTED = {
    "abalone": (4177, 8, 28),
    "arcene": (200, 10000, 2),
    "arrhythmia": (452, 279, 13),
    "htru2": (17898, 8, 2),
    "iris": (150, 4, 3),
    "phishing_websites": (11055, 30, 2),
    "website_phishing": (1353, 9, 3),
}

ALL_DATASETS = list(EXPECTED)


# --------------------------------------------------------------------------- #
# Tải file
# --------------------------------------------------------------------------- #

@dataclass
class Source:
    """Nơi lấy dữ liệu. Thử lần lượt từng URL, URL nào tải được thì dừng.
    `zips` là file nén (được giải nén đệ quy), `files` là các file lẻ (tên lưu, URL)."""
    zips: list[str] = field(default_factory=list)
    files: list[list[tuple[str, str]]] = field(default_factory=list)


SOURCES = {
    "abalone": Source([f"{UCI}/static/public/1/abalone.zip"],
                      [[("abalone.data", f"{OLD}/abalone/abalone.data")]]),
    "arcene": Source([f"{UCI}/static/public/167/arcene.zip"],
                     [[("arcene_train.data", f"{OLD}/arcene/ARCENE/arcene_train.data"),
                       ("arcene_train.labels", f"{OLD}/arcene/ARCENE/arcene_train.labels"),
                       ("arcene_valid.data", f"{OLD}/arcene/ARCENE/arcene_valid.data"),
                       ("arcene_valid.labels", f"{OLD}/arcene/arcene_valid.labels")]]),
    "arrhythmia": Source([f"{UCI}/static/public/5/arrhythmia.zip"],
                         [[("arrhythmia.data", f"{OLD}/arrhythmia/arrhythmia.data")]]),
    "htru2": Source([f"{UCI}/static/public/372/htru2.zip", f"{OLD}/00372/HTRU2.zip"]),
    "iris": Source([f"{UCI}/static/public/53/iris.zip"],
                   [[("iris.data", f"{OLD}/iris/iris.data")]]),
    "phishing_websites": Source([f"{UCI}/static/public/327/phishing+websites.zip"],
                                [[("Training Dataset.arff", f"{OLD}/00327/Training%20Dataset.arff")]]),
    "website_phishing": Source([f"{UCI}/static/public/379/website+phishing.zip"],
                               [[("PhishingData.arff", f"{OLD}/00379/PhishingData.arff")]]),
}


def _fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "mixup-repro/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _extract_all(data: bytes, dest: Path):
    """Giải nén, kể cả zip lồng trong zip (htru2.zip của UCI chứa HTRU2.zip)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            if name.startswith(".") or "__MACOSX" in info.filename:
                continue
            blob = z.read(info)
            if name.lower().endswith(".zip"):
                _extract_all(blob, dest)
            else:
                (dest / name).write_bytes(blob)


def _find(folder: Path, *patterns: str) -> Optional[Path]:
    """Tìm file theo tên, không phân biệt hoa thường (UCI đặt tên không thống nhất)."""
    if not folder.exists():
        return None
    files = {p.name.lower(): p for p in folder.rglob("*") if p.is_file()}
    for pat in patterns:
        if pat.lower() in files:
            return files[pat.lower()]
    return None


def ensure_files(name: str, data_dir: str | Path, download: bool = True) -> Path:
    """Đảm bảo file của bộ `name` có trong <data_dir>/uci/<name>/, tải nếu thiếu.
    Có thể tự chép file vào thư mục đó (vd khi Kaggle tắt Internet) thì không cần tải."""
    folder = Path(data_dir) / "uci" / name
    if _has_required(name, folder):
        return folder
    if not download:
        raise FileNotFoundError(f"Thiếu file cho '{name}' trong {folder} (đang tắt tải về).")
    folder.mkdir(parents=True, exist_ok=True)
    src, errors = SOURCES[name], []
    for url in src.zips:
        try:
            _extract_all(_fetch(url), folder)
            if _has_required(name, folder):
                return folder
            errors.append(f"{url}: giải nén xong nhưng thiếu file cần thiết")
        except Exception as e:  # thử nguồn tiếp theo
            errors.append(f"{url}: {e}")
    for group in src.files:
        try:
            for fname, url in group:
                (folder / fname).write_bytes(_fetch(url))
            if _has_required(name, folder):
                return folder
        except Exception as e:
            errors.append(f"{group[0][1]}: {e}")
    shutil.rmtree(folder, ignore_errors=True)
    raise RuntimeError(f"Không tải được '{name}'. Đã thử:\n  " + "\n  ".join(errors))


# --------------------------------------------------------------------------- #
# Đọc từng bộ: trả về (X thô dạng DataFrame, y dạng mảng nhãn gốc)
# --------------------------------------------------------------------------- #

REQUIRED = {
    "abalone": [("abalone.data",)],
    "arcene": [("arcene_train.data",), ("arcene_train.labels",),
               ("arcene_valid.data",), ("arcene_valid.labels",)],
    "arrhythmia": [("arrhythmia.data",)],
    "htru2": [("HTRU_2.csv",)],
    "iris": [("iris.data", "bezdekIris.data")],
    "phishing_websites": [("Training Dataset.arff", "Training_Dataset.arff", "TrainingDataset.arff")],
    "website_phishing": [("PhishingData.arff",)],
}


def _has_required(name: str, folder: Path) -> bool:
    return all(_find(folder, *alts) is not None for alts in REQUIRED[name])


def _path(name: str, folder: Path, i: int = 0) -> Path:
    return _find(folder, *REQUIRED[name][i])


def _read_arff(path: Path) -> pd.DataFrame:
    """Đọc ARFF tối giản: bỏ phần khai báo (@...), comment (%), lấy các dòng sau @data.
    Hai bộ phishing chỉ chứa số nguyên -1/0/1 nên không cần parser ARFF đầy đủ."""
    rows, in_data = [], False
    for line in path.read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if s.lower().startswith("@data"):
            in_data = True
            continue
        if in_data and not s.startswith("@"):
            rows.append([float(v) for v in s.split(",")])
    return pd.DataFrame(rows)


def _read_abalone(folder):
    df = pd.read_csv(_path("abalone", folder), header=None)
    df.columns = ["sex", "length", "diameter", "height", "whole_weight",
                  "shucked_weight", "viscera_weight", "shell_weight", "rings"]
    return df.drop(columns="rings"), df["rings"].to_numpy()


def _read_arcene(folder):
    def mat(i):
        return pd.read_csv(_path("arcene", folder, i), header=None, sep=r"\s+")
    def lab(i):
        return pd.read_csv(_path("arcene", folder, i), header=None).iloc[:, 0].to_numpy()
    Xtr, ytr, Xva, yva = mat(0), lab(1), mat(2), lab(3)
    X = pd.concat([Xtr, Xva], ignore_index=True)
    y = np.concatenate([ytr, yva])
    return X, y, len(Xtr)  # số dòng train chính thức, phần còn lại là test


def _read_arrhythmia(folder):
    df = pd.read_csv(_path("arrhythmia", folder), header=None, na_values="?")
    return df.iloc[:, :-1], df.iloc[:, -1].to_numpy()


def _read_htru2(folder):
    df = pd.read_csv(_path("htru2", folder), header=None)
    return df.iloc[:, :-1], df.iloc[:, -1].to_numpy()


def _read_iris(folder):
    df = pd.read_csv(_path("iris", folder), header=None).dropna(how="all")
    return df.iloc[:, :-1], df.iloc[:, -1].to_numpy()


def _read_arff_dataset(name):
    def read(folder):
        df = _read_arff(_path(name, folder))
        return df.iloc[:, :-1], df.iloc[:, -1].to_numpy()
    return read


READERS: dict[str, Callable] = {
    "abalone": _read_abalone,
    "arcene": _read_arcene,
    "arrhythmia": _read_arrhythmia,
    "htru2": _read_htru2,
    "iris": _read_iris,
    "phishing_websites": _read_arff_dataset("phishing_websites"),
    "website_phishing": _read_arff_dataset("website_phishing"),
}


# --------------------------------------------------------------------------- #
# Chia dữ liệu và tiền xử lý
# --------------------------------------------------------------------------- #

def stratified_split(y: np.ndarray, test_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Chia chỉ số thành train/test, giữ tỉ lệ từng lớp.

    Với mỗi lớp có n mẫu: xáo trộn rồi đưa round(n·test_frac) mẫu vào test. Lớp chỉ có
    1 mẫu thì giữ ở train (Abalone có vài giá trị rings chỉ xuất hiện 1 lần; hàm
    train_test_split của sklearn sẽ báo lỗi trong trường hợp này).
    """
    rng = np.random.default_rng(seed)
    test = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        k = int(round(len(idx) * test_frac)) if len(idx) > 1 else 0
        test.extend(idx[:k].tolist())
    test = np.sort(np.array(test, dtype=int))
    train = np.setdiff1d(np.arange(len(y)), test)
    return train, test


@dataclass
class TabularSplit:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    num_classes: int
    classes: list            # nhãn gốc tương ứng với chỉ số 0..K-1
    feature_names: list
    preprocess: str
    official_split: bool     # True với Arcene

    @property
    def num_features(self) -> int:
        return self.X_train.shape[1]

    def majority_error(self) -> float:
        """Lỗi (%) trên test nếu luôn đoán lớp đông nhất của train: mốc 'đoán bừa'."""
        major = np.bincount(self.y_train, minlength=self.num_classes).argmax()
        return 100.0 * float(np.mean(self.y_test != major))


def _encode(X: pd.DataFrame) -> pd.DataFrame:
    """One-hot các cột chữ (chỉ có cột giới tính M/F/I của Abalone)."""
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if cat:
        X = pd.get_dummies(X, columns=cat, dtype=float)
    return X.astype(float)


def load_tabular(name: str, data_dir: str | Path = "./data", seed: int = 0,
                 preprocess: str = "raw", test_frac: float = 0.2,
                 download: bool = True) -> TabularSplit:
    """Trả về một lần chia train/test đã tiền xử lý, sẵn sàng đưa vào MLP.

    preprocess: "raw" | "standardized" (xem docstring đầu file).
    """
    if name not in READERS:
        raise ValueError(f"Không biết bộ '{name}'. Chọn trong: {ALL_DATASETS}")
    if preprocess not in ("raw", "standardized"):
        raise ValueError("preprocess phải là 'raw' hoặc 'standardized'")
    folder = ensure_files(name, data_dir, download)
    out = READERS[name](folder)
    n_official_train = None
    if name == "arcene":
        X, y_raw, n_official_train = out
    else:
        X, y_raw = out

    # Nhãn gốc (chữ, -1/1, 1..29, ...) -> chỉ số 0..K-1 liên tục, như CrossEntropyLoss cần.
    classes, y = np.unique(y_raw, return_inverse=True)
    X = _encode(X)
    feature_names = [str(c) for c in X.columns]
    X = X.to_numpy(dtype=np.float64)

    if n_official_train is not None:
        tr, te = np.arange(n_official_train), np.arange(n_official_train, len(y))
    else:
        tr, te = stratified_split(y, test_frac, seed)
    Xtr, Xte = X[tr].copy(), X[te].copy()

    # Điền giá trị thiếu bằng trung vị của TRAIN (Arrhythmia có '?'; cột nào toàn NaN -> 0).
    if np.isnan(Xtr).any() or np.isnan(Xte).any():
        with warnings.catch_warnings():  # cột toàn NaN -> nanmedian cảnh báo và trả NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xtr = np.where(np.isnan(Xtr), med, Xtr)
        Xte = np.where(np.isnan(Xte), med, Xte)

    if preprocess == "standardized":
        mean, std = Xtr.mean(0), Xtr.std(0)
        std = np.where(std < 1e-12, 1.0, std)  # cột hằng số: tránh chia cho 0
        Xtr, Xte = (Xtr - mean) / std, (Xte - mean) / std

    return TabularSplit(name, Xtr.astype(np.float32), y[tr].astype(np.int64),
                        Xte.astype(np.float32), y[te].astype(np.int64), len(classes),
                        classes.tolist(), feature_names, preprocess, n_official_train is not None)


# --------------------------------------------------------------------------- #
# Kiểm tra nhanh: in bảng kích thước để đối chiếu với trang UCI
# --------------------------------------------------------------------------- #

def check_table(data_dir: str | Path, datasets=None, download: bool = True) -> pd.DataFrame:
    rows = []
    for name in datasets or ALL_DATASETS:
        try:
            s = load_tabular(name, data_dir, seed=0, download=download)
            n = len(s.y_train) + len(s.y_test)
            exp_n, exp_d, exp_k = EXPECTED[name]
            rows.append({
                "dataset": name, "rows": n, "features": s.num_features, "classes": s.num_classes,
                "train": len(s.y_train), "test": len(s.y_test),
                "majority_err_%": round(s.majority_error(), 1),
                "paper_erm_%": PAPER_TABLE4[name][0],
                "ok": n == exp_n and s.num_classes == exp_k,
                "expected(rows,raw_feat,classes)": EXPECTED[name],
            })
        except Exception as e:
            rows.append({"dataset": name, "ok": False, "error": str(e)[:200]})
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--datasets", nargs="*", default=None, choices=ALL_DATASETS)
    p.add_argument("--no-download", action="store_true")
    a = p.parse_args(argv)
    df = check_table(a.data_dir, a.datasets, download=not a.no_download)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    main()
