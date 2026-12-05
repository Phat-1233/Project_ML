"""Kiểm tra phần dữ liệu của 3.6 trên file GIẢ có đúng định dạng UCI (không cần Internet).

    cd Source
    python -m pytest tests/test_exp36.py -q
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import exp36_data as D  # noqa: E402


def _write_fake_uci(root: Path, rng: np.random.Generator):
    """Tạo file giả cho cả 7 bộ, đúng định dạng file gốc của UCI."""
    u = root / "uci"

    d = u / "abalone"; d.mkdir(parents=True)
    rings = np.r_[1, 29, rng.integers(3, 15, 98)]           # rings=1 và 29 chỉ có 1 mẫu
    lines = [f"{rng.choice(['M', 'F', 'I'])},{','.join(f'{v:.3f}' for v in rng.random(7))},{r}"
             for r in rings]
    (d / "abalone.data").write_text("\n".join(lines) + "\n")

    d = u / "arcene" / "ARCENE"; d.mkdir(parents=True)        # file nằm trong thư mục con
    for split, n in [("train", 10), ("valid", 8)]:
        (d / f"arcene_{split}.data").write_text(
            "\n".join(" ".join(str(v) for v in rng.integers(0, 1000, 50)) + " " for _ in range(n)) + "\n")
        (d / f"arcene_{split}.labels").write_text("\n".join(str(v) for v in rng.choice([-1, 1], n)) + "\n")

    d = u / "arrhythmia"; d.mkdir(parents=True)
    rows = []
    for _ in range(60):
        vals = [f"{v:.1f}" for v in rng.normal(size=20)]
        vals[3] = "?"                                         # cột toàn thiếu
        if rng.random() < 0.3:
            vals[5] = "?"
        rows.append(",".join(vals + [str(rng.choice([1, 2, 10, 16]))]))
    (d / "arrhythmia.data").write_text("\n".join(rows) + "\n")

    d = u / "htru2"; d.mkdir(parents=True)
    inner = io.BytesIO()                                      # zip lồng zip như UCI
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("HTRU_2.csv", "\n".join(
            ",".join(f"{v:.4f}" for v in rng.normal(size=8)) + f",{int(rng.random() < .1)}"
            for _ in range(200)) + "\n")
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("HTRU2.zip", inner.getvalue())
    D._extract_all(outer.getvalue(), d)

    d = u / "iris"; d.mkdir(parents=True)
    names = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
    (d / "iris.data").write_text("\n".join(
        f"{','.join(f'{v:.1f}' for v in rng.random(4) * 7)},{names[i % 3]}" for i in range(30)) + "\n\n")

    for name, fname, nfeat, labels in [("phishing_websites", "Training Dataset.arff", 30, [-1, 1]),
                                       ("website_phishing", "PhishingData.arff", 9, [-1, 0, 1])]:
        d = u / name; d.mkdir(parents=True)
        head = ["% comment", "@relation phishing"] + [f"@attribute f{i} {{-1,0,1}}" for i in range(nfeat)]
        head += ["@attribute Result {-1,1}", "", "@data"]
        body = [",".join(str(v) for v in rng.choice([-1, 0, 1], nfeat)) + f",{rng.choice(labels)}"
                for _ in range(90)]
        (d / fname).write_text("\n".join(head + body) + "\n")


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    _write_fake_uci(root, np.random.default_rng(0))
    return root


@pytest.mark.parametrize("name", D.ALL_DATASETS)
@pytest.mark.parametrize("prep", ["raw", "standardized"])
def test_every_dataset_loads(data_dir, name, prep):
    s = D.load_tabular(name, data_dir, seed=0, preprocess=prep, download=False)
    assert s.X_train.dtype == np.float32 and s.y_train.dtype == np.int64
    assert not np.isnan(s.X_train).any() and not np.isnan(s.X_test).any()
    assert s.X_train.shape[1] == s.X_test.shape[1]
    # nhãn đã được đổi về 0..K-1
    assert set(np.unique(np.r_[s.y_train, s.y_test])) == set(range(s.num_classes))


def test_specific_parsing(data_dir):
    a = D.load_tabular("abalone", data_dir, download=False)
    assert a.num_features == 10                               # 7 số + one-hot 3 giới tính
    assert any("sex_" in f for f in a.feature_names)
    ar = D.load_tabular("arcene", data_dir, download=False)
    assert (len(ar.y_train), len(ar.y_test)) == (10, 8) and ar.official_split
    assert D.load_tabular("arrhythmia", data_dir, download=False).num_classes == 4
    assert D.load_tabular("htru2", data_dir, download=False).num_features == 8   # zip lồng zip
    assert D.load_tabular("iris", data_dir, download=False).classes[0] == "Iris-setosa"
    assert D.load_tabular("website_phishing", data_dir, download=False).num_classes == 3


def test_split_is_stratified_deterministic_and_disjoint():
    y = np.r_[np.zeros(80, int), np.ones(20, int), [2]]
    tr, te = D.stratified_split(y, 0.2, seed=3)
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(y)
    assert (y[te] == 0).sum() == 16 and (y[te] == 1).sum() == 4
    assert 100 in tr                                          # lớp 1 mẫu ở lại train
    tr2, te2 = D.stratified_split(y, 0.2, seed=3)
    assert np.array_equal(te, te2)                            # cùng seed -> cùng cách chia
    assert not np.array_equal(te, D.stratified_split(y, 0.2, seed=4)[1])


def test_standardization_uses_train_statistics_only(data_dir):
    raw = D.load_tabular("htru2", data_dir, seed=1, download=False)
    std = D.load_tabular("htru2", data_dir, seed=1, preprocess="standardized", download=False)
    np.testing.assert_allclose(std.X_train.mean(0), 0, atol=1e-4)
    np.testing.assert_allclose(std.X_train.std(0), 1, atol=1e-3)
    mu, sd = raw.X_train.mean(0), raw.X_train.std(0)        # test dùng mean/std của TRAIN
    np.testing.assert_allclose(std.X_test, (raw.X_test - mu) / sd, atol=1e-4)


def test_imputation_uses_train_median(data_dir):
    s = D.load_tabular("arrhythmia", data_dir, seed=0, download=False)
    assert np.all(s.X_train[:, 3] == 0)                       # cột toàn thiếu -> 0


def test_missing_files_without_download_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        D.load_tabular("iris", tmp_path, download=False)


def test_check_table_runs(data_dir):
    df = D.check_table(data_dir, download=False)
    assert len(df) == len(D.ALL_DATASETS) and "majority_err_%" in df.columns


# --------------------------------------------------------------------------- #
# Script huấn luyện exp36_uci.py
# --------------------------------------------------------------------------- #

def test_mlp_matches_paper_architecture():
    from experiments.exp36_uci import make_mlp
    m = make_mlp(30, 2)
    linears = [l for l in m if isinstance(l, torch.nn.Linear)]
    assert [(l.in_features, l.out_features) for l in linears] == [(30, 128), (128, 128), (128, 2)]
    assert sum(isinstance(l, torch.nn.ReLU) for l in m) == 2


def test_training_runs_resumes_and_pairs_erm_with_mixup(data_dir, tmp_path):
    from experiments.exp36_uci import main
    args = ["--data-dir", str(data_dir), "--out-dir", str(tmp_path), "--no-download",
            "--datasets", "iris", "arcene", "--preprocess", "standardized", "--seeds", "0", "1",
            "--epochs", "2"]
    res = main(args)
    assert len(res) == 2 * 2 * 2                              # 2 bộ × 2 phương pháp × 2 seed
    run = tmp_path / "exp36_uci/standardized/iris/mixup_a1_seed0_ep2"
    assert (run / "summary.json").exists() and (run / "history.csv").exists()
    assert not list(run.glob("*.pt"))                         # không giữ trọng số
    s = json.loads((run / "summary.json").read_text())
    assert s["epochs_run"] == 2 and 0 <= s["last_err"] <= 100 and "last_train_err" in s
    # ERM và mixup cùng seed dùng chung cách chia dữ liệu
    cfg = lambda m: json.loads((tmp_path / f"exp36_uci/standardized/iris/{m}_seed0_ep2/config.json")
                               .read_text())["config"]
    assert cfg("erm")["n_train"] == cfg("mixup_a1")["n_train"]
    # chạy lại: đọc summary có sẵn, không train lại
    mtime = (run / "summary.json").stat().st_mtime
    main(args)
    assert (run / "summary.json").stat().st_mtime == mtime


def test_same_seed_is_reproducible(data_dir, tmp_path):
    from experiments.exp36_uci import main
    base = ["--data-dir", str(data_dir), "--no-download", "--datasets", "htru2",
            "--preprocess", "raw", "--alphas", "1", "--seeds", "3", "--epochs", "1"]
    a = main(base + ["--out-dir", str(tmp_path / "a")])[0]
    b = main(base + ["--out-dir", str(tmp_path / "b")])[0]
    assert a["last_err"] == b["last_err"] and a["last_train_err"] == b["last_train_err"]


# --------------------------------------------------------------------------- #
# Báo cáo exp36_report.py
# --------------------------------------------------------------------------- #

def _fake_summary(root: Path, pre, ds, alpha, seed, err, epochs=10, train_err=None):
    from experiments.exp36_uci import run_name
    d = root / run_name(ds, pre, alpha, seed, epochs)
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps({
        "dataset": ds, "preprocess": pre, "alpha": alpha, "seed": seed, "epochs": epochs,
        "last_err": err, "last_train_err": err - 1 if train_err is None else train_err,
        "best_err": err, "majority_err": 50.0, "wall_time_s": 1.0}))
    return d


def test_paired_stats_known_values():
    from experiments.exp36_report import paired_stats
    import pandas as pd
    erm = pd.Series([10.0, 12.0, 11.0, 13.0], index=[0, 1, 2, 3])
    mix = pd.Series([9.0, 11.0, 11.0, 12.5], index=[0, 1, 2, 3])
    s = paired_stats(erm, mix)
    assert s["n_seeds"] == 4 and abs(s["delta"] - (-0.625)) < 1e-9
    assert (s["wins"], s["ties"], s["losses"]) == (3, 1, 0)
    assert s["ci_lo"] < s["delta"] < s["ci_hi"]


def test_report_main_alpha_and_epochs(tmp_path):
    from experiments.exp36_report import main
    for s in range(3):
        _fake_summary(tmp_path, "raw", "iris", 0.0, s, 20.0 + s)
        _fake_summary(tmp_path, "raw", "iris", 1.0, s, 18.0 + s)
        for al in (0.0, 0.2, 1.0, 4.0):
            _fake_summary(tmp_path, "standardized", "iris", al, s, 5.0 + al)
        for al in (0.0, 1.0):
            d = _fake_summary(tmp_path, "standardized", "iris", al, s, 4.0, epochs=20)
            (d / "history.csv").write_text("epoch,test_err,train_err\n" +
                                           "\n".join(f"{e},{30 - e},{28 - e}" for e in range(5)))
    _fake_summary(tmp_path, "raw", "arcene", 0.0, 0, 40.0)          # thiếu mixup: bị bỏ qua
    t = main(["--results", str(tmp_path)])
    row = t[(t.preprocess == "raw") & (t.dataset == "iris")].iloc[0]
    assert abs(row.delta - (-2.0)) < 1e-9 and row.wins == 3
    assert abs(row.rel_dev_erm - 100 * (21.0 - 21.3) / 21.3) < 1e-9
    assert "arcene" not in set(t.dataset)
    for f in ("exp36_report.md", "exp36_report.csv", "exp36_errors.png", "exp36_delta.png",
              "exp36_alpha.csv", "exp36_alpha.png", "exp36_epochs.csv", "exp36_epochs.png",
              "exp36_epoch_curves.csv", "exp36_all_runs.csv"):
        assert (tmp_path / f).exists(), f
    md = (tmp_path / "exp36_report.md").read_text(encoding="utf-8")
    assert "Bảng chính" in md and "quét α" in md and "20 epoch" in md
    import pandas as pd
    runs = pd.read_csv(tmp_path / "exp36_all_runs.csv").run
    assert runs.str.startswith("exp36_uci/").all()                 # đường dẫn tương đối
