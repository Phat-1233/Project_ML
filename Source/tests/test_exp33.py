"""Kiểm tra phần dữ liệu, mô hình và gom bảng của 3.3 trên dữ liệu giả (CPU, vài giây).

    cd Source
    python -m pytest tests/test_exp33.py -q     # hoặc: python tests/test_exp33.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import exp33_report  # noqa: E402
from experiments.exp33_speech import (  # noqa: E402
    HOP, MAX_LEN, N_FFT, N_FREQ, LeNet, VGG, build_speech, list_split, main, read_wav,
    run_name, spectrogram, val_selected,
)


def _write_wav(path: Path, x: np.ndarray, sr=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1 - 1 / 32768) * 32768).astype("<i2").tobytes())


def _reference(x: np.ndarray) -> np.ndarray:
    """STFT viết tay bằng numpy theo librosa.stft(center=True, pad reflect, hamming periodic)
    -> log1p -> đệm 0 tới 101 khung -> z-score (std không chệch như torch.std của repo gốc)."""
    win = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    xp = np.pad(x, N_FFT // 2, mode="reflect")
    n = 1 + (len(xp) - N_FFT) // HOP
    frames = np.stack([xp[t * HOP:t * HOP + N_FFT] * win for t in range(n)], axis=1)
    s = np.log1p(np.abs(np.fft.rfft(frames, axis=0)))[:, :MAX_LEN]
    s = np.pad(s, ((0, 0), (0, MAX_LEN - s.shape[1])))
    return (s - s.mean()) / s.std(ddof=1)


def test_spectrogram_matches_numpy_reference_and_pads():
    rng = np.random.default_rng(0)
    for n in (16000, 8000, 17000):                 # đủ 1 s, ngắn (phải đệm), dài (phải cắt)
        x = (0.3 * rng.standard_normal(n)).astype(np.float32)
        s = spectrogram(x).numpy()
        assert s.shape == (N_FREQ, MAX_LEN) == (161, 101)
        np.testing.assert_allclose(s, _reference(x.astype(np.float64)), atol=2e-4)
    s = spectrogram(0.1 * rng.standard_normal(8000).astype(np.float32)).numpy()
    assert np.allclose(s[:, 51:], s[0, 60])        # khung đệm (sau 8000 mẫu = 51 khung) là hằng số
    assert spectrogram(np.zeros(100, np.float32)).shape == (161, 101)   # clip rất ngắn / im lặng


def test_read_wav_roundtrip():
    with tempfile.TemporaryDirectory() as t:
        x = np.linspace(-0.5, 0.5, 16000, dtype=np.float32)
        _write_wav(Path(t) / "a.wav", x)
        np.testing.assert_allclose(read_wav(Path(t) / "a.wav"), x, atol=1 / 32768)


def _fake_dataset(root: Path, classes=("down", "no", "yes"), per_class=6):
    """Cấu trúc giống Speech Commands: <lớp>/<file>.wav, 2 danh sách val/test, _background_noise_."""
    rng = np.random.default_rng(1)
    val, test = [], []
    for c in classes:
        for i in range(per_class):
            rel = f"{c}/spk{i}_nohash_0.wav"
            _write_wav(root / rel, 0.2 * rng.standard_normal(16000 - 500 * i))
            if i == 0:
                val.append(rel)
            elif i == 1:
                test.append(rel)
    _write_wav(root / "_background_noise_" / "white_noise.wav", rng.standard_normal(16000) * 0.1)
    (root / "validation_list.txt").write_text("\n".join(val) + "\n")
    (root / "testing_list.txt").write_text("\n".join(test))       # dòng cuối không có '\n'
    return classes


def test_split_lists_and_loaders():
    with tempfile.TemporaryDirectory() as t:
        raw = Path(t) / "raw" / "speech_commands_v0.01"
        classes = _fake_dataset(raw)
        cls, items = list_split(raw)
        assert cls == list(classes)                                 # bỏ _background_noise_
        splits = [s for _, _, s in items]
        assert splits.count(0) == 12 and splits.count(1) == 3 and splits.count(2) == 3
        assert ("yes/spk1_nohash_0.wav", 2, 2) in items             # dòng cuối không '\n' vẫn đúng
        train, evals, k = build_speech(Path(t) / "data", batch_size=4, raw_dir=Path(t) / "raw",
                                       check_sizes=False)
        assert k == 3 and len(train.dataset) == 12 and len(evals["val"].dataset) == 3
        x, y = next(iter(train))
        assert x.shape == (4, 1, 161, 101) and x.dtype == torch.float32 and y.dtype == torch.long


def test_models_shapes():
    x = torch.randn(2, 1, 161, 101)
    for m in (LeNet(30), VGG(30)):
        m.eval()
        assert m(x).shape == (2, 30)
    # fc1 đúng kích thước repo gốc: 16280 = 20x37x22 (LeNet), 7680 = 512x5x3 (VGG-11)
    assert LeNet().fc1.in_features == 16280 and VGG().fc1.in_features == 7680
    assert sum(isinstance(m, torch.nn.Conv2d) for m in VGG().modules()) == 8


def test_val_selected_takes_first_best():
    h = [{"epoch": 0, "val_err": 9.0, "test_err": 8.0}, {"epoch": 1, "val_err": 5.0, "test_err": 6.0},
         {"epoch": 2, "val_err": 5.0, "test_err": 4.0}]
    assert val_selected(h) == {"val_best_err": 5.0, "test_at_best_val_err": 6.0,
                               "best_val_epoch": 1, "test_best_err": 4.0}


def test_end_to_end_tiny_run_resume_and_report():
    with tempfile.TemporaryDirectory() as t:
        _fake_dataset(Path(t) / "raw")
        common = ["--data-dir", f"{t}/data", "--raw-dir", f"{t}/raw", "--out-dir", f"{t}/results",
                  "--no-size-check", "--batch-size", "4", "--mix-warmup", "1", "--device", "cpu"]
        main(common + ["--model", "lenet", "--alpha", "0.2", "--epochs", "1"])
        s = main(common + ["--model", "lenet", "--alpha", "0.2", "--epochs", "2"])   # resume từ epoch 1
        assert s["epochs_run"] == 2 and "test_at_best_val_err" in s
        # chạy trên CPU (không --amp) -> hậu tố _fp32
        h = (Path(t) / "results/exp33_speech/lenet_mixup_a0.2_fp32_seed0/history.csv").read_text()
        assert [line.split(",")[0] for line in h.strip().splitlines()[1:]] == ["0", "1"]
        main(common + ["--model", "lenet", "--alpha", "0", "--epochs", "2"])
        main(common + ["--model", "lenet", "--alpha", "0", "--epochs", "1", "--lr", "1e-3"])
        assert (Path(t) / "results/exp33_speech/lenet_erm_lr0.001_fp32_seed0/summary.json").exists()
        rows = exp33_report.main(["--results", f"{t}/results"])
        assert [(r["setting"], r["method"]) for r in rows] == [
            ("lr 0.003, FP32", "ERM"), ("lr 0.003, FP32", "mixup (α=0.2)"), ("lr 0.001, FP32", "ERM")]
        assert rows[0]["Val best"].endswith("(9.8)") and rows[1]["Test last"].endswith("(11.3)")
        assert (Path(t) / "results/exp33_curves.png").exists()


def test_run_name_marks_variants():
    assert run_name("lenet", 0.1, 0) == "exp33_speech/lenet_mixup_a0.1_seed0"     # = tên lần chạy đầu
    assert run_name("lenet", 0, 2, 1e-3) == "exp33_speech/lenet_erm_lr0.001_seed2"
    assert run_name("vgg11", 0.2, 1, amp=False) == "exp33_speech/vgg11_mixup_a0.2_fp32_seed1"


def _fake_summary(root, name, model, alpha, seed, err, lr=3e-3, amp=True, done=True):
    d = Path(root) / "exp33_speech" / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(
        {"config": {"model": model, "alpha": alpha, "seed": seed, "lr": lr, "amp": amp}}))
    summ = {"val_best_err": err, "test_at_best_val_err": err, "last_val_err": err, "last_test_err": err,
            "best_val_epoch": 20 + seed} if done else {"best_err": err}
    (d / "summary.json").write_text(json.dumps(summ))
    (d / "history.csv").write_text(f"epoch,val_err\n0,{err + 5}\n1,{err}\n")


def test_report_groups_seeds_and_skips_unfinished():
    with tempfile.TemporaryDirectory() as t:
        _fake_summary(t, "vgg11_mixup_a0.2_seed0", "vgg11", 0.2, 0, 4.0)
        _fake_summary(t, "vgg11_mixup_a0.2_seed1", "vgg11", 0.2, 1, 6.0)
        _fake_summary(t, "vgg11_erm_seed0", "vgg11", 0.0, 0, 5.0, done=False)   # chưa xong: bỏ qua
        [row] = exp33_report.main(["--results", t, "--no-plot"])
        assert row["n_seeds"] == 2 and row["Test @ best val"] == "5.00 ± 1.41 (3.4)"
        assert row["best val epoch"] == "20, 21" and row["setting"] == "lr 0.003, AMP"


def test_report_counts_dead_seeds_and_separates_variants():
    with tempfile.TemporaryDirectory() as t:
        for seed, err in ((0, 96.2), (1, 95.9), (2, 10.4)):                     # 2 seed chết như Kaggle v1
            _fake_summary(t, f"lenet_erm_seed{seed}", "lenet", 0.0, seed, err)
        _fake_summary(t, "lenet_erm_fp32_seed0", "lenet", 0.0, 0, 11.0, amp=False)
        rows = exp33_report.main(["--results", t])
        assert [(r["setting"], r["n_seeds"], r["n_dead"]) for r in rows] == [
            ("lr 0.003, AMP", 3, 2), ("lr 0.003, FP32", 1, 0)]
        assert rows[0]["Test @ best val (seed sống)"] == "10.40 (10.3)"
        assert rows[0]["Test @ best val"].startswith("67.50 ± ")
        assert (Path(t) / "exp33_curves.png").exists()


def test_paper_table_covers_6_configs():
    assert len(exp33_report.PAPER) == 6
    assert {m for m, _ in exp33_report.PAPER} == {"lenet", "vgg11"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("OK")
