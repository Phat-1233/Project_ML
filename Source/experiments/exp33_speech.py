"""Mục 3.3: ERM và mixup trên Google Speech Commands với LeNet và VGG-11 (Bảng 4 của bài báo).

Thiết lập theo bài báo (là mặc định của script này, khác mặc định chung của core):
30 epoch, batch 100, Adam lr 3e-3 chia 10 sau mỗi 10 epoch, mixup trên spectrogram,
5 epoch đầu train ERM (warm-up). So sánh α ∈ {0 (ERM), 0.1, 0.2}.

Ví dụ (chạy từ thư mục Source):
    python experiments/exp33_speech.py --prepare-only                 # tải + tính spectrogram một lần
    python experiments/exp33_speech.py --model vgg11 --alpha 0        # ERM
    python experiments/exp33_speech.py --model vgg11 --alpha 0.2      # mixup
    python experiments/exp33_speech.py --model lenet --alpha 0.1 --epochs 1 --limit-batches 20  # chạy thử

Kết quả: results/exp33_speech/<model>_<erm|mixup_a0.1>_seed<s>/summary.json, gồm
`val_best_err` (lỗi validation thấp nhất), `test_at_best_val_err` (lỗi test ở epoch đó),
`last_val_err`, `last_test_err` (epoch cuối).

Dữ liệu và mô hình bám theo adiyoss/GCommandsPytorch. Bài báo không công bố mã phần
speech, nhưng mọi chi tiết nêu trong bài báo đều khớp repo này:
  * Speech Commands v0.01: 30 lớp, 64.727 câu; tách train/val/test theo
    validation_list.txt và testing_list.txt -> 51.088 / 6.798 / 6.835.
  * Spectrogram: STFT cửa sổ Hamming 20 ms, bước 10 ms (n_fft 320, hop 160 ở 16 kHz),
    |STFT| -> log1p -> thêm 0 bên phải (hoặc cắt) cho đủ 101 khung -> z-score riêng từng
    spectrogram (tính cả phần đệm). Đầu vào 1x161x101; bài báo ghi 160x101.
  * LeNet: 2 conv + 2 FC, dropout 0.5. VGG-11: 8 conv (BN) + 2 FC (bài báo ghi
    "hai conv và hai FC" cho cả hai mạng, không đúng với VGG-11).
Khác repo: không early stopping (bài báo chạy đủ 30 epoch), lr 3e-3 thay vì 1e-3, lịch
giảm lr, model trả logits (repo trả log_softmax; Trainer đã dùng cross-entropy).
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import add_common_args, mixup_config_from_args  # noqa: E402
from core.data_utils import TensorClassificationDataset  # noqa: E402
from core.schedules import step_schedule  # noqa: E402
from core.trainer import Trainer  # noqa: E402
from core.utils import RunLogger, count_params, get_device, loader_generator, seed_worker, set_seed  # noqa: E402

URL = "http://download.tensorflow.org/data/speech_commands_v0.01.tar.gz"
CACHE_NAME = "speech_commands_v0.01_spec.npz"
SPLITS = ("train", "val", "test")
SPLIT_SIZES = {"train": 51088, "val": 6798, "test": 6835}   # số mẫu của bản v0.01 (README repo gốc)
SR, N_FFT, HOP, MAX_LEN = 16000, 320, 160, 101
N_FREQ = N_FFT // 2 + 1                                   # 161


# --------------------------------------------------------------------------- #
# Dữ liệu
# --------------------------------------------------------------------------- #

def read_wav(path) -> np.ndarray:
    """WAV PCM 16-bit mono -> float32 trong [-1, 1) (như librosa.load(sr=None))."""
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, f"{path}: cần PCM 16-bit mono"
        assert w.getframerate() == SR, f"{path}: sample rate {w.getframerate()} != {SR}"
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


_WINDOW = torch.hamming_window(N_FFT, periodic=True)   # = scipy/librosa get_window('hamming', fftbins=True)


def spectrogram(wav) -> torch.Tensor:
    """(n,) -> (161, 101): giống gcommand_loader.spect_loader của repo gốc."""
    w = torch.as_tensor(np.asarray(wav), dtype=torch.float32)
    if w.numel() <= N_FFT // 2:              # đệm 'reflect' của STFT cần dài hơn n_fft/2
        w = F.pad(w, (0, N_FFT // 2 + 1 - w.numel()))
    s = torch.stft(w, N_FFT, HOP, N_FFT, _WINDOW, center=True, pad_mode="reflect",
                   return_complex=True).abs()
    s = torch.log1p(s)[:, :MAX_LEN]
    s = F.pad(s, (0, MAX_LEN - s.shape[1]))  # thêm khung 0 bên phải TRƯỚC khi chuẩn hóa
    std = s.std()
    return (s - s.mean()) / std if std > 0 else s


def find_root(raw_dir) -> Path | None:
    """Thư mục dataset đã giải nén (chứa validation_list.txt), nếu có."""
    hits = sorted(Path(raw_dir).rglob("validation_list.txt")) if Path(raw_dir).exists() else []
    return hits[0].parent if hits else None


def download(raw_dir) -> Path:
    root = find_root(raw_dir)
    if root:
        return root
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    tgz = raw / URL.rsplit("/", 1)[1]
    if not tgz.exists():
        print(f"[data] tải {URL} (~1,4 GB)", flush=True)
        part = tgz.with_name(tgz.name + ".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(tgz)
    out = raw / "speech_commands_v0.01"
    print(f"[data] giải nén vào {out}", flush=True)
    with tarfile.open(tgz) as t:
        kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        t.extractall(out, **kw)
    return out


def list_split(root) -> tuple[list[str], list[tuple[str, int, int]]]:
    """-> (classes, [(đường_dẫn_tương_đối, nhãn, split)]), split: 0 train, 1 val, 2 test.
    Bỏ _background_noise_; mẫu không nằm trong 2 danh sách là train (như make_dataset.py)."""
    root = Path(root)
    lists = {}
    for split, fname in ((1, "validation_list.txt"), (2, "testing_list.txt")):
        for line in (root / fname).read_text().splitlines():
            if line.strip():
                lists[line.strip()] = split
    classes = sorted(d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("_"))
    items = []
    for k, c in enumerate(classes):
        for f in sorted((root / c).glob("*.wav")):
            rel = f"{c}/{f.name}"
            items.append((rel, k, lists.get(rel, 0)))
    return classes, items


def prepare(data_dir, raw_dir=None, check_sizes=True) -> Path:
    """Tính spectrogram cho toàn bộ dataset một lần, lưu <data_dir>/speech_commands_v0.01_spec.npz
    (float16, ~2,1 GB). Có cache rồi thì không làm gì."""
    cache = Path(data_dir) / CACHE_NAME
    if cache.exists():
        return cache
    root = download(raw_dir or data_dir)
    classes, items = list_split(root)
    print(f"[data] {len(classes)} lớp, {len(items)} file từ {root}", flush=True)
    X = np.empty((len(items), N_FREQ, MAX_LEN), dtype=np.float16)
    t0 = time.time()
    for i, (rel, _, _) in enumerate(items):
        X[i] = spectrogram(read_wav(root / rel)).numpy()
        if (i + 1) % 10000 == 0:
            print(f"[data] {i + 1}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    y = np.array([k for _, k, _ in items], dtype=np.int64)
    split = np.array([s for _, _, s in items], dtype=np.int8)
    sizes = {name: int((split == s).sum()) for s, name in enumerate(SPLITS)}
    print(f"[data] số mẫu: {sizes}", flush=True)
    if check_sizes and (len(classes) != 30 or sizes != SPLIT_SIZES):
        raise RuntimeError(f"Không khớp Speech Commands v0.01 (30 lớp, {SPLIT_SIZES}): "
                           f"{len(classes)} lớp, {sizes}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".tmp.npz")         # ghi xong mới đổi tên: không để cache dở
    np.savez(tmp, X=X, y=y, split=split, classes=np.array(classes), files=np.array([r for r, _, _ in items]))
    tmp.replace(cache)
    return cache


def build_speech(data_dir, batch_size=100, workers=0, seed=0, raw_dir=None, check_sizes=True, pin=False):
    """-> (train_loader, {"val": loader, "test": loader}, num_classes)."""
    d = np.load(prepare(data_dir, raw_dir, check_sizes))
    X, y, split = d["X"], d["y"], d["split"]

    def ds(s):
        sel = split == s
        return TensorClassificationDataset(X[sel][:, None], y[sel])   # (N, 1, 161, 101)

    kw = dict(num_workers=workers, pin_memory=pin)
    train = DataLoader(ds(0), batch_size, shuffle=True, generator=loader_generator(seed),
                       worker_init_fn=seed_worker, **kw)
    evals = {name: DataLoader(ds(s), 100, shuffle=False, **kw) for s, name in enumerate(SPLITS) if s}
    return train, evals, len(d["classes"])


# --------------------------------------------------------------------------- #
# Mô hình (model.py của GCommandsPytorch, trả logits)
# --------------------------------------------------------------------------- #

class LeNet(nn.Module):
    def __init__(self, num_classes=30):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 20, kernel_size=5)
        self.conv2 = nn.Conv2d(20, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(16280, 1000)          # 20 x 37 x 22 với đầu vào 161 x 101
        self.fc2 = nn.Linear(1000, num_classes)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = F.relu(self.fc1(x.flatten(1)))
        x = F.dropout(x, training=self.training)
        return self.fc2(x)


VGG11 = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]


class VGG(nn.Module):
    def __init__(self, num_classes=30, cfg=VGG11):
        super().__init__()
        layers, c = [], 1
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers += [nn.Conv2d(c, v, 3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                c = v
        self.features = nn.Sequential(*layers)
        self.fc1 = nn.Linear(7680, 512)            # 512 x 5 x 3 với đầu vào 161 x 101
        self.fc2 = nn.Linear(512, num_classes)     # repo gốc không có ReLU giữa fc1 và fc2

    def forward(self, x):
        return self.fc2(self.fc1(self.features(x).flatten(1)))


MODELS = {"lenet": LeNet, "vgg11": VGG}


# --------------------------------------------------------------------------- #

def method_name(alpha: float) -> str:
    return "erm" if alpha <= 0 else f"mixup_a{alpha:g}"


LR_PAPER = 3e-3


def run_name(model: str, alpha: float, seed: int, lr: float = LR_PAPER, amp: bool = True) -> str:
    """vd exp33_speech/lenet_mixup_a0.1_seed0; biến thể khác bài báo có hậu tố _lr0.001, _fp32."""
    suffix = (f"_lr{lr:g}" if lr != LR_PAPER else "") + ("" if amp else "_fp32")
    return f"exp33_speech/{model}_{method_name(alpha)}{suffix}_seed{seed}"


def val_selected(history: list[dict]) -> dict:
    """Chọn epoch theo lỗi validation thấp nhất (epoch sớm nhất nếu bằng nhau)."""
    i = min(range(len(history)), key=lambda j: history[j]["val_err"])
    return {"val_best_err": history[i]["val_err"], "test_at_best_val_err": history[i]["test_err"],
            "best_val_epoch": history[i]["epoch"], "test_best_err": min(r["test_err"] for r in history)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.set_defaults(epochs=30, batch_size=100, lr=LR_PAPER, wd=0.0, milestones=[10, 20], mix_warmup=5,
                   workers=0, alpha=0.0)
    p.add_argument("--model", choices=sorted(MODELS))
    p.add_argument("--raw-dir", default=None, help="nơi tải/giải nén file wav (mặc định = --data-dir)")
    p.add_argument("--prepare-only", action="store_true", help="chỉ tải + tính cache spectrogram")
    p.add_argument("--no-size-check", action="store_true", help="bỏ kiểm tra số mẫu v0.01 (dữ liệu thử)")
    a = p.parse_args(argv)
    if a.prepare_only:
        print(prepare(a.data_dir, a.raw_dir, not a.no_size_check))
        return None
    if a.model is None:
        p.error("cần --model (lenet hoặc vgg11)")

    rng = set_seed(a.seed, a.deterministic)
    device = get_device(a.device)
    train, evals, k = build_speech(a.data_dir, a.batch_size, a.workers, a.seed, a.raw_dir,
                                   not a.no_size_check, pin=device.type == "cuda")
    model = MODELS[a.model](k)
    # Adam không dùng --momentum; wd mặc định 0 (bài báo và repo gốc không nêu weight decay)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = step_schedule(opt, a.milestones, a.gamma, official_offset=a.official_lr_offset)

    name = a.run_name or run_name(a.model, a.alpha, a.seed, a.lr, a.amp)
    log = RunLogger(a.out_dir, name, vars(a), a.wandb, a.wandb_project, resume=not a.no_resume)
    print(f"[exp33] {name} | device={device} | params={count_params(model):,} | "
          f"train={len(train.dataset)} val={len(evals['val'].dataset)} test={len(evals['test'].dataset)}",
          flush=True)

    tr = Trainer(model, opt, sched, train, evals, k, mixup_config_from_args(a), log, rng, device,
                 a.epochs, amp=a.amp, primary_eval="val", limit_batches=a.limit_batches)
    summary = tr.fit(resume=not a.no_resume)
    summary.update(val_selected(tr.state.history))
    with open(log.dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
