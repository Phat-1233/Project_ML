"""Mục 3.6 mở rộng (điểm thưởng): ERM vs mixup trên chuỗi thời gian UCR.

Giữ nguyên giao thức 3.6 của bài báo (vốn dùng cho dữ liệu bảng UCI):
  - MLP 2 lớp ẩn, mỗi lớp 128 ReLU
  - Adam với siêu tham số mặc định (lr 1e-3, betas (0.9, 0.999), không weight decay)
  - 10 epoch, mini-batch 16, lr không đổi
Mỗi chuỗi thời gian độ dài L được coi là một vector đặc trưng L chiều (B, L).
Giữ split train/test gốc của UCR. α: bài báo không nêu cho 3.6, nhóm dùng α = 1.

Các giá trị mặc định ở trên chỉ đặt trong script này (set_defaults), không đổi core/config.py.

Ví dụ (chạy từ thư mục Source):
    python experiments/exp36_ucr.py --dataset ECG200 --alpha 0 --seed 0     # ERM
    python experiments/exp36_ucr.py --dataset ECG200 --alpha 1 --seed 0     # mixup
    python experiments/exp36_ucr.py --dataset FordA --ucr-dir /path/UCR    # dữ liệu có sẵn
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import add_common_args, default_run_name, mixup_config_from_args  # noqa: E402
from core.data_utils import TensorClassificationDataset  # noqa: E402
from core.schedules import constant_schedule  # noqa: E402
from core.trainer import Trainer  # noqa: E402
from core.utils import RunLogger, count_params, get_device, loader_generator, set_seed  # noqa: E402
from ucr_data import load_ucr  # noqa: E402


def mlp(in_dim: int, num_classes: int, hidden: int = 128) -> nn.Module:
    """Mạng của mục 3.6: fully-connected, 2 lớp ẩn x 128 ReLU."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, num_classes),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--dataset", default="ECG200", help="tên bộ UCR, vd ECG200, ECG5000, FordA")
    p.add_argument("--ucr-dir", default=None,
                   help="thư mục chứa <tên>_TRAIN/_TEST; bỏ trống để tự dò /kaggle/input rồi tự tải")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=1024)
    # Giao thức 3.6 của bài báo
    p.set_defaults(epochs=10, batch_size=16, lr=1e-3, wd=0.0, milestones=[], workers=0)
    a = p.parse_args(argv)

    rng = set_seed(a.seed, a.deterministic)
    device = get_device(a.device)

    d = load_ucr(a.dataset, a.data_dir, a.ucr_dir)
    print(f"[data] {d.name}: train {d.X_train.shape}, test {d.X_test.shape}, "
          f"{d.num_classes} lớp {d.classes}", flush=True)
    print(f"[data] nguồn: {d.source}", flush=True)

    train_ds = TensorClassificationDataset(d.X_train, d.y_train)
    test_ds = TensorClassificationDataset(d.X_test, d.y_test)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True,
                              generator=loader_generator(a.seed), num_workers=a.workers)
    eval_loaders = {
        "test": DataLoader(test_ds, batch_size=a.eval_batch_size, shuffle=False),
        "train": DataLoader(train_ds, batch_size=a.eval_batch_size, shuffle=False),  # lỗi train để xem gap
    }

    model = mlp(d.length, d.num_classes, a.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = constant_schedule(opt)

    cfg = {**vars(a), "data_source": d.source, "data_files": d.files, "classes": d.classes,
           "n_train": len(train_ds), "n_test": len(test_ds), "length": d.length}
    name = a.run_name or default_run_name(a, f"exp36_ucr/{a.dataset}")
    log = RunLogger(a.out_dir, name, cfg, a.wandb, a.wandb_project, resume=not a.no_resume)
    print(f"[exp36] {name} | device={device} | params={count_params(model):,}", flush=True)

    tr = Trainer(model, opt, sched, train_loader, eval_loaders, d.num_classes,
                 mixup_config_from_args(a), log, rng, device, a.epochs, amp=a.amp,
                 limit_batches=a.limit_batches)
    summary = tr.fit(resume=not a.no_resume)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
