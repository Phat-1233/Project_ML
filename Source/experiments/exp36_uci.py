"""Mục 3.6: ERM và mixup trên dữ liệu bảng UCI (Bảng 4 của bài báo).

Thiết lập của bài báo: mạng fully-connected 2 lớp ẩn × 128 ReLU, Adam với tham số mặc định
(lr = 1e-3, β = (0.9, 0.999), không weight decay), 10 epoch, minibatch 16.

Một lệnh chạy NHIỀU cấu hình (bộ dữ liệu × tiền xử lý × α × seed) trong cùng một tiến trình,
vì mỗi lần chạy chỉ mất vài giây. Cấu hình nào đã có summary.json thì bỏ qua, nên chạy lại
đúng lệnh cũ sau khi bị ngắt sẽ tiếp tục từ chỗ dở.

Ví dụ (chạy từ thư mục Source):
    # Bảng chính: 7 bộ × {raw, standardized} × {ERM, mixup α=1} × 10 seed
    python experiments/exp36_uci.py --data-dir ./data
    # Chạy thử nhanh
    python experiments/exp36_uci.py --datasets iris --seeds 0 --preprocess raw
    # Điểm thưởng: quét α và số epoch (cùng script, chỉ đổi cờ)
    python experiments/exp36_uci.py --alphas 0 0.1 0.2 0.4 1 2 4 8 --preprocess standardized
    python experiments/exp36_uci.py --epochs 50 --alphas 0 1
    # Cải tiến I1 (mục 7.3 báo cáo): ERM ở 30% epoch đầu, rồi α tăng tuyến tính tới α đích
    # trong 40% epoch tiếp theo, giữ nguyên tới hết. So với ERM và α cố định cùng seed.
    python experiments/exp36_uci.py --preprocess standardized --alphas 0 1 --schedules fixed ramp

Kết quả: results/exp36_uci/<preprocess>/<dataset>/<method>_seed<s>[_ep<E>]/
    (<method> = erm | mixup_a<α> | mixup_a<α>_ramp)
    config.json, history.csv (lỗi train/test từng epoch), summary.json

Lựa chọn cài đặt (cần ghi trong báo cáo):
  * Báo cáo lỗi test ở EPOCH CUỐI (`last_err`). Không dùng lỗi tốt nhất qua các epoch vì như
    vậy là chọn mô hình bằng tập test.
  * Cùng seed thì ERM và mixup dùng CHUNG cách chia train/test, CHUNG khởi tạo trọng số và
    CHUNG thứ tự minibatch. Khác biệt chỉ đến từ mixup, nên so sánh được theo từng cặp.
  * Mỗi epoch đo thêm lỗi trên tập train (dữ liệu gốc, không trộn) để xem mixup có giảm
    overfitting không. Việc đo này không ảnh hưởng đến quá trình huấn luyện.
  * Không lưu file trọng số (.pt) sau khi chạy xong để thư mục kết quả nhẹ.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.data_utils import TensorClassificationDataset  # noqa: E402
from core.trainer import MixupConfig, Trainer  # noqa: E402
from core.utils import RunLogger, count_params, get_device, loader_generator, set_seed  # noqa: E402
from experiments.exp36_data import ALL_DATASETS, PAPER_TABLE4, load_tabular  # noqa: E402

PAPER_EPOCHS = 10


def make_mlp(num_features: int, num_classes: int, hidden: int = 128, depth: int = 2) -> nn.Sequential:
    """D -> 128 -> ReLU -> 128 -> ReLU -> K. Khởi tạo mặc định của PyTorch (Kaiming-uniform)."""
    layers, d = [], num_features
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    layers.append(nn.Linear(d, num_classes))
    return nn.Sequential(*layers)


def method_name(alpha: float, schedule: str = "fixed") -> str:
    if alpha <= 0:
        return "erm"
    return f"mixup_a{alpha:g}" + ("" if schedule == "fixed" else f"_{schedule}")


def run_name(dataset: str, preprocess: str, alpha: float, seed: int, epochs: int,
             schedule: str = "fixed") -> str:
    ep = "" if epochs == PAPER_EPOCHS else f"_ep{epochs}"
    return f"exp36_uci/{preprocess}/{dataset}/{method_name(alpha, schedule)}_seed{seed}{ep}"


def ramp_epochs(epochs: int, warmup_frac: float, ramp_frac: float) -> tuple[int, int]:
    """(số epoch ERM, số epoch tăng α) cho lịch I1; ví dụ 10 epoch, 0.3/0.4 -> (3, 4)."""
    return int(round(warmup_frac * epochs)), max(1, int(round(ramp_frac * epochs)))


def run_one(dataset: str, preprocess: str, alpha: float, seed: int, a: argparse.Namespace,
            schedule: str = "fixed") -> dict:
    name = run_name(dataset, preprocess, alpha, seed, a.epochs, schedule)
    out = Path(a.out_dir) / name
    if (out / "summary.json").exists() and not a.overwrite:
        return json.loads((out / "summary.json").read_text())

    # 1) Cố định mọi nguồn ngẫu nhiên. Seed quyết định: cách chia dữ liệu, khởi tạo mạng,
    #    thứ tự minibatch, và các λ của mixup (rng riêng do set_seed trả về).
    rng = set_seed(seed, a.deterministic)
    device = get_device(a.device)

    # 2) Dữ liệu: chia 80/20 theo seed (Arcene dùng tách chính thức), tiền xử lý theo train.
    d = load_tabular(dataset, a.data_dir, seed=seed, preprocess=preprocess, download=not a.no_download)
    train_ds = TensorClassificationDataset(d.X_train, d.y_train)
    test_ds = TensorClassificationDataset(d.X_test, d.y_test)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True,
                              generator=loader_generator(seed))
    evals = {"test": DataLoader(test_ds, batch_size=1024),
             "train": DataLoader(train_ds, batch_size=1024)}   # train gốc, không trộn

    # 3) Mô hình và tối ưu: Adam mặc định, không có lịch learning rate.
    model = make_mlp(d.num_features, d.num_classes, a.hidden, a.depth)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    mix = MixupConfig(alpha=alpha)
    if schedule == "ramp" and alpha > 0:
        mix.warmup_epochs, mix.ramp_epochs = ramp_epochs(a.epochs, a.warmup_frac, a.ramp_frac)
    config = {**vars(a), "dataset": dataset, "preprocess": preprocess, "alpha": alpha, "seed": seed,
              "schedule": schedule, "mix_warmup_epochs": mix.warmup_epochs,
              "mix_ramp_epochs": mix.ramp_epochs,
              "n_train": len(train_ds), "n_test": len(test_ds), "num_features": d.num_features,
              "num_classes": d.num_classes, "official_split": d.official_split,
              "params": count_params(model)}
    log = RunLogger(a.out_dir, name, config, a.wandb, a.wandb_project, resume=False)

    # 4) Huấn luyện bằng Trainer chung của nhóm. α = 0 -> ERM; α > 0 -> mixup với λ ~ Beta(α, α).
    tr = Trainer(model, opt, None, train_loader, evals, d.num_classes, mix,
                 log, rng, device, a.epochs)
    t0 = time.time()
    # Trainer in một dòng mỗi epoch; với hàng trăm lần chạy thì quá dài nên ẩn đi
    # (history.csv vẫn ghi đủ). Thêm --verbose để xem.
    quiet = contextlib.nullcontext() if a.verbose else contextlib.redirect_stdout(io.StringIO())
    with quiet:
        summary = tr.fit(resume=False, save_best=False)
    summary.update(
        dataset=dataset, preprocess=preprocess, alpha=alpha, seed=seed, epochs=a.epochs,
        schedule=schedule, mix_warmup_epochs=mix.warmup_epochs, mix_ramp_epochs=mix.ramp_epochs,
        majority_err=d.majority_error(), last_train_err=tr.state.history[-1]["train_err"],
        wall_time_s=time.time() - t0,
    )
    log.save_summary(summary)
    for f in ("last.pt", "final_model.pt", "best_model.pt"):  # không giữ trọng số
        (log.dir / f).unlink(missing_ok=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="*", default=ALL_DATASETS, choices=ALL_DATASETS)
    p.add_argument("--preprocess", nargs="*", default=["raw", "standardized"],
                   choices=["raw", "standardized"])
    p.add_argument("--alphas", type=float, nargs="*", default=[0.0, 1.0], help="0 = ERM")
    p.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
    p.add_argument("--schedules", nargs="*", default=["fixed"], choices=["fixed", "ramp"],
                   help="lịch α cho mixup (ERM luôn chạy một lần): fixed = α cố định từ đầu "
                        "(bài báo); ramp = cải tiến I1")
    p.add_argument("--warmup-frac", type=float, default=0.3, help="ramp: tỉ lệ epoch đầu train ERM")
    p.add_argument("--ramp-frac", type=float, default=0.4, help="ramp: tỉ lệ epoch để α tăng từ 0 lên α đích")
    g = p.add_argument_group("thiết lập của bài báo (không đổi khi tái lập Bảng 4)")
    g.add_argument("--epochs", type=int, default=PAPER_EPOCHS)
    g.add_argument("--batch-size", type=int, default=16)
    g.add_argument("--lr", type=float, default=1e-3, help="lr mặc định của Adam")
    g.add_argument("--hidden", type=int, default=128)
    g.add_argument("--depth", type=int, default=2, help="số lớp ẩn")
    o = p.add_argument_group("khác")
    o.add_argument("--data-dir", default="./data")
    o.add_argument("--out-dir", default="./results")
    o.add_argument("--no-download", action="store_true")
    o.add_argument("--device", default="cpu", help="MLP nhỏ: CPU thường nhanh hơn GPU")
    o.add_argument("--deterministic", action="store_true")
    o.add_argument("--overwrite", action="store_true", help="chạy lại cả cấu hình đã có kết quả")
    o.add_argument("--verbose", action="store_true", help="in log từng epoch")
    o.add_argument("--wandb", action="store_true")
    o.add_argument("--wandb-project", default="mixup-repro")
    a = p.parse_args(argv)

    jobs = [(ds, pre, al, s, sc) for pre in a.preprocess for ds in a.datasets
            for al in a.alphas for sc in (["fixed"] if al <= 0 else a.schedules) for s in a.seeds]
    print(f"[exp36] {len(jobs)} lần chạy", flush=True)
    results, t0 = [], time.time()
    for i, (ds, pre, al, s, sc) in enumerate(jobs, 1):
        r = run_one(ds, pre, al, s, a, sc)
        results.append(r)
        paper = PAPER_TABLE4[ds][0 if al <= 0 else 1]
        print(f"[{i}/{len(jobs)}] {pre:12s} {ds:18s} {method_name(al, sc):15s} seed={s} "
              f"test_err={r['last_err']:6.2f}%  train_err={r.get('last_train_err', float('nan')):6.2f}%  "
              f"(bài báo {paper}%)  {time.time() - t0:.0f}s", flush=True)
    return results


if __name__ == "__main__":
    main()
