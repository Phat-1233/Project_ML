"""Mục 3.7: mixup làm ổn định việc huấn luyện GAN (Hình 5 của bài báo).

Bài báo:
    * Dữ liệu 2D: vòng 8 Gaussian và lưới 25 Gaussian (5x5).
    * G và D là MLP 3 lớp ẩn x 512 ReLU; G nhận noise Gaussian 2 chiều.
    * 20.000 mini-batch cỡ 128, Adam tham số mặc định, mỗi bước G thì train D 5 bước.
    * ERM GAN:    max_g min_d  E ℓ(d(x), 1) + ℓ(d(g(z)), 0)
      mixup GAN:  max_g min_d  E ℓ(d(λx + (1-λ)g(z)), λ),  Hình 5 dùng α = 0.2;  ℓ = binary cross entropy.

Code GAN chính thức của tác giả (github.com/hongyi-zhang/mixup, gan/example_gan.py) cụ thể hơn
và KHÁC bài báo ở vài điểm. Mặc định ta bám code chính thức (--d-mix official), vì nó sinh ra Hình 5:
    * Tâm: vòng bán kính 1 (sin t, cos t); lưới {-1, -0.5, 0, 0.5, 1}^2; độ lệch chuẩn 0.01.
    * Batch của D = 128 thật (nhãn 1) + 128 giả (nhãn 0), xáo trộn. mixup: lấy 2 batch như vậy,
      trộn theo từng mẫu với trọng số w ~ Uniform(0, α) (không phải Beta):
          x~ = w x1 + (1-w) x2,   nhãn~ = w y1 + (1-w) y2
      nên có cả cặp thật-thật, giả-giả, thật-giả.
    * G KHÔNG dùng mixup: loss G = - BCE(D(batch thật+giả chưa trộn), nhãn), tức G cực tiểu
      log(1 - D(G(z))) (loss "bão hòa" của công thức min-max gốc). ERM và mixup dùng CÙNG loss G;
      khác nhau duy nhất ở cách train D. Vì vậy so sánh gradient G nhận được là so sánh công bằng.
--d-mix paper dùng đúng công thức bài báo cho D: cặp (thật, giả), λ ~ Beta(α, α), nhãn λ.
--g-loss ns dùng loss không bão hòa -log D(G(z)) cho G (ablation).

Ngoài bảng và hình, script lưu `trace.npz` (cho Manim và báo cáo):
    centers [K,2], std, real [N,2]                 dữ liệu thật để vẽ nền
    snap_iters [S]                                 các bước G đã chụp
    fake [S,M,2]                                   G(z) với M vector z CỐ ĐỊNH (điểm "chạy" theo thời gian)
    grid_x [Gd], grid_y [Gd], d_prob [S,Gd,Gd]     D(x) = sigmoid(logit) trên lưới (float16), d_prob[s, iy, ix]
    field_x [Gf], field_y [Gf], field [S,Gf,Gf,2]  -∂L_G/∂x: hướng (và độ lớn) G bị đẩy nếu có mẫu giả tại x
    fake_grad [S,M,2], fake_d [S,M]                -∂ℓ_G/∂x và D(x) ngay tại từng mẫu giả cố định (mẫu có thể
                                                   bay ra ngoài lưới vẽ: ERM thường bị đẩy ra |x| ~ 5-12 rồi đứng yên)
    mode_counts [S,K]                              số mẫu chất lượng cao (cách tâm < 3σ) ở mỗi mode
    it, loss_d, loss_g, d_real, d_fake, sat_frac, grad_x, grad_g, modes, hq_frac   (mỗi --log-every bước)
Trong đó:
    sat_frac  = tỉ lệ mẫu giả có D(G(z)) < 0.01: D chắc chắn là giả, gradient của log(1-D) gần 0 (bão hòa)
    grad_x    = trung bình ||∂ℓ_G/∂G(z)|| trên từng mẫu giả: độ lớn tín hiệu học mà G nhận được
    grad_g    = chuẩn gradient theo tham số của G
    modes     = số mode có ít nhất --mode-min mẫu chất lượng cao (trên M mẫu z cố định)
    hq_frac   = tỉ lệ mẫu chất lượng cao

Ví dụ (chạy từ thư mục Source):
    python experiments/exp37_gan.py --dataset grid25 --alpha 0.2 --seed 0
    python experiments/exp37_gan.py --dataset ring8 --alpha 0 --seed 0          # ERM GAN
    python experiments/exp37_gan.py --suite --datasets grid25 ring8 --alphas 0 0.2 --seeds 0 1 2 3 4
    python experiments/exp37_gan.py --suite --seeds 0 1 2 --g-loss ns           # ablation
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.mixup import mixup_real_fake  # noqa: E402
from core.utils import RunLogger, count_params, get_device, set_seed  # noqa: E402

PAPER_SNAPS = (10, 100, 1000, 10000, 20000)  # các cột của Hình 5
DEFAULTS = {"g_loss": "sat", "d_mix": "official", "lr": 1e-3, "beta1": 0.9, "beta2": 0.999, "d_steps": 5,
            "hidden": 512, "depth": 3, "batch_size": 128, "iters": 20000, "std": 0.01, "nz": 2}


# --------------------------------------------------------------------------- #
# Dữ liệu (như code chính thức)
# --------------------------------------------------------------------------- #


def make_centers(name: str) -> np.ndarray:
    if name == "ring8":
        t = np.linspace(0, 2 * np.pi - 2 * np.pi / 8, 8)
        return np.stack([np.sin(t), np.cos(t)], 1).astype(np.float32)
    if name == "grid25":
        g = np.arange(-2, 3, dtype=np.float32) / 2
        return np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    raise ValueError(f"dataset không hợp lệ: {name}")


class Mixture:
    """Hỗn hợp Gaussian đồng trọng số; lấy mẫu bằng torch.Generator riêng để tái lập."""

    def __init__(self, name: str, std: float, device, seed: int):
        self.centers = torch.tensor(make_centers(name), device=device)
        self.std = std
        self.gen = torch.Generator(device="cpu").manual_seed(seed + 10_000)
        self.device = device

    def sample(self, n: int) -> torch.Tensor:
        idx = torch.randint(len(self.centers), (n,), generator=self.gen)
        noise = torch.randn(n, 2, generator=self.gen) * self.std
        return self.centers[idx.to(self.device)] + noise.to(self.device)


def mlp(n_in: int, n_out: int, hidden: int, depth: int) -> nn.Sequential:
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.ReLU()]
        d = hidden
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #


def real_fake_batch(data, G, bs, nz, device):
    """Batch của D như code chính thức: bs thật (nhãn 1) + bs giả (nhãn 0), xáo trộn."""
    real = data.sample(bs)
    with torch.no_grad():
        fake = G(torch.randn(bs, nz, device=device))
    x = torch.cat([real, fake])
    y = torch.cat([torch.ones(bs, device=device), torch.zeros(bs, device=device)])
    perm = torch.randperm(2 * bs, device=device)
    return x[perm], y[perm]


def d_loss(D, G, data, a, device, rng):
    if a.alpha <= 0:
        x, y = real_fake_batch(data, G, a.batch_size, a.nz, device)
    elif a.d_mix == "official":
        x1, y1 = real_fake_batch(data, G, a.batch_size, a.nz, device)
        x2, y2 = real_fake_batch(data, G, a.batch_size, a.nz, device)
        w = torch.rand(x1.size(0), device=device) * a.alpha  # w ~ U(0, α)
        x = w.view(-1, 1) * x1 + (1 - w.view(-1, 1)) * x2
        y = w * y1 + (1 - w) * y2
    else:  # đúng công thức bài báo: x~ = λ x_thật + (1-λ) G(z), nhãn λ, λ ~ Beta(α, α)
        real = data.sample(a.batch_size)
        with torch.no_grad():
            fake = G(torch.randn(a.batch_size, a.nz, device=device))
        x, y = mixup_real_fake(real, fake, a.alpha, rng)
    return F.binary_cross_entropy_with_logits(D(x).squeeze(1), y)


def g_loss_per_sample(D, fake, kind):
    """Loss của G trên từng mẫu giả (cực tiểu).
    sat: log(1 - D(x)) = -ℓ(d(x), 0)  (code chính thức, min-max gốc)
    ns : -log D(x)     =  ℓ(d(x), 1)  (không bão hòa)"""
    s = D(fake).squeeze(1)
    if kind == "sat":
        return -F.binary_cross_entropy_with_logits(s, torch.zeros_like(s), reduction="none")
    return F.binary_cross_entropy_with_logits(s, torch.ones_like(s), reduction="none")


def field_on_grid(D, pts, kind):
    """-∂ℓ_G/∂x tại các điểm `pts` coi như mẫu giả."""
    x = pts.detach().clone().requires_grad_(True)
    grad, = torch.autograd.grad(g_loss_per_sample(D, x, kind).sum(), x)
    return -grad


# --------------------------------------------------------------------------- #
# Đo đạc
# --------------------------------------------------------------------------- #


def mode_stats(x: torch.Tensor, centers: torch.Tensor, std: float, mode_min: int):
    """(số mode bắt được, tỉ lệ mẫu chất lượng cao, số mẫu chất lượng cao theo từng mode)."""
    x = torch.nan_to_num(x, nan=1e6, posinf=1e6, neginf=-1e6)
    dmin, idx = torch.cdist(x, centers).min(1)
    hq = dmin < 3 * std
    counts = torch.bincount(idx[hq], minlength=len(centers))
    return int((counts >= mode_min).sum()), float(hq.float().mean()), counts.cpu().numpy()


# --------------------------------------------------------------------------- #
# Huấn luyện một run
# --------------------------------------------------------------------------- #


def run_name(a) -> str:
    method = "erm" if a.alpha <= 0 else f"mixup_a{a.alpha:g}"
    extra = []
    for key, short in (("g_loss", "g"), ("d_mix", "d"), ("lr", "lr"), ("d_steps", "dsteps"), ("hidden", "h"),
                       ("depth", "L"), ("batch_size", "bs"), ("std", "std"), ("nz", "nz")):
        v = getattr(a, key)
        if key == "d_mix" and a.alpha <= 0:
            continue
        if v != DEFAULTS[key]:
            extra.append(f"{short}{v:g}" if isinstance(v, float) else f"{short}{v}")
    tag = ("_" + "_".join(extra)) if extra else ""
    if a.iters != DEFAULTS["iters"]:
        tag += f"_it{a.iters}"
    return f"exp37_{a.dataset}/{method}{tag}_seed{a.seed}"


def snapshot_iters(iters: int, every: int) -> list[int]:
    s = set(range(0, iters + 1, every)) | {i for i in PAPER_SNAPS if i <= iters} | {iters}
    s |= {int(round(v)) for v in np.geomspace(1, max(iters, 1), 60)}
    return sorted(i for i in s if 0 <= i <= iters)


def train(a) -> dict:
    rng = set_seed(a.seed, deterministic=a.deterministic)
    device = get_device(a.device)
    data = Mixture(a.dataset, a.std, device, a.seed)
    G = mlp(a.nz, 2, a.hidden, a.depth).to(device)
    D = mlp(2, 1, a.hidden, a.depth).to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=a.lr, betas=(a.beta1, a.beta2))
    opt_d = torch.optim.Adam(D.parameters(), lr=a.lr, betas=(a.beta1, a.beta2))

    name = a.run_name or run_name(a)
    config = {**vars(a), "run_name": name, "method": "erm" if a.alpha <= 0 else "mixup",
              "params_G": count_params(G), "params_D": count_params(D)}
    log = RunLogger(a.out_dir, name, config, a.wandb, a.wandb_project)
    print(f"[exp37] {name} | device={device} | G {count_params(G):,} / D {count_params(D):,} tham số", flush=True)

    # Cố định để vẽ: z cố định, lưới D, lưới trường gradient, dữ liệu thật làm nền
    zgen = torch.Generator(device="cpu").manual_seed(a.seed + 20_000)
    z_fixed = torch.randn(a.n_fixed, a.nz, generator=zgen).to(device)
    real_show = data.sample(a.n_fixed)
    r = a.extent
    gx = torch.linspace(-r, r, a.grid, device=device)
    grid_pts = torch.stack(torch.meshgrid(gx, gx, indexing="xy"), -1).reshape(-1, 2)
    fx = torch.linspace(-r, r, a.field_grid, device=device)
    field_pts = torch.stack(torch.meshgrid(fx, fx, indexing="xy"), -1).reshape(-1, 2)

    snaps = snapshot_iters(a.iters, a.snap_every)
    snap_set = set(snaps)
    tr = {"fake": [], "d_prob": [], "field": [], "mode_counts": [], "snap_iters": [], "fake_grad": [], "fake_d": []}
    hist = {k: [] for k in ("it", "loss_d", "loss_g", "d_real", "d_fake", "sat_frac", "grad_x", "grad_g",
                            "modes", "hq_frac")}

    def take_snapshot(it):
        with torch.no_grad():
            fake = G(z_fixed)
            d_prob = torch.sigmoid(D(grid_pts)).view(a.grid, a.grid)
        field = field_on_grid(D, field_pts, a.g_loss)
        fake_grad = field_on_grid(D, fake, a.g_loss)
        with torch.no_grad():
            fake_d = torch.sigmoid(D(fake)).squeeze(1)
        _, _, counts = mode_stats(fake, data.centers, a.std, a.mode_min)
        tr["snap_iters"].append(it)
        tr["fake"].append(fake.cpu().numpy().astype(np.float32))
        tr["d_prob"].append(d_prob.cpu().numpy().astype(np.float16))
        tr["field"].append(field.view(a.field_grid, a.field_grid, 2).cpu().numpy().astype(np.float32))
        tr["mode_counts"].append(counts.astype(np.int32))
        tr["fake_grad"].append(fake_grad.cpu().numpy().astype(np.float32))
        tr["fake_d"].append(fake_d.cpu().numpy().astype(np.float32))

    t0 = time.time()
    if 0 in snap_set:
        take_snapshot(0)
    for it in range(1, a.iters + 1):
        # ---- D: a.d_steps bước ----
        for _ in range(a.d_steps):
            loss_d = d_loss(D, G, data, a, device, rng)
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

        # ---- G: 1 bước, không mixup ----
        real = data.sample(a.batch_size)
        fake = G(torch.randn(a.batch_size, a.nz, device=device))
        fake.retain_grad()
        per_sample = g_loss_per_sample(D, fake, a.g_loss)
        if a.g_loss == "sat":
            # như code chính thức: -BCE trung bình trên batch thật+giả; nửa thật không phụ thuộc G
            with torch.no_grad():
                real_part = F.binary_cross_entropy_with_logits(D(real).squeeze(1), torch.ones(a.batch_size, device=device),
                                                               reduction="sum")
            denom = 2 * a.batch_size
            loss_g = (per_sample.sum() - real_part) / denom
        else:
            denom = a.batch_size
            loss_g = per_sample.mean()
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        do_log = it % a.log_every == 0 or it == 1 or it == a.iters
        if do_log:
            grad_x = float(fake.grad.norm(dim=1).mean() * denom)  # gradient trên từng mẫu giả
            grad_g = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in G.parameters() if p.grad is not None)))
        opt_g.step()

        if do_log:
            with torch.no_grad():
                d_real = torch.sigmoid(D(real)).mean()
                p_fake = torch.sigmoid(D(fake.detach()))
                fake_fixed = G(z_fixed)
            modes, hq, _ = mode_stats(fake_fixed, data.centers, a.std, a.mode_min)
            row = {"it": it, "loss_d": float(loss_d.detach()), "loss_g": float(loss_g.detach()),
                   "d_real": float(d_real), "d_fake": float(p_fake.mean()),
                   "sat_frac": float((p_fake < 0.01).float().mean()),
                   "grad_x": grad_x, "grad_g": grad_g, "modes": modes, "hq_frac": hq}
            for k, v in row.items():
                hist[k].append(v)
            log.log_epoch({"epoch": it, **row})
            if it % a.print_every == 0 or it == a.iters:
                print(f"  it {it:>6} | loss D {row['loss_d']:.3f} G {row['loss_g']:.3f} | D(real) {row['d_real']:.2f} "
                      f"D(fake) {row['d_fake']:.2f} | bão hòa {row['sat_frac']:.2f} | |∂ℓ/∂x| {grad_x:.2e} | "
                      f"mode {modes}/{len(data.centers)} | HQ {hq:.2f} | {time.time() - t0:.0f}s", flush=True)
        if it in snap_set:
            take_snapshot(it)

    # ---- lưu ----
    out = log.dir
    np.savez_compressed(
        out / "trace.npz",
        centers=data.centers.cpu().numpy(), std=np.float32(a.std), real=real_show.cpu().numpy(),
        snap_iters=np.array(tr["snap_iters"], dtype=np.int32), fake=np.stack(tr["fake"]),
        grid_x=gx.cpu().numpy(), grid_y=gx.cpu().numpy(), d_prob=np.stack(tr["d_prob"]),
        field_x=fx.cpu().numpy(), field_y=fx.cpu().numpy(), field=np.stack(tr["field"]),
        mode_counts=np.stack(tr["mode_counts"]), fake_grad=np.stack(tr["fake_grad"]), fake_d=np.stack(tr["fake_d"]),
        **{k: np.array(v, dtype=np.int32 if k == "it" else np.float32) for k, v in hist.items()},
    )
    if a.save_models:
        torch.save(G.state_dict(), out / "G.pt")
        torch.save(D.state_dict(), out / "D.pt")
    n_last = max(1, len(hist["it"]) // 10)
    last = lambda k: float(np.mean(hist[k][-n_last:]))
    with torch.no_grad():
        final_modes, final_hq, final_counts = mode_stats(G(z_fixed), data.centers, a.std, a.mode_min)
    k = len(data.centers)
    summary = {
        "dataset": a.dataset, "method": config["method"], "alpha": a.alpha, "seed": a.seed, "g_loss": a.g_loss,
        "d_mix": a.d_mix, "n_modes": k, "final_modes": final_modes, "final_hq_frac": final_hq,
        "collapsed": bool(final_modes < k / 2),
        # trung bình 10% số lần log cuối, ít nhiễu hơn một thời điểm
        "last10_modes": last("modes"), "last10_hq_frac": last("hq_frac"),
        "last10_sat_frac": last("sat_frac"), "last10_grad_x": last("grad_x"),
        "mean_sat_frac": float(np.mean(hist["sat_frac"])),
        "final_mode_counts": final_counts.tolist(),
        "nan": bool(not np.isfinite(np.array(hist["loss_g"])).all()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    log.save_summary(summary)
    print(f"[exp37] xong {name}: mode {final_modes}/{k}, HQ {final_hq:.2f}, "
          f"bão hòa (10% cuối) {summary['last10_sat_frac']:.2f}, {summary['elapsed_s']}s -> {out}", flush=True)
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["grid25", "ring8"], default="grid25")
    p.add_argument("--alpha", type=float, default=0.2, help="0 = ERM GAN; Hình 5 dùng 0.2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d-mix", dest="d_mix", choices=["official", "paper"], default=DEFAULTS["d_mix"],
                   help="official = như code tác giả (w ~ U(0,α), trộn 2 batch thật+giả); "
                        "paper = như công thức bài báo (λ ~ Beta(α,α), trộn thật với giả)")
    p.add_argument("--g-loss", dest="g_loss", choices=["sat", "ns"], default=DEFAULTS["g_loss"],
                   help="sat = log(1-D(G(z))) như code tác giả; ns = -log D(G(z))")
    p.add_argument("--iters", type=int, default=DEFAULTS["iters"], help="số bước G")
    p.add_argument("--d-steps", dest="d_steps", type=int, default=DEFAULTS["d_steps"])
    p.add_argument("--batch-size", dest="batch_size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    p.add_argument("--beta1", type=float, default=DEFAULTS["beta1"])
    p.add_argument("--beta2", type=float, default=DEFAULTS["beta2"])
    p.add_argument("--hidden", type=int, default=DEFAULTS["hidden"])
    p.add_argument("--depth", type=int, default=DEFAULTS["depth"])
    p.add_argument("--nz", type=int, default=DEFAULTS["nz"])
    p.add_argument("--std", type=float, default=DEFAULTS["std"], help="độ lệch chuẩn mỗi Gaussian")
    # đo đạc / lưu
    p.add_argument("--n-fixed", dest="n_fixed", type=int, default=2000, help="số z cố định để vẽ và đo mode")
    p.add_argument("--mode-min", dest="mode_min", type=int, default=10, help="mode 'bắt được' nếu >= N mẫu HQ")
    p.add_argument("--extent", type=float, default=1.5, help="lưới vẽ trong [-extent, extent]^2")
    p.add_argument("--grid", type=int, default=100, help="độ phân giải lưới D(x)")
    p.add_argument("--field-grid", dest="field_grid", type=int, default=25, help="độ phân giải lưới mũi tên gradient")
    p.add_argument("--snap-every", dest="snap_every", type=int, default=100)
    p.add_argument("--log-every", dest="log_every", type=int, default=10)
    p.add_argument("--print-every", dest="print_every", type=int, default=1000)
    p.add_argument("--save-models", dest="save_models", action="store_true", help="lưu G.pt, D.pt cuối")
    p.add_argument("--out-dir", dest="out_dir", default="results")
    p.add_argument("--run-name", dest="run_name", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb-project", dest="wandb_project", default="mixup-repro")
    p.add_argument("--skip-done", dest="skip_done", action="store_true", help="bỏ qua run đã có summary.json")
    # chạy nhiều run
    p.add_argument("--suite", action="store_true", help="chạy tổ hợp --datasets x --alphas x --seeds")
    p.add_argument("--datasets", nargs="+", default=["grid25", "ring8"])
    p.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.2])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    jobs = []
    if a.suite:
        for ds in a.datasets:
            for al in a.alphas:
                for sd in a.seeds:
                    b = argparse.Namespace(**vars(a))
                    b.dataset, b.alpha, b.seed, b.run_name = ds, al, sd, None
                    jobs.append(b)
    else:
        jobs.append(a)
    out = []
    for i, b in enumerate(jobs, 1):
        name = b.run_name or run_name(b)
        if b.skip_done and (Path(b.out_dir) / name / "summary.json").is_file():
            print(f"[exp37] ({i}/{len(jobs)}) bỏ qua {name}: đã xong", flush=True)
            continue
        print(f"[exp37] ({i}/{len(jobs)})", flush=True)
        out.append(train(b))
    return out


if __name__ == "__main__":
    main()
