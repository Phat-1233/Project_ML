"""Gom kết quả mục 3.7 (exp37_gan.py) thành bảng và hình.

Đầu ra trong --out-dir (mặc định results/exp37_report):
    summary.csv                 mỗi biến thể (dataset, phương pháp, tùy chọn): trung bình ± std qua các seed
    runs.csv                    mỗi run một dòng
    fig5.png                    như Hình 5 bài báo: mẫu giả (cam) trên dữ liệu thật (xanh) ở iteration
                                10, 100, 1000, 10000, 20000; trái ERM, phải mixup
    curves_<dataset>.png        theo iteration: số mode, % mẫu chất lượng cao, % mẫu bão hòa, |∂L_G/∂x|
                                (trung bình ± std qua seed)
    landscape_<dataset>.png     D(x) (nền), hướng gradient G nhận được (mũi tên) và mẫu giả, seed --seed

Ví dụ:
    python experiments/exp37_report.py --results results
    python experiments/exp37_report.py --results /kaggle/input --out-dir results/exp37_report
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

PAPER_SNAPS = (10, 100, 1000, 10000, 20000)
COLORS = {"erm": "#257de0", "mixup": "#f47230"}
REAL, FAKE = "#257de0", "#f47230"


def load_runs(roots: list[Path]) -> list[dict]:
    """Mọi run exp37 (có summary.json + trace.npz). Run trùng (cùng tên và cùng history) chỉ lấy một lần."""
    runs, seen = [], set()
    for root in roots:
        for s in root.rglob("summary.json"):
            d = s.parent
            cfg_p = d / "config.json"
            if not cfg_p.is_file() or not (d / "trace.npz").is_file():
                continue
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))["config"]
                summ = json.loads(s.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, KeyError, OSError, UnicodeDecodeError):
                continue
            name = cfg.get("run_name", "")
            if not name.startswith("exp37_"):
                continue
            hist = d / "history.csv"
            key = (name, hist.read_bytes() if hist.is_file() else b"")
            if key in seen:
                continue
            seen.add(key)
            variant = name.split("/", 1)[1].rsplit("_seed", 1)[0]  # vd "erm", "mixup_a0.2", "erm_gns"
            runs.append({"dir": d, "name": name, "cfg": cfg, "summary": summ, "dataset": cfg["dataset"],
                         "method": "erm" if float(cfg["alpha"]) <= 0 else "mixup", "variant": variant,
                         "seed": int(cfg["seed"])})
    if not runs:
        raise SystemExit(f"Không tìm thấy run exp37 nào trong {', '.join(map(str, roots))}")
    return sorted(runs, key=lambda r: (r["dataset"], r["variant"], r["seed"]))


def _ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else None)


def tables(runs, out: Path):
    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "variant", "seed", "final_modes", "n_modes", "final_hq_frac", "collapsed",
                    "last10_sat_frac", "last10_grad_x", "mean_sat_frac", "nan", "elapsed_s"])
        for r in runs:
            s = r["summary"]
            w.writerow([r["dataset"], r["variant"], r["seed"], s["final_modes"], s["n_modes"],
                        round(s["final_hq_frac"], 4), s["collapsed"], round(s["last10_sat_frac"], 4),
                        f"{s['last10_grad_x']:.3e}", round(s["mean_sat_frac"], 4), s["nan"], s["elapsed_s"]])
    groups = defaultdict(list)
    for r in runs:
        groups[(r["dataset"], r["variant"])].append(r["summary"])
    rows = []
    for (ds, var), ss in sorted(groups.items()):
        row = {"dataset": ds, "variant": var, "n_seeds": len(ss), "n_modes": ss[0]["n_modes"]}
        for key in ("final_modes", "final_hq_frac", "last10_sat_frac", "mean_sat_frac", "last10_grad_x"):
            m, sd = _ms([s[key] for s in ss])
            nd = 3 if "grad" not in key else 6
            row[key + "_mean"] = None if m is None else round(m, nd)
            row[key + "_std"] = None if sd is None else round(sd, nd)
        row["collapsed_runs"] = sum(bool(s["collapsed"]) for s in ss)
        row["nan_runs"] = sum(bool(s["nan"]) for s in ss)
        rows.append(row)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _trace(run):
    return np.load(run["dir"] / "trace.npz")


def _pick(runs, ds, method, variant, seed):
    c = [r for r in runs if r["dataset"] == ds and r["method"] == method and r["variant"] == variant]
    if not c:
        return None
    return next((r for r in c if r["seed"] == seed), c[0])


def default_variants(runs):
    """Biến thể chính: ERM và mixup với cấu hình mặc định (tên không có hậu tố tùy chọn, bỏ qua hậu tố _itN)."""
    import re
    base = lambda v: re.sub(r"_it\d+$", "", v)
    vs = sorted({r["variant"] for r in runs})
    erm = next((v for v in vs if base(v) == "erm"), None)
    mixes = [v for v in vs if re.fullmatch(r"mixup_a[0-9.e-]+", base(v))]
    mix = next((v for v in mixes if base(v) == "mixup_a0.2"), mixes[0] if mixes else None)
    return erm, mix


def fig5(runs, datasets, erm_v, mix_v, seed, path: Path):
    plt = _plt()
    cols = [(m, v, it) for m, v in (("erm", erm_v), ("mixup", mix_v)) for it in PAPER_SNAPS]
    fig, axes = plt.subplots(len(datasets), len(cols), figsize=(1.45 * len(cols), 1.6 * len(datasets) + 0.6),
                             squeeze=False)
    for i, ds in enumerate(datasets):
        for j, (m, v, it) in enumerate(cols):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#d0d0d0")
            r = _pick(runs, ds, m, v, seed) if v else None
            if r is None:
                continue
            t = _trace(r)
            k = np.where(t["snap_iters"] == it)[0]
            if len(k) == 0:
                continue
            lim = float(np.abs(t["grid_x"]).max())
            ax.scatter(t["real"][:, 0], t["real"][:, 1], s=1.5, c=REAL, lw=0)
            f = t["fake"][k[0]]
            ax.scatter(f[:, 0], f[:, 1], s=1.5, c=FAKE, lw=0, alpha=0.7)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
            if i == 0:
                ax.set_title(f"{'ERM' if m == 'erm' else 'mixup'}\nit {it}", fontsize=7)
        axes[i, 0].set_ylabel(ds, fontsize=8)
    fig.suptitle(f"Mẫu giả (cam) và dữ liệu thật (xanh), seed {seed}: trái {erm_v}, phải {mix_v}. "
                 f"Ô trống = mẫu giả đã bị đẩy ra ngoài khung", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def curves(runs, ds, variants, path: Path):
    plt = _plt()
    panels = (("modes", "Số mode bắt được", False), ("hq_frac", "% mẫu chất lượng cao", False),
              ("sat_frac", "% mẫu giả bão hòa (D(G(z)) < 0.01)", False), ("grad_x", "|∂L_G/∂x| trung bình", True))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, (key, title, logy) in zip(axes.flat, panels):
        for m, v in variants:
            rs = [r for r in runs if r["dataset"] == ds and r["variant"] == v]
            if not rs:
                continue
            ts = [_trace(r) for r in rs]
            n = min(len(t["it"]) for t in ts)
            it = ts[0]["it"][:n]
            y = np.stack([t[key][:n] for t in ts]).astype(np.float64)
            if key in ("hq_frac", "sat_frac"):
                y = 100 * y
            # làm mượt nhẹ cho dễ đọc (trung bình trượt 20 lần log)
            w = min(20, n)
            ker = np.ones(w) / w
            pad = lambda row: np.pad(row, (w // 2, w - 1 - w // 2), mode="edge")
            ys = np.stack([np.convolve(pad(row), ker, mode="valid") for row in y])
            if logy:  # gradient bằng 0 (bão hòa hoàn toàn) vẫn hiện ở đáy trục log
                ys = np.maximum(ys, 1e-8)
            mean, sd = ys.mean(0), ys.std(0)
            col = COLORS[m]
            ax.plot(it, mean, color=col, lw=2, label=f"{v} ({len(rs)} seed)")
            if len(rs) > 1:
                lo = np.maximum(mean - sd, 1e-8 if logy else 0.0)  # tỉ lệ/số mode/độ lớn không âm
                ax.fill_between(it, lo, mean + sd, color=col, alpha=0.18, lw=0)
            if key == "modes":
                ax.axhline(rs[0]["summary"]["n_modes"], color="#666666", lw=1, ls=":")
        ax.set_title(title + (" (đáy = 0)" if logy else ""), fontsize=10)
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(bottom=5e-9)
        ax.grid(True, color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("bước G (thang log)")
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"{ds}: diễn biến khi train (đường = trung bình qua seed, dải = ±1 std)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def landscape(runs, ds, variants, seed, path: Path, iters=(100, 1000, 20000)):
    plt = _plt()
    fig, axes = plt.subplots(len(variants), len(iters), figsize=(3.4 * len(iters), 3.4 * len(variants)), squeeze=False)
    im = None
    for i, (m, v) in enumerate(variants):
        r = _pick(runs, ds, m, v, seed)
        if r is None:
            continue
        t = _trace(r)
        for j, it in enumerate(iters):
            ax = axes[i, j]
            k = np.where(t["snap_iters"] == it)[0]
            if len(k) == 0:
                ax.axis("off")
                continue
            k = k[0]
            gx, fx = t["grid_x"], t["field_x"]
            im = ax.imshow(t["d_prob"][k].astype(np.float32), origin="lower", extent=(gx[0], gx[-1], gx[0], gx[-1]),
                           cmap="Greys", vmin=0, vmax=1, alpha=0.85)
            fld = t["field"][k].astype(np.float32)
            mag = np.linalg.norm(fld, axis=-1)
            scale = np.percentile(mag, 95) + 1e-12
            U, V = fld[..., 0] / scale, fld[..., 1] / scale
            ln = np.maximum(1.0, np.hypot(U, V))  # cắt mũi tên dài hơn mức p95
            U, V = U / ln, V / ln
            X, Y = np.meshgrid(fx, fx, indexing="xy")
            ax.quiver(X, Y, U, V, color="#2370cd", angles="xy", scale_units="xy", scale=4, width=0.004)
            ax.scatter(t["centers"][:, 0], t["centers"][:, 1], s=12, c=REAL, marker="x", lw=1)
            f = t["fake"][k]
            ax.scatter(f[:, 0], f[:, 1], s=1.5, c=FAKE, lw=0, alpha=0.6)
            ax.set_xlim(gx[0], gx[-1]); ax.set_ylim(gx[0], gx[-1]); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{v} · it {it}\n|grad| p95 = {scale:.1e}", fontsize=8)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.6, label="D(x) (1 = thật)")
    fig.suptitle(f"{ds}, seed {seed}: nền = D(x); mũi tên = hướng G bị đẩy (chuẩn hóa theo p95 mỗi ô); "
                 f"x = tâm thật; cam = mẫu giả", fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_table(rows):
    print(f"\n{'dataset':<7} {'biến thể':<22} {'seed':>4} {'mode':>12} {'HQ %':>12} {'bão hòa %':>12} {'sập':>4}")
    for r in rows:
        f = lambda m, s, k=1: ("   -" if m is None else f"{m * k:6.2f}" + (f"±{s * k:<5.2f}" if s is not None else "      "))
        print(f"{r['dataset']:<7} {r['variant']:<22} {r['n_seeds']:>4} "
              f"{f(r['final_modes_mean'], r['final_modes_std'])} {f(r['final_hq_frac_mean'], r['final_hq_frac_std'], 100)} "
              f"{f(r['last10_sat_frac_mean'], r['last10_sat_frac_std'], 100)} {r['collapsed_runs']:>2}/{r['n_seeds']}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", nargs="+", default=["results"], help="thư mục chứa các run exp37")
    p.add_argument("--out-dir", default="results/exp37_report")
    p.add_argument("--seed", type=int, default=0, help="seed dùng cho fig5 và landscape")
    p.add_argument("--erm-variant", default=None, help="mặc định 'erm'")
    p.add_argument("--mixup-variant", default=None, help="mặc định 'mixup_a0.2'")
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs([Path(r) for r in a.results])
    rows = tables(runs, out)
    print_table(rows)
    erm_v, mix_v = default_variants(runs)
    erm_v, mix_v = a.erm_variant or erm_v, a.mixup_variant or mix_v
    datasets = sorted({r["dataset"] for r in runs})
    saved = ["summary.csv", "runs.csv"]
    try:
        fig5(runs, datasets, erm_v, mix_v, a.seed, out / "fig5.png")
        saved.append("fig5.png")
        variants = [(m, v) for m, v in (("erm", erm_v), ("mixup", mix_v)) if v]
        for ds in datasets if variants else []:
            curves(runs, ds, variants, out / f"curves_{ds}.png")
            landscape(runs, ds, variants, a.seed, out / f"landscape_{ds}.png")
            saved += [f"curves_{ds}.png", f"landscape_{ds}.png"]
    except ImportError as e:
        print(f"[warn] Không vẽ được hình ({e}); cài matplotlib theo requirements.txt.")
    print(f"\nĐã lưu trong {out}: {', '.join(saved)}")


if __name__ == "__main__":
    main()
