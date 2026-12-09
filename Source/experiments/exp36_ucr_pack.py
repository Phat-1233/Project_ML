"""Xuất kết quả 3.6 mở rộng (UCR) theo đúng định dạng thư mục 3.6 của nhóm:
exp36_report.md, exp36_report.csv, exp36_errors.png, exp36_delta.png, exp36_alpha.png, exp36_curves.png

Chạy (từ thư mục Source):
    python experiments/exp36_ucr_pack.py --out-dir ./results --dest ./3.6_ucr
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

DSETS = ["ECG200", "ECG5000", "FordA"]
# DataSummary.csv của UCR Archive 2018, đổi sang %
REF_ED = {"ECG200": 12.00, "ECG5000": 7.51, "FordA": 33.48}
REF_DTW = {"ECG200": 12.00, "ECG5000": 7.49, "FordA": 30.91}
DEFAULT_RATE = {"ECG200": 36.00, "ECG5000": 41.62, "FordA": 48.41}  # đoán lớp đông nhất
MAIN_ALPHA = 1.0
PREP = "raw"


def load(out_dir: str, sub: str = "exp36_ucr"):
    rows, hist = [], []
    files = glob.glob(os.path.join(out_dir, sub, "*", "*", "summary.json"))
    if not files:
        return None, None
    for f in files:
        parts = f.replace("\\", "/").split("/")
        ds, run = parts[-3], parts[-2]
        method, seed = run.rsplit("_seed", 1)
        alpha = 0.0 if method == "erm" else float(method.replace("mixup_a", ""))
        s = json.load(open(f))
        rows.append({"dataset": ds, "alpha": alpha, "seed": int(seed), "test_last": s["last_err"],
                     "test_best": s["best_err"], "train": s["last_train_err"],
                     "epochs": s["epochs_run"]})
        h = pd.read_csv(os.path.join(os.path.dirname(f), "history.csv"))
        hist.append(h.assign(dataset=ds, alpha=alpha, seed=int(seed)))
    df = pd.DataFrame(rows)
    df["gap"] = df.test_last - df.train
    return df.sort_values(["dataset", "alpha", "seed"]), pd.concat(hist)


def paired(df, ds, a):
    # mixup - ERM ghép theo seed: mean, CI 95%, p (t-test ghép cặp), W/T/L
    from scipy import stats
    e = df[(df.dataset == ds) & (df.alpha == 0)].set_index("seed").test_last
    m = df[(df.dataset == ds) & (df.alpha == a)].set_index("seed").test_last
    s = sorted(set(e.index) & set(m.index))
    d = (m[s] - e[s]).values
    n, mean, sd = len(d), d.mean(), d.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if sd > 0 else 0.0
    p = stats.ttest_rel(m[s], e[s]).pvalue if sd > 0 else 1.0
    eps = 1e-9
    w, t, l = int((d < -eps).sum()), int((abs(d) <= eps).sum()), int((d > eps).sum())
    return {"delta": mean, "lo": mean - h, "hi": mean + h, "p": p, "W": w, "T": t, "L": l, "n": n}


def ms(x):
    return f"{np.mean(x):.2f} ± {np.std(x, ddof=1):.2f}"


def mlabel(a):
    return "ERM" if a == 0 else f"mixup (α={a:g})"


def write_csv(df, dest, e100=None):
    rows = []
    for ds in DSETS:
        for a in sorted(df.alpha.unique()):
            g = df[(df.dataset == ds) & (df.alpha == a)]
            rows.append({"dataset": ds, "tiền xử lý": PREP, "epoch": int(g.epochs.iloc[0]),
                         "method": mlabel(a), "n_seeds": len(g),
                         "Test best": ms(g.test_best), "Test last": ms(g.test_last),
                         "Train": ms(g.train), "Test - Train": ms(g.gap),
                         "Đoán lớp đông nhất": f"{DEFAULT_RATE[ds]:.2f}"})
    if e100 is not None:
        for ds in DSETS:
            for a in sorted(e100.alpha.unique()):
                g = e100[(e100.dataset == ds) & (e100.alpha == a)]
                if len(g):
                    rows.append({"dataset": ds, "tiền xử lý": PREP, "epoch": int(g.epochs.iloc[0]),
                                 "method": mlabel(a), "n_seeds": len(g),
                                 "Test best": ms(g.test_best), "Test last": ms(g.test_last),
                                 "Train": ms(g.train), "Test - Train": ms(g.gap),
                                 "Đoán lớp đông nhất": f"{DEFAULT_RATE[ds]:.2f}"})
    pd.DataFrame(rows).to_csv(os.path.join(dest, "exp36_report.csv"), index=False, encoding="utf-8-sig")


def e100_section(h100, n_ep):
    """Bảng giống thư mục 3.6 UCI: tại epoch 10 và epoch cuối, trung bình qua seed."""
    n_seed = h100.groupby(["dataset", "alpha"]).seed.nunique().min()
    L = [f"## Điểm thưởng: huấn luyện {n_ep} epoch ({PREP}, {n_seed} seed): ERM vs mixup "
         f"α={MAIN_ALPHA:g} tại epoch 10 và epoch cuối", "",
         "| dataset | epoch | erm | mixup | delta | erm_gap | mixup_gap |", "|---|---|---|---|---|---|---|"]
    for ds in DSETS:
        for ep in [10, n_ep]:
            v = {}
            for a in [0.0, MAIN_ALPHA]:
                r = h100[(h100.dataset == ds) & (h100.alpha == a) & (h100.epoch == ep - 1)]
                v[a] = (r.test_err.mean(), (r.test_err - r.train_err).mean())
            L.append(f"| {ds} | {ep} | {v[0][0]:.2f} | {v[MAIN_ALPHA][0]:.2f} | "
                     f"{v[MAIN_ALPHA][0] - v[0][0]:+.2f} | {v[0][1]:.2f} | {v[MAIN_ALPHA][1]:.2f} |")
    L += ["", "`*_gap` = lỗi test - lỗi train (lớn = overfit nhiều). delta = mixup - erm (âm = mixup tốt hơn).", ""]
    return L


def write_md(df, dest, h100=None, n_ep=None):
    alphas = sorted(a for a in df.alpha.unique() if a > 0)
    n_seed = df.groupby(["dataset", "alpha"]).size().min()
    L = ["# 3.6 mở rộng (điểm thưởng): chuỗi thời gian UCR, ERM vs mixup", "",
         "Mỗi ô: % lỗi trên tập test ở epoch cuối. Nhóm: trung bình ± std qua các seed.", "",
         "Ba bộ ECG200, ECG5000, FordA (UCR Archive 2018) không có trong bài báo nên không có cột "
         "\"bài báo\". Thay vào đó là lỗi của 1-NN khoảng cách Euclid (ED) và DTW do UCR công bố "
         "(DataSummary.csv), chỉ để tham chiếu.", "",
         "Giao thức giữ như 3.6: MLP 2 lớp ẩn x 128 ReLU, Adam mặc định, batch 16, 10 epoch; "
         "split train/test gốc của UCR. Mỗi chuỗi dài L = 1 vector L chiều.", "",
         f"## Bảng chính (10 epoch, mixup α = {MAIN_ALPHA:g})", "",
         f"### Tiền xử lý: {PREP}", "",
         "Dữ liệu UCR đã được z-normalize theo từng chuỗi từ nguồn; nhóm không chuẩn hóa thêm, "
         "nên không có bản standardized riêng.", "",
         "| Dataset | ERM (nhóm) | mixup (nhóm) | 1-NN ED / DTW (UCR) | Δ mixup-ERM [CI 95%] | p | W/T/L | Đoán lớp đông nhất |",
         "|---|---|---|---|---|---|---|---|"]
    better = worse = 0
    for ds in DSETS:
        e = df[(df.dataset == ds) & (df.alpha == 0)]
        m = df[(df.dataset == ds) & (df.alpha == MAIN_ALPHA)]
        r = paired(df, ds, MAIN_ALPHA)
        better += r["hi"] < 0
        worse += r["lo"] > 0
        L.append(f"| {ds} | {e.test_last.mean():.1f} ± {e.test_last.std():.1f} | "
                 f"{m.test_last.mean():.1f} ± {m.test_last.std():.1f} | {REF_ED[ds]:.1f} / {REF_DTW[ds]:.1f} | "
                 f"{r['delta']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | {r['p']:.3f} | "
                 f"{r['W']}/{r['T']}/{r['L']} | {DEFAULT_RATE[ds]:.1f} |")
    L += ["", f"mixup tốt hơn có ý nghĩa (CI 95% < 0) trên {better}/{len(DSETS)} bộ; tệ hơn có ý nghĩa trên "
          f"{worse}/{len(DSETS)} bộ (ở UCI bài báo: tốt hơn trên 4/6 bộ, không bộ nào tệ hơn).", "",
          "W/T/L: số seed mà mixup thắng / hòa / thua ERM (cùng seed = cùng khởi tạo và thứ tự batch).", ""]

    # ---- Quét α
    L += [f"## Điểm thưởng: quét α ({PREP}, 10 epoch, {n_seed} seed); cột 0 = ERM", "",
          "| dataset | " + " | ".join(f"{a:g}" for a in [0.0] + alphas) + " |",
          "|---" * (len(alphas) + 2) + "|"]
    best = {}
    for ds in DSETS:
        means = [df[(df.dataset == ds) & (df.alpha == a)].test_last.mean() for a in [0.0] + alphas]
        L.append(f"| {ds} | " + " | ".join(f"{v:.2f}" for v in means) + " |")
        mm = {a: v for a, v in zip(alphas, means[1:])}
        best[ds] = min(mm, key=mm.get)
    L += ["", "α có lỗi trung bình thấp nhất (chỉ để tham khảo: chọn trên tập test, chênh lệch thường nhỏ hơn CI): "
          + ", ".join(f"{d}={best[d]:g}" for d in DSETS), "",
          "Δ mixup - ERM theo α, ghép theo seed, [CI 95%] và p (t ghép cặp):", "",
          "| dataset | " + " | ".join(f"α={a:g}" for a in alphas) + " |", "|---" * (len(alphas) + 1) + "|"]
    sig = 0
    for ds in DSETS:
        cells = []
        for a in alphas:
            r = paired(df, ds, a)
            star = "**" if (r["hi"] < 0 or r["lo"] > 0) else ""
            sig += bool(star)
            cells.append(f"{star}{r['delta']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]{star}, p={r['p']:.3f}")
        L.append(f"| {ds} | " + " | ".join(cells) + " |")
    k = len(DSETS) * len(alphas)
    L += ["", f"In đậm: CI 95% không chứa 0 ({sig}/{k} cấu hình). Nếu hiệu chỉnh Bonferroni cho {k} phép "
          f"kiểm định thì ngưỡng p là {0.05 / k:.4f}.", ""]

    # ---- Khoảng cách test - train theo α
    L += [f"## Điểm thưởng: khoảng cách tổng quát hóa theo α ({PREP}, 10 epoch, {n_seed} seed)", "",
          "| dataset | đại lượng | " + " | ".join(f"{a:g}" for a in [0.0] + alphas) + " |",
          "|---|---" + "|---" * (len(alphas) + 1) + "|"]
    for ds in DSETS:
        for col, name in [("train", "lỗi train"), ("gap", "test - train")]:
            v = [df[(df.dataset == ds) & (df.alpha == a)][col].mean() for a in [0.0] + alphas]
            L.append(f"| {ds} | {name} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    L += ["", "`test - train` = lỗi test - lỗi train (lớn = overfit nhiều). Cột 0 = ERM.", ""]
    if h100 is not None:
        L += e100_section(h100, n_ep)
    L += ["## Không có trong phần này (khác thư mục 3.6 UCI)", "",
          "- Bản tiền xử lý standardized: dữ liệu UCR đã chuẩn hóa sẵn theo từng chuỗi."]
    if h100 is None:
        L += ["- Huấn luyện 100 epoch: chưa chạy. `exp36_curves.png` vẽ lỗi test theo epoch trong 10 epoch đã chạy."]
    L += ["",
          "## Ghi chú dữ liệu", "",
          "Tải tay `ECG200.zip`, `ECG5000.zip`, `FordA.zip` từ `timeseriesclassification.com/aeon-toolkit/` "
          "bằng trình duyệt (tải bằng code bị HTTP 403), upload thành Kaggle Dataset. Kích thước train/test, "
          "độ dài và số lớp khớp DataSummary.csv của UCR. Môi trường: Kaggle CPU, Python 3.13, torch 2.11.0+cpu.", ""]
    open(os.path.join(dest, "exp36_report.md"), "w", encoding="utf-8").write("\n".join(L))


def figures(df, hist, dest, h100=None, n_ep=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    B, O = "tab:blue", "tab:orange"
    alphas = sorted(a for a in df.alpha.unique() if a > 0)
    ys = np.arange(len(DSETS))[::-1]

    # ---- exp36_errors.png
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for y, ds in zip(ys, DSETS):
        e = df[(df.dataset == ds) & (df.alpha == 0)].test_last
        m = df[(df.dataset == ds) & (df.alpha == MAIN_ALPHA)].test_last
        ax.errorbar(e.mean(), y + 0.15, xerr=e.std(), fmt="o", color=B, capsize=3,
                    label="ERM (nhóm)" if y == ys[0] else None)
        ax.errorbar(m.mean(), y - 0.15, xerr=m.std(), fmt="o", color=O, capsize=3,
                    label=f"mixup α={MAIN_ALPHA:g} (nhóm)" if y == ys[0] else None)
        ax.plot(REF_ED[ds], y, "s", mfc="none", mec="k", label="1-NN ED (UCR)" if y == ys[0] else None)
        ax.plot(REF_DTW[ds], y, "^", mfc="none", mec="k", label="1-NN DTW (UCR)" if y == ys[0] else None)
        ax.plot([DEFAULT_RATE[ds]] * 2, [y - 0.3, y + 0.3], color="gray", lw=2,
                label="đoán lớp đông nhất" if y == ys[0] else None)
    ax.set_yticks(ys, DSETS)
    ax.set_xlim(0, 60)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("lỗi test (%)")
    ax.set_title(f"Tiền xử lý: {PREP} (UCR, 10 epoch)")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(dest, "exp36_errors.png"), dpi=150)
    plt.close(fig)

    # ---- exp36_delta.png: Δ mixup - ERM [CI 95%] theo α, mỗi bộ một hàng
    cmap = plt.get_cmap("Oranges")
    cols = [cmap(0.35 + 0.6 * i / max(1, len(alphas) - 1)) for i in range(len(alphas))]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    off = np.linspace(0.3, -0.3, len(alphas))
    for y, ds in zip(ys, DSETS):
        for o, a, c in zip(off, alphas, cols):
            r = paired(df, ds, a)
            ax.errorbar(r["delta"], y + o, xerr=[[r["delta"] - r["lo"]], [r["hi"] - r["delta"]]],
                        fmt="D" if a == MAIN_ALPHA else "o", color=c, capsize=3,
                        mec="k" if a == MAIN_ALPHA else c, label=f"α={a:g}" if y == ys[0] else None)
    ax.axvline(0, color="gray", lw=1)
    ax.set_yticks(ys, DSETS)
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("Δ lỗi = mixup - ERM (%)   (âm = mixup tốt hơn)")
    ax.set_title(f"Tiền xử lý: {PREP}: mixup - ERM theo α (CI 95%, ghép theo seed)")
    ax.legend(fontsize=8, loc="lower right", title="nhóm (CI 95%)", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(dest, "exp36_delta.png"), dpi=150)
    plt.close(fig)

    # ---- exp36_alpha.png
    fig, axes = plt.subplots(1, len(DSETS), figsize=(14, 4.2))
    for ax, ds in zip(axes, DSETS):
        e = df[(df.dataset == ds) & (df.alpha == 0)].test_last.mean()
        mu = np.array([df[(df.dataset == ds) & (df.alpha == a)].test_last.mean() for a in alphas])
        sd = np.array([df[(df.dataset == ds) & (df.alpha == a)].test_last.std() for a in alphas])
        ax.axhline(e, color="gray", ls="--", label="ERM")
        ax.fill_between(alphas, mu - sd, mu + sd, color=O, alpha=0.2, lw=0)
        ax.plot(alphas, mu, "o-", color=O, label="mixup")
        ax.set_xscale("log")
        ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
        ax.minorticks_off()
        ax.set_xlabel("α")
        ax.set_ylabel("lỗi test (%)")
        ax.set_title(ds)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(dest, "exp36_alpha.png"), dpi=150)
    plt.close(fig)

    # ---- exp36_curves.png: lỗi test theo epoch, trung bình qua seed, vùng mờ = 1 std
    H = h100 if h100 is not None else hist
    long = h100 is not None
    fig, axes = plt.subplots(1, len(DSETS), figsize=(14, 4.2))
    for ax, ds in zip(axes, DSETS):
        for a, c, name in [(0.0, B, "ERM"), (MAIN_ALPHA, O, f"mixup α={MAIN_ALPHA:g}")]:
            g = H[(H.dataset == ds) & (H.alpha == a)].groupby("epoch").test_err
            mu, sd, n = g.mean(), g.std(), int(g.count().min())
            x = mu.index + 1
            ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.2, lw=0)
            ax.plot(x, mu, color=c, lw=1.6, label=f"{name} (TB {n} seed)")
        if long:
            ax.axvline(10, color="gray", ls=":", lw=1, label="epoch 10 (mốc của Bảng 4)")
        else:
            ax.set_xticks(range(1, 11))
        ax.set_title(ds)
        ax.set_xlabel("epoch")
        ax.set_ylabel("lỗi test (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"exp36 (UCR, {PREP}): lỗi test theo epoch, trung bình qua seed (vùng mờ = ± 1 std)"
                 + (f", {n_ep} epoch" if long else ", 10 epoch"))
    fig.tight_layout()
    fig.savefig(os.path.join(dest, "exp36_curves.png"), dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="./results")
    p.add_argument("--dest", default="./3.6_ucr")
    a = p.parse_args(argv)
    os.makedirs(a.dest, exist_ok=True)
    df, hist = load(a.out_dir)
    if df is None:
        raise SystemExit(f"Không thấy kết quả 10 epoch trong {a.out_dir}/exp36_ucr")
    e100, h100 = load(a.out_dir, "exp36_ucr_e100")
    n_ep = int(e100.epochs.max()) if e100 is not None else None
    print("Có kết quả dài:", f"{n_ep} epoch, {len(e100)} lần chạy" if e100 is not None else "không")
    write_csv(df, a.dest, e100)
    write_md(df, a.dest, h100, n_ep)
    figures(df, hist, a.dest, h100, n_ep)
    print("Đã ghi:", sorted(os.listdir(a.dest)))


if __name__ == "__main__":
    main()
