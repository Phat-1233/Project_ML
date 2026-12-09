"""Gộp kết quả exp36_ucr thành bảng + biểu đồ (dùng trong notebook để xem nhanh).

Đọc mọi results/exp36_ucr/<bộ>/<phương_pháp>_seed<k>/summary.json rồi ghi vào
results/exp36_ucr/report/:
  all_runs.csv            mỗi lần chạy một dòng
  table_long.csv          mỗi (bộ, α) một dòng: mean, std, gap, so với ERM, p-value
  table_report.csv        lỗi test "mean ± std" theo α
  fig1_err_vs_alpha.png   lỗi test và lỗi train theo α, mỗi bộ một ô
  fig2_gap_vs_alpha.png   lỗi test - lỗi train theo α

So với ERM: ghép cặp theo seed (cùng seed = cùng init và thứ tự batch), t-test ghép cặp.

Chạy (từ thư mục Source):  python experiments/exp36_ucr_report.py --out-dir ./results
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

# 1-NN theo DataSummary.csv của UCR Archive 2018 (đổi sang %), chỉ để tham chiếu
REF_ED = {"ECG200": 12.00, "ECG5000": 7.51, "FordA": 33.48}
REF_DTW = {"ECG200": 12.00, "ECG5000": 7.49, "FordA": 30.91}


def load_runs(out_dir: str) -> pd.DataFrame:
    recs = []
    for f in glob.glob(os.path.join(out_dir, "exp36_ucr", "*", "*", "summary.json")):
        parts = f.replace("\\", "/").split("/")
        ds, run = parts[-3], parts[-2]
        method, seed = run.rsplit("_seed", 1)
        alpha = 0.0 if method == "erm" else float(method.replace("mixup_a", ""))
        s = json.load(open(f))
        recs.append({"dataset": ds, "alpha": alpha, "seed": int(seed),
                     "test_err": s["last_err"], "train_err": s.get("last_train_err", np.nan),
                     "best_test_err": s["best_err"]})
    if not recs:
        raise SystemExit(f"Không thấy summary.json nào trong {out_dir}/exp36_ucr")
    df = pd.DataFrame(recs).sort_values(["dataset", "alpha", "seed"]).reset_index(drop=True)
    df["gap"] = df.test_err - df.train_err
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import ttest_rel

    rows = []
    for (ds, a), g in df.groupby(["dataset", "alpha"]):
        erm = df[(df.dataset == ds) & (df.alpha == 0)].set_index("seed").test_err
        cur = g.set_index("seed").test_err
        common = sorted(set(erm.index) & set(cur.index))
        diff = (cur[common] - erm[common]) if common else pd.Series(dtype=float)
        p = np.nan
        if a > 0 and len(common) >= 2 and diff.std() > 0:
            p = ttest_rel(cur[common], erm[common]).pvalue
        rows.append({
            "dataset": ds, "alpha": a, "n_seed": len(g),
            "test_mean": g.test_err.mean(), "test_std": g.test_err.std(),
            "train_mean": g.train_err.mean(), "gap_mean": g.gap.mean(), "gap_std": g.gap.std(),
            "minus_erm_mean": round(diff.mean(), 6) + 0.0 if a > 0 else np.nan,
            "p_value_vs_erm": p,
            "ref_1nn_ed": REF_ED.get(ds), "ref_1nn_dtw": REF_DTW.get(ds),
        })
    return pd.DataFrame(rows)


def alpha_label(a: float) -> str:
    return "0\n(ERM)" if a == 0 else f"{a:g}"


def plot(tab: pd.DataFrame, out: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alphas = sorted(tab.alpha.unique())
    xs = np.arange(len(alphas))
    dsets = [d for d in ["ECG200", "ECG5000", "FordA"] if d in set(tab.dataset)] + \
            sorted(set(tab.dataset) - {"ECG200", "ECG5000", "FordA"})

    # hình 1: lỗi test và lỗi train theo α, mỗi bộ một ô
    fig, axes = plt.subplots(1, len(dsets), figsize=(4.5 * len(dsets), 4), squeeze=False)
    for ax, ds in zip(axes[0], dsets):
        t = tab[tab.dataset == ds].set_index("alpha").reindex(alphas)
        ax.errorbar(xs, t.test_mean, yerr=t.test_std, fmt="o-", color="tab:blue", capsize=3, label="lỗi test")
        ax.plot(xs, t.train_mean, "o--", color="tab:orange", label="lỗi train")
        if ds in REF_ED:
            ax.axhline(REF_ED[ds], color="gray", ls=":", label="1-NN ED (UCR)")
        ax.set_xticks(xs, [alpha_label(a) for a in alphas])
        ax.set_ylim(bottom=0)
        ax.set(title=ds, xlabel="α", ylabel="lỗi (%)")
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_err_vs_alpha.png"), dpi=150)
    plt.close(fig)

    # hình 2: test - train theo α, cả 3 bộ chung một trục
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for ds in dsets:
        t = tab[tab.dataset == ds].set_index("alpha").reindex(alphas)
        ax.errorbar(xs, t.gap_mean, yerr=t.gap_std, fmt="o-", capsize=3, label=ds)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(xs, [alpha_label(a) for a in alphas])
    ax.set(xlabel="α", ylabel="lỗi test - lỗi train (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_gap_vs_alpha.png"), dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="./results")
    a = p.parse_args(argv)

    out = os.path.join(a.out_dir, "exp36_ucr", "report")
    os.makedirs(out, exist_ok=True)
    df = load_runs(a.out_dir)
    df.to_csv(os.path.join(out, "all_runs.csv"), index=False)
    tab = summarize(df)
    tab.round(4).to_csv(os.path.join(out, "table_long.csv"), index=False)

    rep = tab.assign(cell=tab.apply(lambda r: f"{r.test_mean:.2f} ± {r.test_std:.2f}", axis=1)) \
             .pivot(index="dataset", columns="alpha", values="cell")
    rep.columns = ["ERM" if c == 0 else f"α={c:g}" for c in rep.columns]
    rep["1-NN ED (UCR)"] = [REF_ED.get(d) for d in rep.index]
    rep.to_csv(os.path.join(out, "table_report.csv"))
    plot(tab, out)

    pd.set_option("display.width", 200)
    print("Số seed mỗi cấu hình:", tab.n_seed.min(), "-", tab.n_seed.max())
    print("\nLỗi test (%) ở epoch cuối, mean ± std:\n", rep.to_string())
    show = tab[tab.alpha > 0][["dataset", "alpha", "minus_erm_mean", "p_value_vs_erm", "gap_mean"]]
    print("\nSo với ERM (âm = mixup tốt hơn):\n", show.round(3).to_string(index=False))
    print("\nĐã ghi vào", out)
    return tab


if __name__ == "__main__":
    main()
