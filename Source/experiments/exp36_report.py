"""Mục 3.6: gom kết quả exp36_uci.py thành bảng so với Bảng 4 và biểu đồ cho báo cáo.

Ví dụ (chạy từ thư mục Source):
    python experiments/exp36_report.py --results ./results
    # sau khi chép kết quả vào reports/ (theo quy ước nhóm, như exp34/exp38):
    python experiments/exp36_report.py --results reports/exp36

Đầu ra nằm ngay trong <results>/ (cùng cách đặt tên với exp34_report.py):
    exp36_report.md     bảng chính + quét α + 100 epoch, dán thẳng vào báo cáo
    exp36_report.csv    bảng chính: 10 epoch, ERM vs mixup α=1, mean ± std qua các seed
    exp36_all_runs.csv  mỗi lần chạy một dòng (để kiểm tra lại mọi con số)
    exp36_errors.png    lỗi test của nhóm cạnh số của bài báo
    exp36_delta.png     hiệu mixup - ERM (âm = mixup tốt hơn) với khoảng tin cậy 95%
    exp36_alpha.csv/.png             điểm thưởng: quét α
    exp36_epochs.csv/.png, exp36_epoch_curves.csv   điểm thưởng: huấn luyện 100 epoch

Cách đọc các cột của bảng chính:
    erm / mixup            lỗi test ở epoch cuối, trung bình ± độ lệch chuẩn qua các seed
    paper_erm / paper_mix  số trong Bảng 4
    rel_dev_erm / _mix     sai khác tương đối so với bài báo = (nhóm - bài báo) / bài báo
    delta                  hiệu theo cặp mixup - ERM (cùng seed), âm là mixup tốt hơn
    ci95                   khoảng tin cậy 95% của delta (phân phối t, n = số seed)
    p_paired               p-value kiểm định t theo cặp (H0: delta = 0)
    W/T/L                  số seed mixup thắng / hòa / thua ERM
    majority               lỗi khi luôn đoán lớp đông nhất của train (mốc "đoán bừa")
    gap_erm / gap_mix      lỗi test - lỗi train ở epoch cuối (lớn = overfit nhiều)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.exp36_data import ALL_DATASETS, PAPER_TABLE4  # noqa: E402

MAIN_ALPHA, MAIN_EPOCHS = 1.0, 10
ERM_COLOR, MIX_COLOR = "#257de0", "#f47230"     # slot 1 và 2 của bảng màu phân loại
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def collect(results_dir: str | Path) -> pd.DataFrame:
    """Đọc mọi summary.json của 3.6. Lần chạy chưa xong (chưa có summary) bị bỏ qua."""
    rows = []
    results_dir = Path(results_dir)
    for f in sorted(results_dir.glob("exp36_uci/*/*/*/summary.json")):
        s = json.loads(f.read_text())
        rows.append({k: s.get(k) for k in ("dataset", "preprocess", "alpha", "seed", "epochs",
                                           "last_err", "last_train_err", "best_err",
                                           "majority_err", "wall_time_s")}
                    | {"run": f.parent.relative_to(results_dir).as_posix()})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"Không thấy kết quả nào trong {results_dir}/exp36_uci")
    return df


def _t_crit(n: int) -> float:
    """Giá trị tới hạn t_{0.975, n-1}; dùng scipy nếu có (Kaggle có sẵn)."""
    try:
        from scipy import stats
        return float(stats.t.ppf(0.975, n - 1))
    except ImportError:  # xấp xỉ khi thiếu scipy
        return {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}.get(n, 1.96)


def _paired_p(d: np.ndarray) -> float:
    if len(d) < 2 or np.allclose(d, d[0]):
        return float("nan") if len(d) < 2 else (1.0 if d[0] == 0 else 0.0)
    try:
        from scipy import stats
        return float(stats.ttest_1samp(d, 0.0).pvalue)
    except ImportError:
        return float("nan")


def paired_stats(erm: pd.Series, mix: pd.Series) -> dict:
    """erm, mix: lỗi test đánh chỉ số theo seed. Chỉ dùng các seed có cả hai."""
    seeds = erm.index.intersection(mix.index)
    d = (mix.loc[seeds] - erm.loc[seeds]).to_numpy(dtype=float)
    n = len(d)
    mean = float(d.mean()) if n else float("nan")
    half = _t_crit(n) * d.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return {"n_seeds": n, "delta": mean, "ci_lo": mean - half, "ci_hi": mean + half,
            "p_paired": _paired_p(d), "wins": int((d < 0).sum()), "ties": int((d == 0).sum()),
            "losses": int((d > 0).sum())}


def main_table(df: pd.DataFrame, alpha: float = MAIN_ALPHA, epochs: int = MAIN_EPOCHS) -> pd.DataFrame:
    df = df[df.epochs == epochs]
    out = []
    for pre in ["raw", "standardized"]:
        for ds in ALL_DATASETS:
            sub = df[(df.preprocess == pre) & (df.dataset == ds)]
            erm = sub[sub.alpha <= 0].set_index("seed")
            mix = sub[np.isclose(sub.alpha, alpha)].set_index("seed")
            if erm.empty or mix.empty:
                continue
            p_erm, p_mix = PAPER_TABLE4[ds]
            row = {
                "preprocess": pre, "dataset": ds,
                "erm_mean": erm.last_err.mean(), "erm_std": erm.last_err.std(ddof=1),
                "mix_mean": mix.last_err.mean(), "mix_std": mix.last_err.std(ddof=1),
                "paper_erm": p_erm, "paper_mix": p_mix,
                "majority": erm.majority_err.mean(),
                "gap_erm": (erm.last_err - erm.last_train_err).mean(),
                "gap_mix": (mix.last_err - mix.last_train_err).mean(),
            }
            row["rel_dev_erm"] = 100 * (row["erm_mean"] - p_erm) / p_erm
            row["rel_dev_mix"] = 100 * (row["mix_mean"] - p_mix) / p_mix
            row["paper_delta"] = p_mix - p_erm
            row.update(paired_stats(erm.last_err, mix.last_err))
            out.append(row)
    return pd.DataFrame(out)


def to_markdown(t: pd.DataFrame) -> str:
    """Bảng markdown gọn để dán vào báo cáo."""
    lines = []
    for pre, g in t.groupby("preprocess", sort=False):
        lines += [f"\n### Tiền xử lý: {pre}\n",
                  "| Dataset | ERM (nhóm) | mixup (nhóm) | ERM / mixup (bài báo) | Lệch tương đối ERM / mixup "
                  "| Δ mixup−ERM [CI 95%] | p | W/T/L | Đoán lớp đông nhất |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            lines.append(
                f"| {r.dataset} | {r.erm_mean:.1f} ± {r.erm_std:.1f} | {r.mix_mean:.1f} ± {r.mix_std:.1f} "
                f"| {r.paper_erm:.1f} / {r.paper_mix:.1f} | {r.rel_dev_erm:+.0f}% / {r.rel_dev_mix:+.0f}% "
                f"| {r.delta:+.2f} [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}] | {r.p_paired:.3f} "
                f"| {r.wins}/{r.ties}/{r.losses} | {r.majority:.1f} |")
        better = int(((g.ci_hi < 0)).sum())
        worse = int(((g.ci_lo > 0)).sum())
        lines.append(f"\nmixup tốt hơn có ý nghĩa (CI 95% < 0) trên {better}/{len(g)} bộ; "
                     f"tệ hơn có ý nghĩa trên {worse}/{len(g)} bộ. "
                     f"Bài báo: mixup tốt hơn trên 4/6 bộ, không bộ nào tệ hơn.")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Biểu đồ
# --------------------------------------------------------------------------- #

def _style(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(colors=INK_2, length=0)
    for lab in ax.get_yticklabels():
        lab.set_color(INK)


def plot_errors(t: pd.DataFrame, path: Path):
    """Dot plot: mỗi dòng một bộ dữ liệu; chấm đặc = nhóm (± std), chấm rỗng = bài báo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pres = list(dict.fromkeys(t.preprocess))
    fig, axes = plt.subplots(1, len(pres), figsize=(5.2 * len(pres), 4.2), sharey=True, squeeze=False)
    for ax, pre in zip(axes[0], pres):
        g = t[t.preprocess == pre].reset_index(drop=True)
        y = np.arange(len(g))[::-1]
        for off, mean, std, paper, color, lab in [
            (0.14, "erm_mean", "erm_std", "paper_erm", ERM_COLOR, "ERM"),
            (-0.14, "mix_mean", "mix_std", "paper_mix", MIX_COLOR, "mixup α=1")]:
            ax.errorbar(g[mean], y + off, xerr=g[std], fmt="o", ms=7, color=color, ecolor=color,
                        elinewidth=2, capsize=0, label=f"{lab} (nhóm, ± std)", zorder=3)
            ax.scatter(g[paper], y + off, s=60, facecolors="none", edgecolors=color, linewidths=2,
                       label=f"{lab} (bài báo)", zorder=4)
        ax.scatter(g["majority"], y, marker="|", s=220, color=INK_2, linewidths=2,
                   label="đoán lớp đông nhất", zorder=2)
        ax.set_yticks(y, g.dataset)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Lỗi phân loại trên test (%)", color=INK_2)
        ax.set_title(f"Tiền xử lý: {pre}", color=INK, loc="left", fontsize=11)
        _style(ax)
    h, l = axes[0][0].get_legend_handles_labels()
    order = [l.index(x) for x in sorted(l, key=lambda s: (0 if "nhóm" in s else 1 if "bài báo" in s else 2))]
    h, l = [h[i] for i in order], [l[i] for i in order]
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("3.6 UCI: lỗi test của nhóm (10 seed) so với Bảng 4", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_delta(t: pd.DataFrame, path: Path):
    """Hiệu mixup - ERM theo cặp; trái số 0 = mixup tốt hơn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pres = list(dict.fromkeys(t.preprocess))
    fig, axes = plt.subplots(1, len(pres), figsize=(5.2 * len(pres), 4.2), sharey=True, squeeze=False)
    lim = max(3.0, float(np.nanmax(np.abs(t[["ci_lo", "ci_hi", "paper_delta"]].to_numpy()))) * 1.1)
    for ax, pre in zip(axes[0], pres):
        g = t[t.preprocess == pre].reset_index(drop=True)
        y = np.arange(len(g))[::-1]
        ax.axvline(0, color=INK_2, linewidth=1)
        ax.errorbar(g.delta, y, xerr=[g.delta - g.ci_lo, g.ci_hi - g.delta], fmt="o", ms=7,
                    color=ERM_COLOR, elinewidth=2, capsize=0, label="nhóm: trung bình [CI 95%]", zorder=3)
        ax.scatter(g.paper_delta, y, marker="D", s=40, facecolors="none", edgecolors=INK,
                   linewidths=1.5, label="bài báo", zorder=4)
        ax.set_yticks(y, g.dataset)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("Δ lỗi = mixup − ERM (điểm %)   ← mixup tốt hơn", color=INK_2)
        ax.set_title(f"Tiền xử lý: {pre}", color=INK, loc="left", fontsize=11)
        _style(ax)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("mixup có giúp trên dữ liệu bảng? Hiệu theo cặp qua các seed", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Điểm thưởng: quét α và số epoch
# --------------------------------------------------------------------------- #

def alpha_table(df: pd.DataFrame, preprocess: str = "standardized", epochs: int = MAIN_EPOCHS) -> pd.DataFrame:
    """Lỗi test trung bình theo α (α = 0 là ERM). Chỉ giữ các seed có ĐỦ mọi α để công bằng."""
    sub = df[(df.preprocess == preprocess) & (df.epochs == epochs)]
    rows = []
    for ds in ALL_DATASETS:
        g = sub[sub.dataset == ds]
        if g.alpha.nunique() < 3:
            continue
        piv = g.pivot_table(index="seed", columns="alpha", values="last_err").dropna()
        if piv.empty:
            continue
        n = len(piv)
        half = _t_crit(n) * piv.std(ddof=1) / np.sqrt(n) if n > 1 else piv.mean() * np.nan
        for al in piv.columns:
            rows.append({"dataset": ds, "alpha": al, "n_seeds": n, "err_mean": piv[al].mean(),
                         "ci_half": half[al], "delta_vs_erm": (piv[al] - piv[0.0]).mean()
                         if 0.0 in piv.columns else np.nan})
    return pd.DataFrame(rows)


def epoch_curves(df: pd.DataFrame, epochs: int, root: str | Path, preprocess: str = "standardized") -> pd.DataFrame:
    """Đọc history.csv của các lần chạy dài: lỗi train/test từng epoch, trung bình qua seed."""
    runs = df[(df.preprocess == preprocess) & (df.epochs == epochs)]
    frames = []
    for r in runs.itertuples():
        h = pd.read_csv(Path(root) / r.run / "history.csv")
        frames.append(pd.DataFrame({"dataset": r.dataset, "alpha": r.alpha, "seed": r.seed,
                                    "epoch": h.epoch + 1, "test_err": h.test_err,
                                    "train_err": h.train_err}))
    if not frames:
        return pd.DataFrame()
    h = pd.concat(frames)
    return (h.groupby(["dataset", "alpha", "epoch"])
             .agg(test_err=("test_err", "mean"), train_err=("train_err", "mean"), n_seeds=("seed", "nunique"))
             .reset_index())


def epoch_summary(curves: pd.DataFrame, at=(MAIN_EPOCHS,)) -> pd.DataFrame:
    """So sánh ERM vs mixup α=1 tại epoch 10 (như bài báo) và epoch cuối."""
    rows = []
    for ds, g in curves.groupby("dataset", sort=False):
        last = int(g.epoch.max())
        for ep in list(at) + [last]:
            e = g[(g.alpha <= 0) & (g.epoch == ep)]
            m = g[np.isclose(g.alpha, MAIN_ALPHA) & (g.epoch == ep)]
            if e.empty or m.empty:
                continue
            rows.append({"dataset": ds, "epoch": ep, "erm": float(e.test_err.iloc[0]),
                         "mixup": float(m.test_err.iloc[0]),
                         "delta": float(m.test_err.iloc[0] - e.test_err.iloc[0]),
                         "erm_gap": float(e.test_err.iloc[0] - e.train_err.iloc[0]),
                         "mixup_gap": float(m.test_err.iloc[0] - m.train_err.iloc[0])})
    return pd.DataFrame(rows).drop_duplicates(["dataset", "epoch"])


def _md(df: pd.DataFrame, index: bool = True) -> str:
    """Bảng markdown không cần thư viện tabulate."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    fmt = lambda v: f"{v:g}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def _facets(n: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.7 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return plt, fig, axes.flat


def _style_facet(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)


def plot_alpha(at: pd.DataFrame, path: Path):
    """Mỗi ô một bộ dữ liệu: lỗi test theo α (thang log), đường ngang nét đứt = ERM."""
    dss = list(dict.fromkeys(at.dataset))
    plt, fig, axes = _facets(len(dss))
    for ax, ds in zip(axes, dss):
        g = at[(at.dataset == ds) & (at.alpha > 0)].sort_values("alpha")
        erm = at[(at.dataset == ds) & (at.alpha <= 0)]
        if not erm.empty:
            e = float(erm.err_mean.iloc[0])
            ax.axhline(e, color=INK_2, linestyle="--", linewidth=1.2)
            ax.annotate("ERM", (g.alpha.min(), e), textcoords="offset points", xytext=(0, 4),
                        fontsize=8, color=INK_2)
        ax.fill_between(g.alpha, g.err_mean - g.ci_half, g.err_mean + g.ci_half,
                        color=MIX_COLOR, alpha=0.18, linewidth=0)
        ax.plot(g.alpha, g.err_mean, color=MIX_COLOR, linewidth=2, marker="o", ms=5)
        ax.set_xscale("log")
        ax.set_xticks(g.alpha, [f"{a:g}" for a in g.alpha], fontsize=7)
        ax.minorticks_off()
        ax.set_title(ds, fontsize=10, color=INK, loc="left")
        _style_facet(ax)
    fig.supxlabel("α của Beta(α, α) (thang log)", color=INK_2, fontsize=10)
    fig.supylabel("Lỗi test (%)", color=INK_2, fontsize=10)
    n = int(at.n_seeds.min())
    fig.suptitle(f"Độ nhạy theo α: mixup (cam, dải = CI 95%, {n} seed) so với ERM (nét đứt); "
                 "dữ liệu đã chuẩn hóa, 10 epoch", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_epochs(curves: pd.DataFrame, path: Path):
    """Mỗi ô một bộ dữ liệu: lỗi test theo epoch, ERM (xanh) vs mixup α=1 (cam)."""
    dss = list(dict.fromkeys(curves.dataset))
    plt, fig, axes = _facets(len(dss))
    for ax, ds in zip(axes, dss):
        g = curves[curves.dataset == ds]
        for cond, color, lab in [(g.alpha <= 0, ERM_COLOR, "ERM"),
                                 (np.isclose(g.alpha, MAIN_ALPHA), MIX_COLOR, "mixup α=1")]:
            c = g[cond]
            ax.plot(c.epoch, c.test_err, color=color, linewidth=2, label=lab)
        ax.axvline(MAIN_EPOCHS, color=INK_2, linewidth=1, linestyle=":")
        ax.set_title(ds, fontsize=10, color=INK, loc="left")
        _style_facet(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower right", frameon=False, fontsize=10, labelcolor=INK,
               bbox_to_anchor=(0.97, 0.12))
    fig.supxlabel("Epoch (đường chấm = 10 epoch của bài báo)", color=INK_2, fontsize=10)
    fig.supylabel("Lỗi test (%)", color=INK_2, fontsize=10)
    n = int(curves.n_seeds.min())
    fig.suptitle(f"Huấn luyện lâu hơn 10 epoch: lỗi test theo epoch (trung bình {n} seed, dữ liệu đã chuẩn hóa)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="./results")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.results)

    df = collect(out)
    df.sort_values(["preprocess", "dataset", "epochs", "alpha", "seed"]).to_csv(
        out / "exp36_all_runs.csv", index=False)
    md = ["# 3.6 Dữ liệu bảng (UCI): ERM vs mixup so với Bảng 4\n",
          "Mỗi ô: % lỗi trên tập test ở epoch cuối. Nhóm: trung bình ± std qua các seed.\n"]

    t = main_table(df)
    if t.empty:
        print("[!] Chưa đủ kết quả cho bảng chính (cần cả α=0 và α=1, 10 epoch, cùng seed).")
    else:
        t.to_csv(out / "exp36_report.csv", index=False)
        md += ["## Bảng chính (10 epoch, mixup α = 1)", to_markdown(t)]
        if not a.no_plots:
            plot_errors(t, out / "exp36_errors.png")
            plot_delta(t, out / "exp36_delta.png")

    # Điểm thưởng (chỉ khi đã chạy các khảo sát tương ứng)
    at = alpha_table(df)
    if not at.empty:
        at.to_csv(out / "exp36_alpha.csv", index=False)
        wide = at.pivot(index="dataset", columns="alpha", values="err_mean").round(1)
        best = at[at.alpha > 0].loc[lambda d: d.groupby("dataset").err_mean.idxmin()]
        md += [f"## Điểm thưởng: quét α (standardized, 10 epoch, {int(at.n_seeds.min())} seed); cột 0 = ERM\n",
               _md(wide),
               "\nα có lỗi trung bình thấp nhất (chỉ để tham khảo: chọn trên tập test, chênh lệch "
               "thường nhỏ hơn CI): " + ", ".join(f"{r.dataset}={r.alpha:g}" for r in best.itertuples()) + "\n"]
        if not a.no_plots:
            plot_alpha(at, out / "exp36_alpha.png")
    long_ep = sorted(e for e in df.epochs.unique() if e > MAIN_EPOCHS)
    if long_ep:
        curves = epoch_curves(df, int(long_ep[-1]), out)
        if not curves.empty:
            curves.to_csv(out / "exp36_epoch_curves.csv", index=False)
            es = epoch_summary(curves)
            es.to_csv(out / "exp36_epochs.csv", index=False)
            md += [f"## Điểm thưởng: huấn luyện {long_ep[-1]} epoch (standardized, "
                   f"{int(curves.n_seeds.min())} seed): ERM vs mixup α=1 tại epoch 10 và epoch cuối\n",
                   _md(es.round(2), index=False),
                   "\n`*_gap` = lỗi test − lỗi train (lớn = overfit nhiều).\n"]
            if not a.no_plots:
                plot_epochs(curves, out / "exp36_epochs.png")

    text = "\n".join(md) + "\n"
    (out / "exp36_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {out / 'exp36_report.md'}")
    return t


if __name__ == "__main__":
    main()
