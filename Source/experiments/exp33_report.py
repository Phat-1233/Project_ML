"""Gom kết quả 3.3 thành bảng giống Bảng 4 của bài báo (+ biểu đồ lỗi validation theo epoch).

Đọc mọi <results>/exp33_speech/*/summary.json, gom theo (model, α) qua các seed.

    python experiments/exp33_report.py --results ./results
    -> results/exp33_report.csv, exp33_report.md, exp33_curves.png

Mỗi ô ghi "nhóm ± std (bài báo)"; std chỉ có khi chạy >= 2 seed. Bài báo không nói lấy lỗi
ở epoch nào, nên báo cả hai cách: chọn epoch theo validation (cột chính) và epoch cuối.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

# Bảng 4 (Figure 4): (model, α) -> (lỗi validation, lỗi test), đơn vị %.
# Đây cũng là danh sách cấu hình notebook sẽ chạy.
PAPER = {
    ("lenet", 0.0): (9.8, 10.3),
    ("lenet", 0.1): (10.1, 10.8),
    ("lenet", 0.2): (10.2, 11.3),
    ("vgg11", 0.0): (5.0, 4.6),
    ("vgg11", 0.1): (4.0, 3.8),
    ("vgg11", 0.2): (3.9, 3.4),
}
MODEL_LABEL = {"lenet": "LeNet", "vgg11": "VGG-11"}
# (cột, khóa trong summary.json, chỉ số trong PAPER[key]: 0 = val, 1 = test)
COLS = (
    ("Val best", "val_best_err", 0),
    ("Test @ best val", "test_at_best_val_err", 1),
    ("Val last", "last_val_err", 0),
    ("Test last", "last_test_err", 1),
)


def label(alpha: float) -> str:
    return "ERM" if alpha <= 0 else f"mixup (α={alpha:g})"


def collect(root: Path) -> dict:
    """{(model, α): [summary, ...]}, chỉ lấy lần chạy đã xong (có test_at_best_val_err)."""
    runs: dict[tuple, list[dict]] = {}
    for s in sorted(root.glob("exp33_speech/*/summary.json")):
        summ = json.loads(s.read_text())
        if "test_at_best_val_err" not in summ:
            continue
        cfg = json.loads((s.parent / "config.json").read_text())["config"]
        runs.setdefault((cfg["model"], float(cfg["alpha"])), []).append(summ)
    return runs


def _fmt(vals: list[float], paper) -> str:
    s = f"{statistics.mean(vals):.2f}" + (f" ± {statistics.stdev(vals):.2f}" if len(vals) > 1 else "")
    return s + (f" ({paper:.1f})" if paper is not None else "")


def build_rows(runs: dict) -> list[dict]:
    rows = []
    for key in sorted(runs):
        model, alpha = key
        paper = PAPER.get(key, (None, None))
        row = {"model": MODEL_LABEL.get(model, model), "method": label(alpha), "n_seeds": len(runs[key])}
        for col, m, pi in COLS:
            row[col] = _fmt([r[m] for r in runs[key]], paper[pi])
        row["best val epoch"] = ", ".join(str(r["best_val_epoch"]) for r in runs[key])
        rows.append(row)
    return rows


def to_markdown(rows: list[dict]) -> str:
    if not rows:
        return "_Chưa có lần chạy nào xong._\n"
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows]
    return ("\n".join(lines) + "\nMỗi ô: nhóm (± std qua seed) (bài báo). Đơn vị: % lỗi. "
            "\"@ best val\": lỗi test ở epoch có lỗi validation thấp nhất.\n")


def plot_curves(root: Path, out: Path):
    """Mỗi mô hình một ô: lỗi validation theo epoch; mỗi α một màu cố định, mỗi seed một đường."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {0.0: "tab:gray", 0.1: "tab:blue", 0.2: "tab:orange"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), squeeze=False)
    for ax, model in zip(axes[0], ("lenet", "vgg11")):
        seen = set()
        for s in sorted(root.glob(f"exp33_speech/{model}_*/history.csv")):
            cfg = json.loads((s.parent / "config.json").read_text())["config"]
            alpha = float(cfg["alpha"])
            with open(s) as f:
                h = list(csv.DictReader(f))
            ax.plot([int(r["epoch"]) for r in h], [float(r["val_err"]) for r in h],
                    color=colors.get(alpha, "tab:green"), alpha=0.8,
                    label=None if alpha in seen else label(alpha))
            seen.add(alpha)
        ax.set(title=MODEL_LABEL[model], xlabel="epoch", ylabel="lỗi validation (%)")
        ax.set_ylim(top=30 if model == "lenet" else 20)
        if seen:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="./results")
    p.add_argument("--no-plot", action="store_true")
    a = p.parse_args(argv)
    root = Path(a.results)
    runs = collect(root)
    rows = build_rows(runs)
    if rows:
        with open(root / "exp33_report.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    md = to_markdown(rows)
    (root / "exp33_report.md").write_text(md, encoding="utf-8")
    print(md)
    if runs and not a.no_plot:
        plot_curves(root, root / "exp33_curves.png")
    return rows


if __name__ == "__main__":
    main()
