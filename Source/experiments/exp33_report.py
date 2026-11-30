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


DEAD_ERR = 90.0   # lỗi val tốt nhất > 90% (30 lớp: đoán bừa ~96,7%) = mạng không học được gì


def variant(cfg: dict) -> tuple[float, bool]:
    """(lr, amp) của một lần chạy; bài báo: lr 3e-3, AMP là lựa chọn của nhóm."""
    return float(cfg["lr"]), bool(cfg.get("amp", False))


def variant_label(lr: float, amp: bool) -> str:
    return f"lr {lr:g}, {'AMP' if amp else 'FP32'}"


def collect(root: Path) -> dict:
    """{(model, α, lr, amp): [summary, ...]}, chỉ lấy lần chạy đã xong (có test_at_best_val_err)."""
    runs: dict[tuple, list[dict]] = {}
    for s in sorted(root.glob("exp33_speech/*/summary.json")):
        summ = json.loads(s.read_text())
        if "test_at_best_val_err" not in summ:
            continue
        cfg = json.loads((s.parent / "config.json").read_text())["config"]
        runs.setdefault((cfg["model"], float(cfg["alpha"]), *variant(cfg)), []).append(summ)
    return runs


def _fmt(vals: list[float], paper) -> str:
    if not vals:
        return "-"
    s = f"{statistics.mean(vals):.2f}" + (f" ± {statistics.stdev(vals):.2f}" if len(vals) > 1 else "")
    return s + (f" ({paper:.1f})" if paper is not None else "")


def build_rows(runs: dict) -> list[dict]:
    rows = []
    for key in sorted(runs, key=lambda k: (k[0], -k[2], not k[3], k[1])):
        model, alpha, lr, amp = key
        paper = PAPER.get((model, alpha), (None, None))
        rs = runs[key]
        alive = [r for r in rs if r["val_best_err"] <= DEAD_ERR]
        row = {"model": MODEL_LABEL.get(model, model), "setting": variant_label(lr, amp),
               "method": label(alpha), "n_seeds": len(rs), "n_dead": len(rs) - len(alive)}
        for col, m, pi in COLS:
            row[col] = _fmt([r[m] for r in rs], paper[pi])
        # Trung bình chỉ trên các seed học được (để so sánh phương pháp khi có seed chết)
        row["Test @ best val (seed sống)"] = _fmt([r["test_at_best_val_err"] for r in alive], paper[1])
        row["best val epoch"] = ", ".join(str(r["best_val_epoch"]) for r in rs)
        rows.append(row)
    return rows


def to_markdown(rows: list[dict]) -> str:
    if not rows:
        return "_Chưa có lần chạy nào xong._\n"
    head = list(rows[0])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows]
    return ("\n".join(lines) + "\nMỗi ô: nhóm (± std qua seed) (bài báo). Đơn vị: % lỗi. "
            "\"@ best val\": lỗi test ở epoch có lỗi validation thấp nhất. "
            f"n_dead: số seed không học được (lỗi val tốt nhất > {DEAD_ERR:g}%); "
            "các cột khác tính trên MỌI seed, cột \"seed sống\" bỏ các seed đó.\n")


def plot_curves(root: Path, out: Path):
    """Mỗi (mô hình, lr, AMP/FP32) một ô: lỗi validation theo epoch; mỗi α một màu cố định,
    mỗi seed một đường. Seed chết (~96%) nằm ngoài trục, xem cột n_dead."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {0.0: "tab:gray", 0.1: "tab:blue", 0.2: "tab:orange"}
    curves: dict[tuple, list] = {}
    for s in sorted(root.glob("exp33_speech/*/history.csv")):
        cfg = json.loads((s.parent / "config.json").read_text())["config"]
        with open(s) as f:
            h = list(csv.DictReader(f))
        curves.setdefault((cfg["model"], *variant(cfg)), []).append((float(cfg["alpha"]), h))
    panels = sorted(curves, key=lambda k: (k[0], -k[1], not k[2]))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4), squeeze=False)
    for ax, key in zip(axes[0], panels):
        seen = set()
        for alpha, h in curves[key]:
            ax.plot([int(r["epoch"]) for r in h], [float(r["val_err"]) for r in h],
                    color=colors.get(alpha, "tab:green"), alpha=0.8,
                    label=None if alpha in seen else label(alpha))
            seen.add(alpha)
        ax.set(title=f"{MODEL_LABEL.get(key[0], key[0])} ({variant_label(*key[1:])})",
               xlabel="epoch", ylabel="lỗi validation (%)")
        ax.set_ylim(0, 30 if key[0] == "lenet" else 20)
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
