"""Mục 3.5: độ bền của ERM và mixup trước ví dụ đối kháng (FGSM, I-FGSM).

Bài báo dùng 3 ResNet-101 trên ImageNet-2012: ERM-A, ERM-B (hai lần train ERM độc lập)
và một model mixup. Do giới hạn GPU, ta dùng các model CIFAR đã train ở mục 3.2
(cùng protocol 200 epoch, FP32), lấy `final_model` (epoch cuối, không chọn theo tập test).

Hai thiết lập (Bảng 3 của bài báo):
    (a) White-box: tấn công ERM-A bằng chính ERM-A; tấn công mixup bằng chính mixup.
    (b) Black-box: sinh ví dụ đối kháng từ ERM-A, đánh giá trên ERM-B và trên mixup.
Tấn công trên ảnh [0,1]: FGSM bước ε; I-FGSM 10 bước, mỗi bước ε/10. Bài báo dùng ε = 4/255;
script quét nhiều ε (mặc định 1, 2, 4, 8). Cột paper_err chỉ có ở ε = 4.

Lặp theo seed ("trial"): với các seed ERM e_0 < e_1 < ... và mixup m_0 < m_1 < ... tìm được,
trial i dùng ERM-A = e_i, ERM-B = e_{(i+1) mod n}, mixup = m_i, rồi lấy trung bình ± độ lệch chuẩn.
Trial 0 với seed 0, 1 chính là cấu hình cũ (ERM-A seed 0, ERM-B seed 1, mixup seed 0).
Chỉ có ERM seed 0, 1 và mixup seed 0 thì chạy đúng 1 trial như trước.
Lưu ý: các trial dùng chung model (ERM seed 1 vừa là ERM-B của trial 0 vừa là ERM-A của trial 1)
nên không hoàn toàn độc lập.

Script tự tìm model theo `config.json` của từng run (dataset, model, alpha, seed), nên
không phụ thuộc tên thư mục và chấp nhận cả `final_model.pt` lẫn `final_model.zip`.

Đầu ra (trong --out-dir):
    results.json, table3.csv, robustness_ratio.csv   như bản cũ, thêm cột eps_255, độ lệch chuẩn,
                                                      lỗi ảnh sạch và mức tăng lỗi so với ảnh sạch
    eps_curve_top1.png, eps_curve_top5.png            lỗi theo ε (ERM vs mixup, white/black, FGSM/I-FGSM)
    examples.png                                      vài ảnh trước/sau tấn công ở mỗi ε

Ví dụ (chạy từ thư mục Source):
    python experiments/exp35_adversarial.py --dataset cifar100 --runs-root results
    python experiments/exp35_adversarial.py --dataset cifar100 --model wideresnet28_10 --runs-root /kaggle/input
    python experiments/exp35_adversarial.py --dataset cifar100 --eps 4          # chỉ ε = 4 như bài báo
    # chỉ định trực tiếp file (1 trial):
    python experiments/exp35_adversarial.py --dataset cifar100 \\
        --erm-a path/erm_seed0/final_model.pt --erm-b path/erm_seed1/final_model.pt \\
        --mixup path/mixup_a1_seed0/final_model.pt
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cifar import MEAN, NUM_CLASSES, STD, build_cifar  # noqa: E402
from cifar import models as cifar_models  # noqa: E402
from core.attacks import Normalized, fgsm, ifgsm  # noqa: E402
from core.utils import env_info, get_device, set_seed  # noqa: E402

# Bảng 3 của bài báo (ImageNet, ResNet-101, ε = 4), lỗi %.
PAPER_EPS = 4.0
PAPER_TABLE3 = {
    ("white", "FGSM", "top1"): {"ERM": 90.7, "mixup": 75.2},
    ("white", "I-FGSM", "top1"): {"ERM": 99.9, "mixup": 99.6},
    ("white", "FGSM", "top5"): {"ERM": 63.1, "mixup": 49.1},
    ("white", "I-FGSM", "top5"): {"ERM": 93.4, "mixup": 95.8},
    ("black", "FGSM", "top1"): {"ERM": 57.0, "mixup": 46.0},
    ("black", "I-FGSM", "top1"): {"ERM": 57.3, "mixup": 40.9},
    ("black", "FGSM", "top5"): {"ERM": 24.8, "mixup": 17.4},
    ("black", "I-FGSM", "top5"): {"ERM": 18.1, "mixup": 11.8},
}
WEIGHT_NAMES = ("final_model.pt", "final_model.zip")
ATTACKS = ("FGSM", "I-FGSM")
METRICS = ("top1", "top5")
# (thiết lập, model nguồn sinh ví dụ, model bị đánh giá, nhãn trong bảng)
CASES = (("white", "ERM-A", "ERM-A", "ERM"), ("white", "mixup", "mixup", "mixup"),
         ("black", "ERM-A", "ERM-B", "ERM"), ("black", "ERM-A", "mixup", "mixup"))
COLORS = {"ERM": "#257de0", "mixup": "#f47230"}  # xanh / cam, cặp màu an toàn cho người mù màu


# --------------------------------------------------------------------------- #
# Tìm và nạp model
# --------------------------------------------------------------------------- #


def _weights_in(run_dir: Path) -> Path | None:
    for name in WEIGHT_NAMES:
        if (run_dir / name).is_file():
            return run_dir / name
    return None


def find_runs(roots: list[Path], dataset: str, model: str, alpha: float) -> dict[int, Path]:
    """{seed: file trọng số} cho mọi run khớp (dataset, model, alpha), đọc từ config.json.
    Cùng một run xuất hiện nhiều lần (vd output Kaggle gắn lại) được gộp nhờ so history.csv;
    hai run KHÁC nhau cùng seed thì báo lỗi."""
    found: dict[int, dict] = {}
    for root in roots:
        for cfg_path in root.rglob("config.json"):
            w = _weights_in(cfg_path.parent)
            if w is None:
                continue
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))["config"]
            except (json.JSONDecodeError, KeyError, OSError, UnicodeDecodeError):
                continue
            if (cfg.get("dataset") == dataset and cfg.get("model", "preact_resnet18") == model
                    and float(cfg.get("alpha", -1)) == float(alpha) and not cfg.get("limit_batches")
                    and "seed" in cfg):
                hist = cfg_path.parent / "history.csv"
                key = hist.read_bytes() if hist.is_file() else str(w)
                found.setdefault(int(cfg["seed"]), {}).setdefault(key, w)
    out = {}
    for seed, runs in sorted(found.items()):
        if len(runs) > 1:
            raise RuntimeError(f"Có {len(runs)} run khác nhau cùng khớp {dataset}/{model}/alpha={alpha:g}/seed={seed}: "
                               f"{[str(p) for p in runs.values()]}. Thu hẹp --runs-root hoặc dùng --erm-a/--erm-b/--mixup.")
        out[seed] = next(iter(runs.values()))
    return out


def make_trials(args) -> list[dict[str, Path]]:
    """Mỗi trial: {'ERM-A': path, 'ERM-B': path, 'mixup': path}."""
    if args.erm_a or args.erm_b or args.mixup:
        if not (args.erm_a and args.erm_b and args.mixup):
            raise ValueError("Chỉ định trực tiếp thì cần đủ cả --erm-a, --erm-b và --mixup.")
        return [{"ERM-A": Path(args.erm_a), "ERM-B": Path(args.erm_b), "mixup": Path(args.mixup)}]

    roots = [Path(r) for r in args.runs_root]
    erm = find_runs(roots, args.dataset, args.model, 0.0)
    mix = find_runs(roots, args.dataset, args.model, args.mixup_alpha)
    print(f"[exp35] {args.dataset}/{args.model}: tìm thấy ERM seed {sorted(erm)}, "
          f"mixup (alpha={args.mixup_alpha:g}) seed {sorted(mix)}", flush=True)

    if args.erm_a_seed is not None or args.erm_b_seed is not None or args.mixup_seed is not None:
        a, b, m = (args.erm_a_seed if args.erm_a_seed is not None else 0,
                   args.erm_b_seed if args.erm_b_seed is not None else 1,
                   args.mixup_seed if args.mixup_seed is not None else 0)
        missing = [f"ERM seed {s}" for s in (a, b) if s not in erm] + ([f"mixup seed {m}"] if m not in mix else [])
        if missing:
            raise FileNotFoundError(f"Không tìm thấy {', '.join(missing)} trong {', '.join(map(str, roots))}")
        return [{"ERM-A": erm[a], "ERM-B": erm[b], "mixup": mix[m]}]

    e, m = sorted(erm), sorted(mix)
    if len(e) < 2 or not m:
        raise FileNotFoundError(f"Cần ít nhất 2 seed ERM và 1 seed mixup cho {args.dataset}/{args.model}; "
                                f"tìm thấy ERM {e}, mixup {m} trong {', '.join(map(str, roots))}")
    n = max(1, min(len(e), len(m), args.max_trials))
    return [{"ERM-A": erm[e[i]], "ERM-B": erm[e[(i + 1) % len(e)]], "mixup": mix[m[i]]} for i in range(n)]


def read_run_config(weights: Path) -> dict:
    cfg_path = weights.parent / "config.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8"))["config"]
    return {}


def build_model(name: str, num_classes: int) -> torch.nn.Module:
    if hasattr(cifar_models, "build_model"):  # nhánh 3.2 có thêm WRN/DenseNet
        return cifar_models.build_model(name, num_classes)
    if name not in cifar_models.MODELS:
        raise ValueError(f"Bản code này không có model '{name}'. Cần cifar/models.py có build_model "
                         f"(merge nhánh cifar10_100 vào trước khi đóng gói Source).")
    return cifar_models.MODELS[name](num_classes)


def load_model(weights: Path, dataset: str, default_model: str, device) -> tuple[torch.nn.Module, dict]:
    cfg = read_run_config(weights)
    if cfg.get("dataset", dataset) != dataset:
        raise ValueError(f"{weights} được train trên {cfg.get('dataset')}, không phải {dataset}")
    name = cfg.get("model", default_model)
    model = build_model(name, NUM_CLASSES[dataset])
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    # Bọc để model nhận ảnh trong [0,1]; ε khi đó có đúng nghĩa "số mức xám trên 255".
    wrapped = Normalized(model, MEAN, STD).to(device).eval()
    for p in wrapped.parameters():
        p.requires_grad_(False)  # chỉ cần gradient theo input
    info = {"weights": str(weights), "model": name, "alpha": cfg.get("alpha"), "seed": cfg.get("seed"),
            "epochs": cfg.get("epochs"), "amp": cfg.get("amp")}
    return wrapped, info


def model_key(info: dict, weights: Path) -> str:
    """Tên ngắn của một model, vd 'erm_seed0', 'mixup_seed1'."""
    if info.get("alpha") is None or info.get("seed") is None:
        return weights.parent.name
    return f"{'erm' if float(info['alpha']) == 0 else 'mixup'}_seed{info['seed']}"


# --------------------------------------------------------------------------- #
# Đánh giá
# --------------------------------------------------------------------------- #


@torch.no_grad()
def topk_wrong(model, x, y, ks=(1, 5)) -> dict[str, int]:
    logits = model(x)
    pred = logits.topk(min(max(ks), logits.size(1)), 1).indices
    hit = pred.eq(y.view(-1, 1))
    return {f"top{k}": int((~hit[:, :k].any(1)).sum()) for k in ks}


def make_attack(name: str, eps: float, args):
    if name == "FGSM":
        return lambda m, x, y: fgsm(m, x, y, eps)
    step = (args.ifgsm_step / 255.0) if args.ifgsm_step else eps / args.ifgsm_iters
    return lambda m, x, y: ifgsm(m, x, y, eps, step, args.ifgsm_iters)


def _mean(v):
    return round(statistics.mean(v), 2) if v else None


def _std(v, nd=2):
    return round(statistics.stdev(v), nd) if len(v) > 1 else None


def run(args):
    set_seed(args.seed, deterministic=args.deterministic)
    device = get_device(args.device)

    # Model: nạp mỗi file một lần, dù nó xuất hiện ở nhiều trial
    trial_paths = make_trials(args)
    models, infos, keys = {}, {}, {}
    for t in trial_paths:
        for p in t.values():
            rp = p.resolve()
            if rp in keys:
                continue
            m, info = load_model(p, args.dataset, args.model, device)
            k = model_key(info, p)
            if k in models:
                k = f"{k}_{len(models)}"
            keys[rp], models[k], infos[k] = k, m, info
    trials = []
    for i, t in enumerate(trial_paths):
        tr = {role: keys[p.resolve()] for role, p in t.items()}
        if len(set(tr.values())) != 3:
            raise ValueError(f"Trial {i}: ERM-A, ERM-B và mixup phải là 3 model khác nhau ({tr}).")
        trials.append(tr)
        print(f"  trial {i}: ERM-A={tr['ERM-A']}  ERM-B={tr['ERM-B']}  mixup={tr['mixup']}", flush=True)
    for k, info in infos.items():
        print(f"  {k}: {info['weights']}  (model={info['model']}, alpha={info['alpha']}, seed={info['seed']})")

    # Dữ liệu test KHÔNG chuẩn hóa (Normalized lo phần đó), không augmentation
    data = build_cifar(args.dataset, args.data_dir, batch_size=128, test_batch_size=args.batch_size,
                       workers=args.workers, seed=args.seed, augment=False, normalize=False,
                       download=not args.no_download)
    attacks = {(e, a): make_attack(a, e / 255.0, args) for e in args.eps for a in ATTACKS}

    # wrong[(trial, eps, attack, case)][metric]; clean[model][metric]
    wrong = {(ti, e, a, c): {m: 0 for m in METRICS}
             for ti in range(len(trials)) for e in args.eps for a in ATTACKS for c in CASES}
    clean = {k: {m: 0 for m in METRICS} for k in models}
    examples = None
    n, t0 = 0, time.time()
    for bi, (x, y) in enumerate(data.test):
        if args.limit_batches and bi >= args.limit_batches:
            break
        if args.max_images and n >= args.max_images:
            break
        if args.max_images:
            x, y = x[: args.max_images - n], y[: args.max_images - n]
        x, y = x.to(device), y.to(device)
        for k, m in models.items():
            for met, v in topk_wrong(m, x, y).items():
                clean[k][met] += v
        if args.examples > 0 and (examples is None or examples["x"].size(0) < args.examples):
            examples = collect_examples(examples, models[trials[0]["ERM-A"]], x, y, args)
        for ti, tr in enumerate(trials):
            for (e, a), attack in attacks.items():
                adv = {src: attack(models[tr[src]], x, y) for src in ("ERM-A", "mixup")}  # sinh 1 lần, dùng lại
                for c in CASES:
                    _, src, tgt, _ = c
                    for met, v in topk_wrong(models[tr[tgt]], adv[src], y).items():
                        wrong[(ti, e, a, c)][met] += v
        n += y.size(0)
        if bi % 10 == 0:
            print(f"  batch {bi}: {n} ảnh, {time.time() - t0:.0f}s", flush=True)

    pct = lambda v: 100.0 * v / n
    clean_pct = {k: {met: pct(v) for met, v in d.items()} for k, d in clean.items()}

    rows = []
    for e in args.eps:
        for c in CASES:
            setting, src, tgt, label = c
            for a in ATTACKS:
                for met in METRICS:
                    errs = [pct(wrong[(ti, e, a, c)][met]) for ti in range(len(trials))]
                    cleans = [clean_pct[tr[tgt]][met] for tr in trials]
                    incs = [er - cl for er, cl in zip(errs, cleans)]
                    rows.append({
                        "eps_255": e, "setting": setting, "attack": a, "metric": met, "method": label,
                        "source_model": src, "target_model": tgt,
                        "err": _mean(errs),                                   # trung bình qua các trial
                        "paper_err": PAPER_TABLE3[(setting, a, met)][label] if e == PAPER_EPS else None,
                        "err_std": _std(errs), "n_trials": len(trials),
                        "clean_err": _mean(cleans),                           # lỗi của model bị đánh giá trên ảnh sạch
                        "increase": _mean(incs), "increase_std": _std(incs),  # err - clean_err (điểm %)
                        "err_per_trial": " ".join(f"{v:.2f}" for v in errs),
                    })

    # Độ bền tương đối như bài báo viết ("mixup bền hơn 2.7 lần"): tỉ lệ ĐỘ CHÍNH XÁC mixup / ERM.
    # Kiểm tra với Bảng 3: (100-75.2)/(100-90.7) = 2.67; (100-46.0)/(100-57.0) = 1.26.
    ratios = []
    for e in args.eps:
        for setting in ("white", "black"):
            ce = next(c for c in CASES if c[0] == setting and c[3] == "ERM")
            cm = next(c for c in CASES if c[0] == setting and c[3] == "mixup")
            for a in ATTACKS:
                for met in METRICS:
                    rs = []
                    for ti in range(len(trials)):
                        acc_e = 100 - pct(wrong[(ti, e, a, ce)][met])
                        acc_m = 100 - pct(wrong[(ti, e, a, cm)][met])
                        if acc_e > 0:  # ERM sai 100%: không chia được
                            rs.append(acc_m / acc_e)
                    pe = PAPER_TABLE3[(setting, a, met)] if e == PAPER_EPS else None
                    ratios.append({
                        "eps_255": e, "setting": setting, "attack": a, "metric": met,
                        "acc_ratio_mixup_over_erm": round(statistics.mean(rs), 3) if rs else None,
                        "paper_ratio": round((100 - pe["mixup"]) / (100 - pe["ERM"]), 3) if pe else None,
                        "acc_ratio_std": _std(rs, 3),
                    })

    result = {
        "dataset": args.dataset, "model": args.model, "n_test_images": n, "eps_255": args.eps,
        "ifgsm_iters": args.ifgsm_iters,
        "ifgsm_step_255": args.ifgsm_step if args.ifgsm_step else "eps/iters",
        "trials": trials, "models": infos,
        "clean_err": {k: {met: round(v, 2) for met, v in d.items()} for k, d in clean_pct.items()},
        "table": rows, "robustness_ratio": ratios, "elapsed_s": round(time.time() - t0, 1),
        "env": env_info(), "args": vars(args),
        "deviations_from_paper": [
            f"ImageNet-2012/ResNet-101 -> {args.dataset.upper()}/{args.model} (giới hạn GPU)",
            "ERM-A, ERM-B, mixup lấy từ các run 200 epoch của mục 3.2 (final_model)",
            f"Trung bình qua {len(trials)} trial seed",
            f"Quét ε = {args.eps} (bài báo chỉ dùng ε = 4)",
        ] + ([f"Chỉ dùng {n} ảnh test đầu tiên"] if (args.max_images or args.limit_batches) else []),
    }
    classes = getattr(data.test.dataset, "classes", None)
    return result, examples, classes


# --------------------------------------------------------------------------- #
# Ảnh minh họa trước/sau tấn công và biểu đồ theo ε
# --------------------------------------------------------------------------- #


def collect_examples(prev, model, x, y, args):
    """Lấy vài ảnh ERM-A (trial 0) đoán đúng, sinh ví dụ I-FGSM white-box từ chính ERM-A ở mỗi ε."""
    need = args.examples - (0 if prev is None else prev["x"].size(0))
    with torch.no_grad():
        ok = model(x).argmax(1) == y
    idx = ok.nonzero(as_tuple=True)[0][:need]
    xs, ys = x[idx], y[idx]
    new = {"x": xs.cpu(), "y": ys.cpu(), "adv": {}, "pred": {}}
    for e in args.eps:
        adv = make_attack("I-FGSM", e / 255.0, args)(model, xs, ys)
        with torch.no_grad():
            new["adv"][e] = adv.cpu()
            new["pred"][e] = model(adv).argmax(1).cpu()
    if prev is None:
        return new
    return {"x": torch.cat([prev["x"], new["x"]]), "y": torch.cat([prev["y"], new["y"]]),
            "adv": {e: torch.cat([prev["adv"][e], new["adv"][e]]) for e in args.eps},
            "pred": {e: torch.cat([prev["pred"][e], new["pred"][e]]) for e in args.eps}}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_examples_figure(ex, classes, eps_list, path: Path, title: str) -> bool:
    if ex is None or ex["x"].size(0) == 0:
        return False
    plt = _plt()
    k, cols = ex["x"].size(0), 1 + len(eps_list)
    fig, axes = plt.subplots(k, cols, figsize=(1.9 * cols, 2.15 * k), squeeze=False)
    name = lambda i: classes[int(i)] if classes else str(int(i))
    for r in range(k):
        axes[r, 0].imshow(ex["x"][r].permute(1, 2, 0).numpy(), interpolation="nearest")
        axes[r, 0].set_title(f"Gốc: {name(ex['y'][r])}", fontsize=8)
        for j, e in enumerate(eps_list, start=1):
            p = ex["pred"][e][r]
            ok = int(p) == int(ex["y"][r])
            axes[r, j].imshow(ex["adv"][e][r].permute(1, 2, 0).numpy(), interpolation="nearest")
            axes[r, j].set_title(f"ε={e:g}: {name(p)}", fontsize=8, color="#008a17" if ok else "#dc3c3d")
    for a in axes.flat:
        a.axis("off")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def save_eps_curve(result: dict, metric: str, path: Path) -> bool:
    """Lưới 2x2 (white/black × FGSM/I-FGSM): lỗi theo ε của ERM và mixup (± độ lệch chuẩn qua trial),
    đường chấm = lỗi trên ảnh sạch của model bị đánh giá, hình thoi = số của bài báo (ε = 4)."""
    eps = sorted(result["eps_255"])
    if len(eps) < 2:
        return False
    plt = _plt()
    from matplotlib.lines import Line2D

    titles = {"white": "White-box: ERM-A tự tấn công, mixup tự tấn công",
              "black": "Black-box: ví dụ từ ERM-A, đánh giá ERM-B và mixup"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True, sharey=True)
    for i, setting in enumerate(("white", "black")):
        for j, a in enumerate(ATTACKS):
            ax = axes[i, j]
            for label in ("ERM", "mixup"):
                rs = sorted((r for r in result["table"] if (r["setting"], r["attack"], r["metric"], r["method"])
                             == (setting, a, metric, label)), key=lambda r: r["eps_255"])
                sd = [r["err_std"] or 0 for r in rs]
                col = COLORS[label]
                ax.errorbar([r["eps_255"] for r in rs], [r["err"] for r in rs], yerr=sd if any(sd) else None,
                            color=col, lw=2, marker="o", ms=6, capsize=3)
                ax.axhline(rs[0]["clean_err"], color=col, lw=1.2, ls=":")
                pp = [r for r in rs if r["paper_err"] is not None]
                if pp:
                    ax.plot([r["eps_255"] for r in pp], [r["paper_err"] for r in pp], marker="D", ms=7,
                            ls="none", mfc="white", mec=col, mew=1.5)
            ax.set_title(f"{titles[setting]}\n{a}", fontsize=9)
            ax.set_xscale("log", base=2)
            ax.set_xticks(eps)
            ax.set_xticklabels([f"{e:g}" for e in eps])
            ax.minorticks_off()
            ax.set_ylim(0, 100)
            ax.grid(True, color="#e5e5e5", lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 1:
                ax.set_xlabel("ε (trên thang 0-255)")
            if j == 0:
                ax.set_ylabel(f"Lỗi {metric} (%)")
    handles = [Line2D([], [], color=COLORS["ERM"], lw=2, marker="o", label="ERM"),
               Line2D([], [], color=COLORS["mixup"], lw=2, marker="o", label="mixup"),
               Line2D([], [], color="#666666", lw=1.2, ls=":", label="lỗi trên ảnh sạch"),
               Line2D([], [], color="#666666", marker="D", ls="none", mfc="white", label="bài báo (ImageNet, ε=4)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.955))
    n_tr = len(result["trials"])
    fig.suptitle(f"{result['dataset']}/{result['model']}: lỗi {metric} theo ε, {result['n_test_images']} ảnh test, "
                 f"{n_tr} trial" + (" (thanh = ±1 độ lệch chuẩn)" if n_tr > 1 else ""), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Lưu và in
# --------------------------------------------------------------------------- #


def save(result: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, rows in (("table3.csv", result["table"]), ("robustness_ratio.csv", result["robustness_ratio"])):
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def print_table(result: dict):
    sd = lambda v: f"±{v:<5.2f}" if v is not None else "      "
    print(f"\n{result['dataset']}/{result['model']} | {result['n_test_images']} ảnh | {len(result['trials'])} trial")
    print(f"Lỗi trên ảnh sạch (%): {result['clean_err']}")
    for e in result["eps_255"]:
        print(f"\n===== ε = {e:g}/255 =====")
        print(f"{'Thiết lập':<7} {'Tấn công':<7} {'Độ đo':<5} {'ERM':>13} {'mixup':>13} | "
              f"{'ERM tăng':>8} {'mixup tăng':>10} | {'paper ERM':>9} {'paper mixup':>11}")
        for setting in ("white", "black"):
            for a in ATTACKS:
                for k in METRICS:
                    pick = {r["method"]: r for r in result["table"]
                            if (r["eps_255"], r["setting"], r["attack"], r["metric"]) == (e, setting, a, k)}
                    E, M = pick["ERM"], pick["mixup"]
                    paper = (f"{E['paper_err']:>9.1f} {M['paper_err']:>11.1f}" if E["paper_err"] is not None
                             else f"{'':>9} {'':>11}")
                    print(f"{setting:<7} {a:<7} {k:<5} {E['err']:>7.2f}{sd(E['err_std'])} "
                          f"{M['err']:>7.2f}{sd(M['err_std'])} | {E['increase']:>+8.2f} {M['increase']:>+10.2f} | {paper}")
    print("\nTỉ lệ độ chính xác mixup/ERM (>1 nghĩa là mixup bền hơn):")
    for r in result["robustness_ratio"]:
        ours = "n/a (ERM sai 100%)" if r["acc_ratio_mixup_over_erm"] is None else f"{r['acc_ratio_mixup_over_erm']:.3f}"
        if r["acc_ratio_std"] is not None:
            ours += f" ±{r['acc_ratio_std']:.3f}"
        paper = f" (paper {r['paper_ratio']:.3f})" if r["paper_ratio"] is not None else ""
        print(f"  ε={r['eps_255']:<3g} {r['setting']:<5} {r['attack']:<7} {r['metric']}: {ours}{paper}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar100")
    p.add_argument("--model", default="preact_resnet18", help="preact_resnet18 / wideresnet28_10 / densenet_bc190")
    p.add_argument("--runs-root", nargs="*", default=["results"],
                   help="thư mục để tìm model theo config.json (vd results hoặc /kaggle/input)")
    p.add_argument("--erm-a", help="đường dẫn trực tiếp tới final_model của ERM-A (bỏ qua tìm kiếm, 1 trial)")
    p.add_argument("--erm-b")
    p.add_argument("--mixup")
    p.add_argument("--erm-a-seed", type=int, default=None, help="chọn seed cụ thể (1 trial) thay vì tự lập trial")
    p.add_argument("--erm-b-seed", type=int, default=None)
    p.add_argument("--mixup-seed", type=int, default=None)
    p.add_argument("--mixup-alpha", type=float, default=1.0)
    p.add_argument("--max-trials", type=int, default=3, help="số trial seed tối đa để lấy trung bình")
    p.add_argument("--eps", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0],
                   help="một hoặc nhiều ε trên thang 0-255 (bài báo: 4)")
    p.add_argument("--ifgsm-iters", type=int, default=10)
    p.add_argument("--ifgsm-step", type=float, default=None, help="bước I-FGSM trên thang 0-255; mặc định ε/iters")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--max-images", type=int, default=0, help=">0: chỉ dùng N ảnh test đầu (tiết kiệm GPU)")
    p.add_argument("--examples", type=int, default=4, help="số ảnh minh họa trước/sau tấn công (0 = tắt)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--out-dir", default=None, help="mặc định results/exp35_<dataset>/<model>")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--limit-batches", type=int, default=0, help=">0: chỉ chạy thử vài batch")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.eps = sorted(set(args.eps))
    result, examples, classes = run(args)
    out_dir = Path(args.out_dir or f"results/exp35_{args.dataset}/{args.model}")
    if args.limit_batches:
        out_dir = out_dir.with_name(out_dir.name + "_smoke")
    save(result, out_dir)
    saved = ["results.json", "table3.csv", "robustness_ratio.csv"]
    try:
        for met in METRICS:
            if save_eps_curve(result, met, out_dir / f"eps_curve_{met}.png"):
                saved.append(f"eps_curve_{met}.png")
        title = (f"{args.dataset}/{args.model}: I-FGSM white-box trên ERM-A ({result['trials'][0]['ERM-A']}); "
                 f"nhãn = dự đoán của ERM-A (xanh: đúng, đỏ: sai)")
        if save_examples_figure(examples, classes, args.eps, out_dir / "examples.png", title):
            saved.append("examples.png")
    except ImportError as e:  # thiếu matplotlib: vẫn giữ bảng số
        print(f"[warn] Không vẽ được hình ({e}); cài matplotlib theo requirements.txt.")
    print_table(result)
    print(f"\nĐã lưu trong {out_dir}: {', '.join(saved)}")
    return result


if __name__ == "__main__":
    main()
