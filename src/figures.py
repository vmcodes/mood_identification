"""Day 10: per-class change heatmap, pair confusions, Pareto plots, shift-gap bar chart, pipeline diagram.
Needs results/master_results.csv (analysis.py master) and results/shift_analysis.csv (analysis.py shift).
Usage: python src/figures.py [heatmap|confusion|pareto|gap|pipeline]   (no argument = all)
"""
import sys

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis import CLASSES, variant_dirs
from data import ROOT

FIG = ROOT / "results" / "figures"
REF = {"resnet18": "resnet18_base", "mbv2": "mbv2_base", "mini_xception": "mini_xception_base"}
SHORT = {"resnet18_p30uniform_kd": "p30 KD", "resnet18_p50skip_kd": "p50 skip KD", "resnet18_p50uniform_kd": "p50 KD", "resnet18_p50uniform_ce": "p50 CE",
         "resnet18_p70uniform_kd": "p70 KD", "resnet18_p70uniform_ce": "p70 CE", "resnet18_p50uniform-random_kd": "p50 random KD",
         "resnet18_p50uniform_scratch_kd": "p50 scratch KD", "resnet18_p30uniform_ce": "p30 CE", "resnet18_p50skip_ce": "p50 skip CE",
         "resnet18_base": "ResNet-18", "mbv2_base": "MobileNetV2", "mbv2_kd_T4_a0.7": "MobileNetV2 KD",
         "mini_xception_base": "Mini-Xception", "mini_xception_kd_T2_a0.3": "Mini-Xception KD"}
VAR = {"fp32": "", "int8_pc": " +INT8", "int8_pt": " +INT8 per-tensor"}
label = lambda c, v: SHORT.get(c, c) + VAR[v]


def master():
    return pd.read_csv(ROOT / "results" / "master_results.csv")


def heatmap():
    df = master().set_index(["config", "variant"])
    rows = [("resnet18_base", "int8_pc"), ("resnet18_p30uniform_kd", "fp32"), ("resnet18_p50uniform_kd", "fp32"), ("resnet18_p50skip_kd", "fp32"),
            ("resnet18_p70uniform_kd", "fp32"), ("resnet18_p70uniform_ce", "fp32"), ("resnet18_p50uniform-random_kd", "fp32"),
            ("resnet18_p50uniform_scratch_kd", "fp32"), ("resnet18_p50skip_kd", "int8_pc"),
            ("mbv2_kd_T4_a0.7", "fp32"), ("mbv2_base", "int8_pc"), ("mbv2_kd_T4_a0.7", "int8_pc"), ("mbv2_base", "int8_pt"), ("mbv2_kd_T4_a0.7", "int8_pt"),
            ("mini_xception_kd_T2_a0.3", "fp32"), ("mini_xception_base", "int8_pc"), ("mini_xception_kd_T2_a0.3", "int8_pc")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    out = []
    for ax, tag, title in zip(axes, ["ferplus", "rafdb"], ["FER+ test", "RAF-DB test (unseen)"]):
        M = []
        for c, v in rows:
            fam = df.loc[(c, v), "model"]
            ref = df.loc[(REF[fam], "fp32")]
            M.append([df.loc[(c, v), f"recall_{tag}_{k}"] - ref[f"recall_{tag}_{k}"] for k in CLASSES])
        M = np.array(M); out.append(pd.DataFrame(M, index=[label(*r) for r in rows], columns=CLASSES).assign(split=tag))
        im = ax.imshow(M, cmap="RdBu", vmin=-0.2, vmax=0.2, aspect="auto")
        ax.set_xticks(range(7)); ax.set_xticklabels(CLASSES, rotation=30); ax.set_yticks(range(len(rows))); ax.set_yticklabels([label(*r) for r in rows])
        for i in range(M.shape[0]):
            for j in range(7):
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"{title}", fontsize=10)
    fig.suptitle("Per-class recall change vs the family's FP32 baseline", y=0.94)
    fig.colorbar(im, ax=axes, shrink=0.6, label="recall change"); fig.savefig(FIG / "per_class_change_heatmap.png", dpi=90, bbox_inches="tight")
    pd.concat(out).to_csv(ROOT / "results" / "per_class_change.csv")
    print("saved figures/per_class_change_heatmap.png, results/per_class_change.csv")


def conf_rates(config, variant, split):
    """Row-normalised confusion matrix pooled over the 3 seeds."""
    C = np.zeros((7, 7))
    for c, v, s, mdir, run in variant_dirs():
        if (c, v) == (config, variant):
            y = np.load(run / f"labels_{split}.npy"); p = np.load(mdir / f"logits_{split}.npy").argmax(1)
            np.add.at(C, (y, p), 1)
    return C / np.maximum(C.sum(1, keepdims=True), 1)


def confusion():
    pairs = [("sad", "fear"), ("fear", "sad"), ("angry", "disgust"), ("disgust", "angry"), ("surprise", "fear"), ("fear", "surprise"), ("sad", "neutral"), ("angry", "neutral")]
    idx = {k: i for i, k in enumerate(CLASSES)}
    items = [("resnet18_base", "fp32"), ("resnet18_p50skip_kd", "int8_pc"), ("resnet18_p70uniform_kd", "fp32"), ("mbv2_base", "fp32"), ("mbv2_kd_T4_a0.7", "int8_pc"),
             ("mbv2_base", "int8_pt"), ("mini_xception_base", "fp32"), ("mini_xception_kd_T2_a0.3", "int8_pc")]
    rows = []
    for split in ("test_ferplus", "test_rafdb"):
        for c, v in items:
            C = conf_rates(c, v, split)
            rows.append(dict(split=split, model=label(c, v), **{f"{a}->{b}": C[idx[a], idx[b]] for a, b in pairs}))
    df = pd.DataFrame(rows); df.to_csv(ROOT / "results" / "pair_confusions.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))


def pareto_front(x, y):
    """Indices not dominated: nothing is both cheaper (smaller x) and at least as accurate (larger y)."""
    return [i for i in range(len(x)) if not any((x[j] <= x[i] and y[j] >= y[i]) and (x[j] < x[i] or y[j] > y[i]) for j in range(len(x)))]


def pareto():
    df = master()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    spec = [("size_mb", "ferplus_acc", "model size (MB, ONNX)", "FER+ test accuracy"), ("latency_ms", "ferplus_acc", "CPU latency (ms, batch 1, 1 thread)", "FER+ test accuracy"),
            ("latency_ms", "rafdb_acc", "CPU latency (ms, batch 1, 1 thread)", "RAF-DB accuracy (unseen dataset)")]
    marks = {"mbv2": "s", "resnet18": "o", "mini_xception": "^"}; cols = {"fp32": "tab:blue", "int8_pc": "tab:red", "int8_pt": "tab:orange"}
    for ax, (xc, yc, xl, yl) in zip(axes, spec):
        x, y = df[xc].values, df[yc].values
        for _, r in df.iterrows():
            ax.errorbar(r[xc], r[yc], yerr=r[yc + "_std"], fmt=marks[r.model], color=cols[r.variant], ms=6, alpha=0.8, capsize=0, elinewidth=0.8)
        fr = sorted(pareto_front(x, y), key=lambda i: x[i])
        ax.plot(x[fr], y[fr], "k-", lw=1, alpha=0.6, label="Pareto frontier")
        for i in fr:
            ax.annotate(label(df.config[i], df.variant[i]), (x[i], y[i]), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log"); ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xticks([0.1, 0.3, 0.5, 1, 2, 4, 10, 30] if xc == "size_mb" else [0.3, 0.5, 1, 2, 4]); ax.set_xlim(x.min() * 0.8, x.max() * 1.25); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=0.3)
    h = [plt.Line2D([], [], marker=m, ls="", color="gray", label=k) for k, m in [("MobileNetV2", "s"), ("ResNet-18 family", "o"), ("Mini-Xception", "^")]]
    h += [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in [("FP32", "tab:blue"), ("INT8 per-channel", "tab:red"), ("INT8 per-tensor", "tab:orange")]]
    axes[0].legend(handles=h + [plt.Line2D([], [], color="k", label="Pareto frontier")], fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "pareto.png", dpi=90)
    for xc, yc in [("size_mb", "ferplus_acc"), ("latency_ms", "ferplus_acc"), ("latency_ms", "rafdb_acc")]:
        fr = sorted(pareto_front(df[xc].values, df[yc].values), key=lambda i: df[xc][i])
        print(f"Pareto {yc} vs {xc}:", "; ".join(f"{label(df.config[i], df.variant[i])} ({df[xc][i]:.2f}, {df[yc][i]:.3f})" for i in fr))
    print("saved figures/pareto.png")


def gap():
    df = master().set_index(["config", "variant"])
    sa = pd.read_csv(ROOT / "results" / "shift_analysis.csv")
    keys = [("resnet18_base", "fp32"), ("resnet18_p30uniform_kd", "fp32"), ("resnet18_p50skip_kd", "fp32"), ("resnet18_p50uniform_kd", "fp32"), ("resnet18_p70uniform_kd", "fp32"),
            ("resnet18_p50skip_kd", "int8_pc"), ("resnet18_p50uniform_scratch_kd", "fp32"), ("mbv2_base", "fp32"), ("mbv2_kd_T4_a0.7", "fp32"), ("mbv2_kd_T4_a0.7", "int8_pc"),
            ("mbv2_base", "int8_pc"), ("mbv2_base", "int8_pt"), ("mbv2_kd_T4_a0.7", "int8_pt"), ("mini_xception_base", "fp32"), ("mini_xception_kd_T2_a0.3", "fp32"), ("mini_xception_kd_T2_a0.3", "int8_pc")]
    fig, ax = plt.subplots(figsize=(10, 5))
    g = [df.loc[k, "shift_gap"] * 100 for k in keys]; e = [df.loc[k, "shift_gap_std"] * 100 for k in keys]
    sig = [bool(((sa.config == c) & (sa.variant == v) & sa.gap_excludes_0).any()) for c, v in keys]
    ax.bar(range(len(keys)), g, yerr=e, capsize=3, color=["tab:blue" if k[0] == REF.get(df.loc[k, "model"]) and k[1] == "fp32" else ("tab:red" if s else "tab:gray") for k, s in zip(keys, sig)])
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([label(*k) for k in keys], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("shift gap (points): FER+ acc − RAF-DB acc"); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Shift gap, mean ± std over 3 seeds\nblue = family baseline, red = change vs baseline excludes 0 (95% bootstrap CI), gray = not distinguishable", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "shift_gap_per_method.png", dpi=90)
    print("saved figures/shift_gap_per_method.png")


def pipeline():
    fig, ax = plt.subplots(figsize=(12, 5)); ax.axis("off")
    boxes = {"ResNet-18\n(ImageNet init,\nFER+ train)": (0.02, 0.5), "ℓ1 filter pruning\n30 / 50 / 70%\n+ fine-tune (CE or KD)": (0.27, 0.78), "Knowledge\ndistillation\n(T, α)": (0.27, 0.30),
             "ONNX FP32": (0.52, 0.5), "INT8 PTQ\n(QDQ, per-channel /\nper-tensor)": (0.74, 0.5), "Evaluate: FER+ test,\nRAF-DB (zero-shot),\nper-class, ECE, latency": (0.74, 0.12)}
    for t, (x, y) in boxes.items():
        ax.text(x, y, t, ha="left", va="center", fontsize=9, bbox=dict(boxstyle="round", fc="#e8eef7", ec="k"), transform=ax.transAxes)
    arrows = [((0.15, 0.55), (0.27, 0.74)), ((0.15, 0.45), (0.27, 0.34)), ((0.43, 0.74), (0.52, 0.56)), ((0.4, 0.34), (0.52, 0.44)), ((0.62, 0.5), (0.74, 0.5)), ((0.8, 0.4), (0.8, 0.26))]
    for a, b in arrows:
        ax.annotate("", xy=b, xytext=a, xycoords="axes fraction", arrowprops=dict(arrowstyle="->"))
    ax.text(0.02, -0.02, "Students for distillation: MobileNetV2, Mini-Xception (teacher = ResNet-18).\nPipelines: A = ResNet-18→prune→KD-FT→INT8, B = MobileNetV2←KD→INT8, C = Mini-Xception←KD→INT8.",
            fontsize=8, transform=ax.transAxes)
    fig.savefig(FIG / "pipeline_diagram.png", dpi=90, bbox_inches="tight")
    print("saved figures/pipeline_diagram.png")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["heatmap", "confusion", "pareto", "gap", "pipeline"]
    for t in todo:
        {"heatmap": heatmap, "confusion": confusion, "pareto": pareto, "gap": gap, "pipeline": pipeline}[t]()
