"""Day 9, Block B: reliability diagrams on RAF-DB and temperature scaling.

Temperature scaling (Guo et al. 2017): one scalar T fitted on FER+ VALIDATION logits (minimise NLL), then applied to every split.
Usage: python src/calibration.py  ->  results/temperature_scaling.csv, results/figures/reliability_rafdb.png
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax

from analysis import variant_dirs
from data import ROOT
from evaluate import ece

SHOW = {"ResNet-18": [("resnet18_base", "fp32", "baseline"), ("resnet18_p50skip_kd", "int8_pc", "prune 50% + KD-FT + INT8")],
        "MobileNetV2": [("mbv2_base", "fp32", "baseline"), ("mbv2_kd_T4_a0.7", "int8_pc", "KD + INT8")],
        "Mini-Xception": [("mini_xception_base", "fp32", "baseline"), ("mini_xception_kd_T2_a0.3", "int8_pc", "KD + INT8")]}


def load(mdir, run, split):
    return np.load(mdir / f"logits_{split}.npy"), np.load(run / f"labels_{split}.npy")


def fit_T(logits, labels):
    nll = lambda T: -log_softmax(logits / T, axis=1)[np.arange(len(labels)), labels].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def reliability(logits, labels, bins=10):
    p = softmax(logits, 1); conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1); acc, cf, cnt = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        cnt.append(m.sum()); acc.append((pred[m] == labels[m]).mean() if m.any() else np.nan); cf.append(conf[m].mean() if m.any() else np.nan)
    return np.array(cf), np.array(acc), np.array(cnt)


def main():
    V = variant_dirs()
    rows = []
    for c, v, s, mdir, run in V:
        lv, yv = load(mdir, run, "val"); T = fit_T(lv, yv)
        r = dict(config=c, variant=v, seed=s, T=T)
        for sp in ("test_ferplus", "test_rafdb"):
            l, y = load(mdir, run, sp)
            r[f"ece_{sp}"] = ece(softmax(l, 1), y); r[f"ece_{sp}_ts"] = ece(softmax(l / T, 1), y)
            r[f"acc_{sp}"] = (l.argmax(1) == y).mean()           # unchanged by T
        rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(ROOT / "results" / "temperature_scaling_runs.csv", index=False)
    t = df.groupby(["config", "variant"], sort=False)[["T", "ece_test_ferplus", "ece_test_ferplus_ts", "ece_test_rafdb", "ece_test_rafdb_ts"]].mean()
    t.to_csv(ROOT / "results" / "temperature_scaling.csv")
    pd.set_option("display.width", 200)
    print(t.round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, (title, items) in zip(axes, SHOW.items()):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
        for (cfg, var, label), col in zip(items, ["tab:blue", "tab:red"]):
            L, Y = [], []
            for c, v, s, mdir, run in V:
                if (c, v) == (cfg, var):
                    l, y = load(mdir, run, "test_rafdb"); L.append(l); Y.append(y)
            L, Y = np.concatenate(L), np.concatenate(Y)
            cf, ac, n = reliability(L, Y)
            ax.plot(cf, ac, "o-", color=col, label=f"{label} (ECE {ece(softmax(L, 1), Y):.3f})")
        ax.set_title(f"{title}: RAF-DB (3 seeds pooled)"); ax.set_xlabel("confidence"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy")
    fig.tight_layout(); fig.savefig(ROOT / "results/figures/reliability_rafdb.png", dpi=90)
    print("saved results/temperature_scaling.csv, figures/reliability_rafdb.png")


if __name__ == "__main__":
    main()
