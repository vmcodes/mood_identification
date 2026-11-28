"""Extra 2: does the INT8 loss under dataset shift come from smaller decision margins on the unseen data?

For each INT8 model and each test set: margin = top-1 minus top-2 logit of the FP32 model (ONNX Runtime FP32), flip = INT8 prediction differs from FP32.
Hypothesis (report, Discussion): unseen images lie closer to decision boundaries, so rounding noise flips more of them.
Test: (a) are margins smaller on RAF-DB? (b) FER+ flip rate per margin bin, applied to RAF-DB's margin distribution, predicts RAF-DB's flip rate?
If the prediction matches the observed rate, margin alone explains the larger RAF-DB damage; if the observed rate is higher, something else also differs.
Usage: python src/margin_analysis.py -> results/margin_analysis.csv, results/margin_bins.csv, results/figures/margin_flip.png
"""
import numpy as np
import pandas as pd

from analysis import variant_dirs
from data import ROOT

EDGES = np.array([0, 0.25, 0.5, 1, 2, 4, 8, np.inf])
CONFIGS = [("mbv2_base", "int8_pt"), ("mbv2_base", "int8_pc"), ("mbv2_kd_T4_a0.7", "int8_pt"), ("mbv2_kd_T4_a0.7", "int8_pc"),
           ("resnet18_base", "int8_pc"), ("resnet18_p50skip_kd", "int8_pc"), ("mini_xception_base", "int8_pc"), ("mini_xception_kd_T2_a0.3", "int8_pc")]


def margin(l):
    s = np.sort(l, axis=1)
    return s[:, -1] - s[:, -2]


def collect(config, variant):
    """Pooled over seeds: dict split -> (margin_fp32, flip, correct_fp32, correct_int8)."""
    out = {"test_ferplus": [[], [], [], []], "test_rafdb": [[], [], [], []]}
    for c, v, s, mdir, run in variant_dirs():
        if (c, v) != (config, variant):
            continue
        for sp in out:
            f = np.load(run / "ort_fp32" / f"logits_{sp}.npy"); q = np.load(mdir / f"logits_{sp}.npy"); y = np.load(run / f"labels_{sp}.npy")
            for lst, a in zip(out[sp], (margin(f), f.argmax(1) != q.argmax(1), f.argmax(1) == y, q.argmax(1) == y)):
                lst.append(a)
    return {sp: tuple(np.concatenate(x) for x in v) for sp, v in out.items()}


def main():
    rows, bins = [], []
    for cfg, var in CONFIGS:
        d = collect(cfg, var)
        mf, ff, cf0, cf1 = d["test_ferplus"]; mr, fr, cr0, cr1 = d["test_rafdb"]
        bf, br = np.digitize(mf, EDGES) - 1, np.digitize(mr, EDGES) - 1
        rate_f = np.array([ff[bf == b].mean() if (bf == b).any() else np.nan for b in range(len(EDGES) - 1)])
        rate_r = np.array([fr[br == b].mean() if (br == b).any() else np.nan for b in range(len(EDGES) - 1)])
        share_f = np.array([(bf == b).mean() for b in range(len(EDGES) - 1)]); share_r = np.array([(br == b).mean() for b in range(len(EDGES) - 1)])
        for b in range(len(EDGES) - 1):
            bins.append(dict(config=cfg, variant=var, bin=f"{EDGES[b]:g}-{EDGES[b + 1]:g}", share_ferplus=share_f[b], share_rafdb=share_r[b], flip_ferplus=rate_f[b], flip_rafdb=rate_r[b]))
        pred_r = np.nansum(rate_f * share_r)                     # RAF-DB flip rate if flips depended on the margin bin only, as on FER+
        extra = fr.mean() - ff.mean()                            # how much more often INT8 changes a prediction on RAF-DB than on FER+
        rows.append(dict(config=cfg, variant=var, extra_flip_rafdb=extra, share_of_extra_flips_explained_by_margin=(pred_r - ff.mean()) / extra,
                         harmful_share_of_flips_ferplus=(cf0 & ~cf1).sum() / max(ff.sum(), 1), harmful_share_of_flips_rafdb=(cr0 & ~cr1).sum() / max(fr.sum(), 1),
                         corrective_share_of_flips_ferplus=(~cf0 & cf1).sum() / max(ff.sum(), 1), corrective_share_of_flips_rafdb=(~cr0 & cr1).sum() / max(fr.sum(), 1),
                         median_margin_ferplus=np.median(mf), median_margin_rafdb=np.median(mr),
                         share_margin_lt1_ferplus=(mf < 1).mean(), share_margin_lt1_rafdb=(mr < 1).mean(),
                         flip_ferplus=ff.mean(), flip_rafdb=fr.mean(), flip_rafdb_predicted_from_ferplus_curve=pred_r,
                         acc_drop_ferplus=cf1.mean() - cf0.mean(), acc_drop_rafdb=cr1.mean() - cr0.mean(),
                         right_to_wrong_rafdb=(cr0 & ~cr1).mean(), wrong_to_right_rafdb=(~cr0 & cr1).mean(),
                         right_to_wrong_ferplus=(cf0 & ~cf1).mean(), wrong_to_right_ferplus=(~cf0 & cf1).mean()))
    df = pd.DataFrame(rows); db = pd.DataFrame(bins)
    df.to_csv(ROOT / "results" / "margin_analysis.csv", index=False); db.to_csv(ROOT / "results" / "margin_bins.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df.round(4).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (cfg, var) in zip(axes, [("mbv2_base", "int8_pt"), ("mbv2_base", "int8_pc"), ("resnet18_base", "int8_pc")]):
        d = db[(db.config == cfg) & (db.variant == var)]
        x = np.arange(len(d))
        ax.plot(x, d.flip_ferplus * 100, "o-", label="FER+ test"); ax.plot(x, d.flip_rafdb * 100, "s-", label="RAF-DB test")
        ax.set_xticks(x); ax.set_xticklabels(d.bin, rotation=30); ax.set_xlabel("FP32 logit margin (top-1 minus top-2)"); ax.set_title(f"{cfg} → {var}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("predictions changed by INT8 (%)"); axes[0].legend()
    fig.tight_layout(); fig.savefig(ROOT / "results/figures/margin_flip.png", dpi=90)
    print("saved results/margin_analysis.csv, margin_bins.csv, figures/margin_flip.png")


if __name__ == "__main__":
    main()
