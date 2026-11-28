"""Extra 5: reverse direction (train on RAF-DB, test on RAF-DB test and zero-shot on FER+ PrivateTest).

Same definitions as the forward study, with the roles swapped: 'in-dataset' = RAF-DB test, 'unseen' = FER+ test,
gap = in-dataset accuracy - unseen accuracy. Compression effect = change of the gap relative to the family's FP32 baseline,
with a paired bootstrap (1,000 resamples, in-dataset and unseen test images resampled independently, models averaged over 3 seeds).
Usage: python src/reverse_analysis.py ->
  results/reverse_runs.csv, reverse_table.csv, reverse_shift.csv, reverse_vs_forward.csv, figures/reverse_vs_forward.png
"""
import json

import numpy as np
import pandas as pd

from data import ROOT, CLASSES

R = ROOT / "results"
FAMILY = {"rev_resnet18": "rev_resnet18_base", "rev_mbv2": "rev_mbv2_base", "rev_mini_xception": "rev_mini_xception_base"}
TO_FORWARD = {"rev_mbv2_kd_T4_a0.7": "mbv2_kd_T4_a0.7", "rev_mini_xception_kd_T2_a0.3": "mini_xception_kd_T2_a0.3",
              "rev_resnet18_p50skip_kd": "resnet18_p50skip_kd", "rev_resnet18_p50uniform_kd": "resnet18_p50uniform_kd"}


def variants():
    """(config, variant, seed, metrics_dir, run_dir) for every rev_ configuration with 3 seeds."""
    out, cfgs = [], {}
    for p in sorted((ROOT / "runs").glob("rev_*/metrics.json")):
        cfgs.setdefault(p.parent.name.rsplit("_s", 1)[0], []).append(p.parent)
    for c, rs in cfgs.items():
        if len(rs) < 3:
            continue
        for r in rs:
            s = int(r.name[-1])
            out.append((c, "fp32", s, r, r))
            for gran in ("pc", "pt"):
                d = r / f"int8_{gran}_minmax_n300_c{s}"
                if (d / "metrics.json").exists():
                    out.append((c, f"int8_{gran}", s, d, r))
    return out


def row(c, v, s, mdir, run):
    cfg = json.loads((run / "config.json").read_text()); prof = cfg.get("profile", {})
    met = json.loads((mdir / "metrics.json").read_text())
    size = prof.get("onnx_size_mb", np.nan)
    if v != "fp32":
        size = json.loads((mdir / "quant.json").read_text())["size_mb_int8"]
    r = dict(config=c, variant=v, seed=s, model=cfg["model"], params=prof.get("params", np.nan), size_mb=size)
    for sp, tag in [("val", "val"), ("test_rafdb", "in"), ("test_ferplus", "unseen")]:
        r[f"{tag}_acc"] = met[sp]["full"]["accuracy"]; r[f"{tag}_f1"] = met[sp]["full"]["macro_f1"]; r[f"{tag}_ece"] = met[sp]["full"]["ece"]
        if tag != "val":
            for k, x in zip(CLASSES, met[sp]["full"]["per_class_recall"]):
                r[f"recall_{tag}_{k}"] = np.nan if x is None else x
    r["gap"] = r["in_acc"] - r["unseen_acc"]
    return r


def correct(config, variant, split):
    rows = []
    for c, v, s, mdir, run in V:
        if (c, v) == (config, variant):
            rows.append(np.load(mdir / f"logits_{split}.npy").argmax(1) == np.load(run / f"labels_{split}.npy"))
    return np.array(rows)


def main(B=1000, seed=0):
    global V
    V = variants()
    df = pd.DataFrame([row(*v) for v in V]); df.to_csv(R / "reverse_runs.csv", index=False)
    num = [c for c in df.columns if c not in ("config", "variant", "seed", "model")]
    g = df.groupby(["model", "config", "variant"], sort=False)
    out = pd.concat([g.size().rename("n_seeds"), g[num].mean(), g[num].std(ddof=1).add_suffix("_std")], axis=1).reset_index()
    out.to_csv(R / "reverse_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print((out[["config", "variant", "n_seeds", "size_mb", "val_acc", "in_acc", "unseen_acc", "gap", "in_ece", "unseen_ece"]]).round(4).to_string(index=False))

    rng = np.random.default_rng(seed)
    ni, nu = correct("rev_resnet18_base", "fp32", "test_rafdb").shape[1], correct("rev_resnet18_base", "fp32", "test_ferplus").shape[1]
    idx_i, idx_u = rng.integers(0, ni, (B, ni)), rng.integers(0, nu, (B, nu))
    cache = {}

    def boot(c, v):
        if (c, v) not in cache:
            ci, cu = correct(c, v, "test_rafdb").mean(0), correct(c, v, "test_ferplus").mean(0)
            cache[(c, v)] = (ci[idx_i].mean(1), cu[idx_u].mean(1))
        return cache[(c, v)]

    rows = []
    for _, r in out.iterrows():
        ref = next(f for k, f in FAMILY.items() if r.config.startswith(k))
        if (r.config, r.variant) == (ref, "fp32"):
            continue
        (i1, u1), (i0, u0) = boot(r.config, r.variant), boot(ref, "fp32")
        d = dict(config=r.config, variant=r.variant, reference=ref)
        for k, x in {"in": i1 - i0, "unseen": u1 - u0, "gap": (i1 - u1) - (i0 - u0)}.items():
            lo, hi = np.percentile(x, [2.5, 97.5])
            d[f"d_{k}"] = x.mean() * 100; d[f"{k}_ci_lo"] = lo * 100; d[f"{k}_ci_hi"] = hi * 100; d[f"{k}_excludes_0"] = bool(lo > 0 or hi < 0)
        ci1, cu1, ci0, cu0 = (correct(r.config, r.variant, "test_rafdb").mean(1), correct(r.config, r.variant, "test_ferplus").mean(1),
                              correct(ref, "fp32", "test_rafdb").mean(1), correct(ref, "fp32", "test_ferplus").mean(1))
        pg = (ci1 - cu1) - (ci0 - cu0)
        d["seed_gap_diff_mean"] = pg.mean() * 100; d["seed_gap_diff_std"] = pg.std(ddof=1) * 100; d["gap_gt_2seed_std"] = bool(abs(pg.mean()) > 2 * pg.std(ddof=1))
        rows.append(d)
    sh = pd.DataFrame(rows); sh.to_csv(R / "reverse_shift.csv", index=False)
    print(sh[["config", "variant", "d_in", "d_unseen", "d_gap", "gap_ci_lo", "gap_ci_hi", "gap_excludes_0", "gap_gt_2seed_std"]].round(2).to_string(index=False))

    # forward vs reverse: the same technique, both directions
    fw = pd.read_csv(R / "shift_analysis.csv").set_index(["config", "variant"])
    cmp = []
    pairs = [(rc, var, fc) for rc, fc in TO_FORWARD.items() for var in ("fp32", "int8_pc")]
    pairs += [("rev_mbv2_base", "int8_pt", "mbv2_base"), ("rev_mbv2_base", "int8_pc", "mbv2_base"), ("rev_resnet18_base", "int8_pc", "resnet18_base"),
              ("rev_mini_xception_base", "int8_pc", "mini_xception_base")]
    for rc, var, fc in pairs:
        s = sh[(sh.config == rc) & (sh.variant == var)]
        if s.empty or (fc, var) not in fw.index:
            continue
        f, s = fw.loc[(fc, var)], s.iloc[0]
        # RAF-DB is the unseen set going forward and the same-dataset set in reverse; FER+ the other way round
        cmp.append(dict(technique=f"{fc} {var}", config=fc, variant=var,
                        fwd_d_rafdb=f.d_rafdb, rev_d_rafdb=s.d_in, fwd_d_ferplus=f.d_ferplus, rev_d_ferplus=s.d_unseen,
                        fwd_d_gap=f.d_gap, fwd_lo=f.gap_ci_lo, fwd_hi=f.gap_ci_hi, fwd_excl0=f.gap_excludes_0,
                        rev_d_gap=s.d_gap, rev_lo=s.gap_ci_lo, rev_hi=s.gap_ci_hi, rev_excl0=s.gap_excludes_0))
    cm = pd.DataFrame(cmp); cm.to_csv(R / "reverse_vs_forward.csv", index=False)
    print(cm.round(2).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(cm) + 1.5))
    y = np.arange(len(cm))
    for off, p, lab, col in [(-0.18, "fwd", "forward: FER+ → RAF-DB", "C0"), (0.18, "rev", "reverse: RAF-DB → FER+", "C1")]:
        ax.errorbar(cm[f"{p}_d_gap"], y + off, xerr=[cm[f"{p}_d_gap"] - cm[f"{p}_lo"], cm[f"{p}_hi"] - cm[f"{p}_d_gap"]], fmt="o", color=col, capsize=3, label=lab)
    ax.axvline(0, color="k", lw=0.8); ax.set_yticks(y); ax.set_yticklabels(cm.technique, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("change of the shift gap vs the family's FP32 baseline (points, 95% bootstrap interval)"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="x")
    fig.tight_layout(); fig.savefig(R / "figures/reverse_vs_forward.png", dpi=90)
    print("saved results/reverse_*.csv, figures/reverse_vs_forward.png")


if __name__ == "__main__":
    main()
