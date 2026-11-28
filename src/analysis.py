"""Tables and plots built from run folders (grows over the project; this version: baselines).

Run folder contract (see evaluate.evaluate_run / train.train): config.json, profile (inside config.json), metrics.json.
Usage: python src/analysis.py baselines
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]


def load_run(run_dir):
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    met = json.loads((run_dir / "metrics.json").read_text())
    prof = cfg.get("profile", {})
    row = {
        "run": run_dir.name, "model": cfg["model"], "seed": cfg["seed"], "best_epoch": cfg["best_epoch"],
        "params": prof.get("params", cfg["params"]), "flops_M": prof.get("flops", np.nan) / 1e6,
        "size_mb": prof.get("onnx_size_mb", np.nan), "latency_ms": prof.get("latency_ms_median", np.nan),
        "val_acc": met["val"]["full"]["accuracy"], "val_acc_dedup": met["val"]["dedup"]["accuracy"],
        "ferplus_acc": met["test_ferplus"]["full"]["accuracy"], "ferplus_acc_dedup": met["test_ferplus"]["dedup"]["accuracy"],
        "ferplus_f1": met["test_ferplus"]["full"]["macro_f1"], "rafdb_acc": met["test_rafdb"]["full"]["accuracy"],
        "rafdb_f1": met["test_rafdb"]["full"]["macro_f1"],
        "ece_ferplus": met["test_ferplus"]["full"]["ece"], "ece_rafdb": met["test_rafdb"]["full"]["ece"],
    }
    row["shift_gap"] = row["ferplus_acc"] - row["rafdb_acc"]
    for sp, tag in [("test_ferplus", "ferplus"), ("test_rafdb", "rafdb")]:
        for c, r in zip(CLASSES, met[sp]["full"]["per_class_recall"]):
            row[f"recall_{tag}_{c}"] = np.nan if r is None else r
    return row


def baselines():
    rows = [load_run(p.parent) for p in sorted((ROOT / "runs").glob("*_base_s*/metrics.json")) if not p.parent.name.startswith("rev_")]
    df = pd.DataFrame(rows)
    out = ROOT / "results"; (out / "figures").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "baseline_runs.csv", index=False)

    num = [c for c in df.columns if c not in ("run", "model", "seed")]
    g = df.groupby("model")[num]
    mean, std = g.mean(), g.std(ddof=1)
    summary = mean.copy().astype(object)
    for c in num:
        for m in mean.index:
            v, s = mean.loc[m, c], std.loc[m, c]
            summary.loc[m, c] = f"{v:.4f} ± {0 if np.isnan(s) else s:.4f}" if abs(v) < 5 else f"{v:,.2f}"
    summary.insert(0, "n_seeds", g.size())
    summary.to_csv(out / "baseline_table.csv")
    print(summary[["n_seeds", "params", "flops_M", "size_mb", "latency_ms", "val_acc", "ferplus_acc", "ferplus_acc_dedup",
                   "ferplus_f1", "rafdb_acc", "shift_gap", "ece_ferplus", "ece_rafdb"]].T.to_string())

    # teacher = ResNet-18 seed with the best VALIDATION accuracy
    r = df[df.model == "resnet18"]
    if len(r):
        best = r.sort_values("val_acc", ascending=False).iloc[0]
        print(f"\nteacher (best validation ResNet-18): {best['run']}  val acc {best['val_acc']:.4f}")
        (out / "teacher.txt").write_text(best["run"])

    # per-class recall plot (mean over seeds), FER+ and RAF-DB side by side
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    models = list(mean.index); w = 0.8 / len(models)
    for ax, tag, title in zip(axes, ["ferplus", "rafdb"], ["FER+ test (same dataset)", "RAF-DB test (unseen dataset)"]):
        for i, m in enumerate(models):
            vals = [mean.loc[m, f"recall_{tag}_{c}"] for c in CLASSES]
            errs = [0 if np.isnan(std.loc[m, f"recall_{tag}_{c}"]) else std.loc[m, f"recall_{tag}_{c}"] for c in CLASSES]
            ax.bar(np.arange(7) + i * w, vals, w, yerr=errs, label=m, capsize=2)
        ax.set_xticks(np.arange(7) + w * (len(models) - 1) / 2); ax.set_xticklabels(CLASSES, rotation=20)
        ax.set_title(title); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("per-class recall (mean ± std over seeds)"); axes[0].legend()
    fig.tight_layout(); fig.savefig(out / "figures/baseline_per_class_recall.png", dpi=90)
    print("saved results/baseline_table.csv, baseline_runs.csv, figures/baseline_per_class_recall.png")


def kd_grid():
    """KD grid (seed 0): table of every run, heatmaps of VALIDATION accuracy (rows T, columns alpha), best (T, alpha) per student by validation."""
    rows = []
    for p in sorted((ROOT / "runs").glob("*_kd_T*_a*_s0/metrics.json")):
        if p.parent.name.startswith("rev_"):
            continue
        r = load_run(p.parent)
        cfg = json.loads((p.parent / "config.json").read_text())
        r.update(T=cfg["T"], alpha=cfg["alpha"], teacher=cfg["teacher"])
        rows.append(r)
    df = pd.DataFrame(rows)
    out = ROOT / "results"; (out / "figures").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "kd_grid_runs.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = sorted(df.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4), squeeze=False)
    best_lines = []
    for ax, m in zip(axes[0], models):
        d = df[df.model == m]
        piv = d.pivot(index="T", columns="alpha", values="val_acc")
        im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns); ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
        ax.set_xlabel("alpha"); ax.set_ylabel("T"); ax.set_title(f"{m}: FER+ validation accuracy")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="w", fontsize=9)
        fig.colorbar(im, ax=ax)
        b = d.sort_values("val_acc", ascending=False).iloc[0]
        base = pd.read_csv(out / "baseline_runs.csv").query("model == @m and seed == 0")["val_acc"]
        best_lines.append(f"{m}: best T={b['T']:g}, alpha={b['alpha']:g}, val {b['val_acc']:.4f} (baseline seed 0: {base.iloc[0] if len(base) else float('nan'):.4f}); "
                          f"n runs {len(d)}")
    fig.tight_layout(); fig.savefig(out / "figures/kd_grid_val_heatmap.png", dpi=90)
    (out / "kd_best.txt").write_text("\n".join(best_lines))
    print("\n".join(best_lines))
    print(df[["run", "val_acc", "ferplus_acc", "rafdb_acc", "shift_gap"]].to_string(index=False))


def prune_grid():
    """Pruned ResNet-18 runs (seed 0 grid + any other seeds/controls): one row per run, sorted by validation accuracy."""
    rows = []
    for p in sorted((ROOT / "runs").glob("resnet18_p*/metrics.json")):
        r = load_run(p.parent); cfg = json.loads((p.parent / "config.json").read_text())
        r.update(ratio=cfg["prune_ratio"], rule=cfg["prune_rule"], mode=cfg["prune_mode"], scratch=cfg["scratch"], ft=cfg["method"])
        rows.append(r)
    df = pd.DataFrame(rows)
    base = load_run(ROOT / "runs" / (ROOT / "results" / "teacher.txt").read_text().strip())
    df.to_csv(ROOT / "results" / "prune_runs.csv", index=False)
    cols = ["run", "params", "flops_M", "size_mb", "latency_ms", "val_acc", "ferplus_acc", "ferplus_acc_dedup", "rafdb_acc", "shift_gap", "ece_rafdb"]
    print(f"unpruned teacher: params {base['params']:,}  FLOPs {base['flops_M']:.1f} M  val {base['val_acc']:.4f}  FER+ {base['ferplus_acc']:.4f}  "
          f"RAF-DB {base['rafdb_acc']:.4f}  gap {base['shift_gap']:.4f}")
    print(df.sort_values("val_acc", ascending=False)[cols].round(4).to_string(index=False))


def prune_summary():
    """Pruned configs and controls over seeds 0-2: mean ± std, plus the unpruned teacher family (3 baseline seeds) for reference."""
    df = pd.read_csv(ROOT / "results" / "prune_runs.csv")
    df["config"] = df.run.str.replace(r"_s\d$", "", regex=True)
    base = pd.DataFrame([load_run(p.parent) for p in sorted((ROOT / "runs").glob("resnet18_base_s*/metrics.json"))])
    base["config"] = "resnet18_unpruned_ce"
    df = pd.concat([base, df], ignore_index=True)
    cols = ["val_acc", "ferplus_acc", "ferplus_acc_dedup", "rafdb_acc", "shift_gap", "ece_ferplus", "ece_rafdb", "ferplus_f1", "rafdb_f1"]
    rec = [c for c in df.columns if c.startswith("recall_rafdb_")]
    g = df.groupby("config")[cols + rec + ["flops_M", "params", "latency_ms"]]
    mean, std = g.mean(), g.std(ddof=1)
    tab = mean[["params", "flops_M", "latency_ms"]].copy().astype(object)
    for c in cols:
        tab[c] = [f"{mean.loc[i, c]:.4f} ± {std.loc[i, c]:.4f}" for i in mean.index]
    tab.insert(0, "n_seeds", g.size())
    tab = tab.loc[mean.sort_values("val_acc", ascending=False).index]
    tab.to_csv(ROOT / "results" / "prune_table.csv")
    print(tab[["n_seeds", "params", "flops_M", "latency_ms"] + cols[:5]].to_string())
    print("\nRAF-DB recall (mean):")
    print(mean[rec].rename(columns=lambda c: c.replace("recall_rafdb_", "")).loc[tab.index].round(2).to_string())


def quant_table():
    """INT8 PTQ vs the same model's FP32 ONNX (ORT), per config over seeds: mean of FP32, INT8 and the paired drop."""
    rows = []
    for q in sorted((ROOT / "runs").glob("*/int8_*/quant.json")):
        info = json.loads(q.read_text()); run = q.parent.parent
        if q.parent.parent.name.startswith(("rev_", "cle_", "m6_")):
            continue                                                    # reverse-direction runs have their own analysis (reverse_analysis.py)
        if q.parent.name != f"int8_{'pc' if info['per_channel'] else 'pt'}_minmax_n300_c{run.name[-1]}":
            continue                                                    # calibration-ablation variants (other seeds, methods, sizes) are not part of this table
        fp = json.loads((run / "ort_fp32" / "metrics.json").read_text()); i8 = json.loads((q.parent / "metrics.json").read_text())
        g = lambda m, sp, k="accuracy": m[sp]["full"][k]
        r = dict(run=run.name, config=run.name.rsplit("_s", 1)[0], seed=int(run.name[-1]), gran="per-channel" if info["per_channel"] else "per-tensor",
                 size_fp32=info["size_mb_fp32"], size_int8=info["size_mb_int8"], lat_fp32=info["latency_ms_fp32"], lat_int8=info["latency_ms_int8"],
                 ferplus_fp32=g(fp, "test_ferplus"), ferplus_int8=g(i8, "test_ferplus"), rafdb_fp32=g(fp, "test_rafdb"), rafdb_int8=g(i8, "test_rafdb"),
                 val_fp32=g(fp, "val"), val_int8=g(i8, "val"), ece_rafdb_fp32=g(fp, "test_rafdb", "ece"), ece_rafdb_int8=g(i8, "test_rafdb", "ece"))
        for c, a, b in zip(CLASSES, fp["test_rafdb"]["full"]["per_class_recall"], i8["test_rafdb"]["full"]["per_class_recall"]):
            r[f"drop_recall_rafdb_{c}"] = b - a
        rows.append(r)
    df = pd.DataFrame(rows)
    for k in ("ferplus", "rafdb", "val"):
        df[f"d_{k}"] = df[f"{k}_int8"] - df[f"{k}_fp32"]
    df["gap_fp32"] = df.ferplus_fp32 - df.rafdb_fp32; df["gap_int8"] = df.ferplus_int8 - df.rafdb_int8; df["d_gap"] = df.gap_int8 - df.gap_fp32
    df.to_csv(ROOT / "results" / "quant_runs.csv", index=False)
    num = [c for c in df.columns if c not in ("run", "config", "seed", "gran")]
    m = df.groupby(["config", "gran"])[num].mean(); s = df.groupby(["config", "gran"])[num].std(ddof=1)
    m.insert(0, "n", df.groupby(["config", "gran"]).size())
    m.to_csv(ROOT / "results" / "quant_table.csv")
    show = m[["n", "size_fp32", "size_int8", "lat_fp32", "lat_int8", "ferplus_fp32", "d_ferplus", "rafdb_fp32", "d_rafdb", "d_gap", "ece_rafdb_fp32", "ece_rafdb_int8"]]
    print((show * 1).round(4).to_string())
    print("\nstd of drops (ferplus, rafdb):"); print(s[["d_ferplus", "d_rafdb"]].round(4).to_string())
    print("\nmean change in RAF-DB recall per class (INT8 - FP32):")
    print(m[[f"drop_recall_rafdb_{c}" for c in CLASSES]].rename(columns=lambda c: c.replace("drop_recall_rafdb_", "")).round(3).to_string())


PIPELINES = {   # name -> list of (stage label, run-name template with {s}, INT8 tag or None)
    "A  ResNet-18 -> prune 50% (skip) -> KD-FT -> INT8": [("FP32 baseline", "resnet18_base_s{s}", None), ("+ prune 50% skip, KD-FT", "resnet18_p50skip_kd_s{s}", None),
                                                          ("+ INT8", "resnet18_p50skip_kd_s{s}", "int8_pc_minmax_n300_c{s}")],
    "A' ResNet-18 -> prune 50% (uniform) -> KD-FT -> INT8": [("FP32 baseline", "resnet18_base_s{s}", None), ("+ prune 50% uniform, KD-FT", "resnet18_p50uniform_kd_s{s}", None),
                                                             ("+ INT8", "resnet18_p50uniform_kd_s{s}", "int8_pc_minmax_n300_c{s}")],
    "Order check: 50% uniform architecture trained from scratch with KD -> INT8": [("scratch KD", "resnet18_p50uniform_scratch_kd_s{s}", None),
                                                                                  ("+ INT8", "resnet18_p50uniform_scratch_kd_s{s}", "int8_pc_minmax_n300_c{s}")],
    "B  MobileNetV2 -> KD -> INT8": [("FP32 baseline", "mbv2_base_s{s}", None), ("+ KD (T=4, a=0.7)", "mbv2_kd_T4_a0.7_s{s}", None),
                                     ("+ INT8 per-channel", "mbv2_kd_T4_a0.7_s{s}", "int8_pc_minmax_n300_c{s}"),
                                     ("+ INT8 per-tensor", "mbv2_kd_T4_a0.7_s{s}", "int8_pt_minmax_n300_c{s}")],
    "C  Mini-Xception -> KD -> INT8": [("FP32 baseline", "mini_xception_base_s{s}", None), ("+ KD (T=2, a=0.3)", "mini_xception_kd_T2_a0.3_s{s}", None),
                                       ("+ INT8 per-channel", "mini_xception_kd_T2_a0.3_s{s}", "int8_pc_minmax_n300_c{s}"),
                                       ("+ INT8 per-tensor", "mini_xception_kd_T2_a0.3_s{s}", "int8_pt_minmax_n300_c{s}")],
}


def pipelines():
    """Stage-by-stage tables for pipelines A, B, C and the order check, seeds 0-2 (mean ± std). INT8 stages use the INT8 model's own logits;
    FP32 stages use the saved PyTorch GPU logits (differs from FP32-in-ORT by <=0.03 pts, see quantize.py --check)."""
    out_rows = []
    for pname, stages in PIPELINES.items():
        for label, tmpl, tag in stages:
            for s in (0, 1, 2):
                run = ROOT / "runs" / tmpl.format(s=s)
                r = load_run(run)
                if tag:
                    d = run / tag.format(s=s); q = json.loads((d / "quant.json").read_text()); met = json.loads((d / "metrics.json").read_text())
                    r.update(size_mb=q["size_mb_int8"], latency_ms=q["latency_ms_int8"],
                             val_acc=met["val"]["full"]["accuracy"], val_acc_dedup=met["val"]["dedup"]["accuracy"],
                             ferplus_acc=met["test_ferplus"]["full"]["accuracy"], ferplus_acc_dedup=met["test_ferplus"]["dedup"]["accuracy"],
                             ferplus_f1=met["test_ferplus"]["full"]["macro_f1"], rafdb_acc=met["test_rafdb"]["full"]["accuracy"],
                             rafdb_f1=met["test_rafdb"]["full"]["macro_f1"], ece_ferplus=met["test_ferplus"]["full"]["ece"],
                             ece_rafdb=met["test_rafdb"]["full"]["ece"])
                    r["shift_gap"] = r["ferplus_acc"] - r["rafdb_acc"]
                    for c, v in zip(CLASSES, met["test_rafdb"]["full"]["per_class_recall"]):
                        r[f"recall_rafdb_{c}"] = np.nan if v is None else v
                r.update(pipeline=pname, stage=label, seed=s); out_rows.append(r)
    df = pd.DataFrame(out_rows)
    df.to_csv(ROOT / "results" / "pipeline_runs.csv", index=False)
    cols = ["params", "flops_M", "size_mb", "latency_ms", "ferplus_acc", "ferplus_acc_dedup", "rafdb_acc", "shift_gap", "ece_rafdb"]
    g = df.groupby(["pipeline", "stage"], sort=False)[cols]
    m, sd = g.mean(), g.std(ddof=1)
    tab = m.copy().astype(object)
    for c in ["ferplus_acc", "ferplus_acc_dedup", "rafdb_acc", "shift_gap", "ece_rafdb"]:
        tab[c] = [f"{m.loc[i, c]:.4f} ± {sd.loc[i, c]:.4f}" for i in m.index]
    tab.to_csv(ROOT / "results" / "pipeline_table.csv")
    pd.set_option("display.width", 250)
    for p in PIPELINES:
        print("\n" + p); print(tab.loc[p].round(3).to_string())
    print("\nper-class RAF-DB recall (mean) per stage:")
    rc = [f"recall_rafdb_{c}" for c in CLASSES]
    print(df.groupby(["pipeline", "stage"], sort=False)[rc].mean().rename(columns=lambda c: c.replace("recall_rafdb_", "")).round(2).to_string())


def variant_dirs():
    """Every (config, variant, seed) with 3 seeds: FP32 runs, and INT8 versions (calibration seed = run seed). Returns list of (config, variant, seed, metrics_dir, run_dir)."""
    out = []
    runs = sorted(p.parent for p in (ROOT / "runs").glob("*/metrics.json"))
    cfgs = {}
    for r in runs:
        cfgs.setdefault(r.name.rsplit("_s", 1)[0], []).append(r)
    for c, rs in cfgs.items():
        if len(rs) < 3 or c.startswith(("extra_", "rev_", "m6_")):                       # extra_* runs (post-freeze extras) have their own tables
            continue                                                    # KD-grid cells (seed 0 only) are not final configs
        for r in rs:
            s = int(r.name[-1])
            out.append((c, "fp32", s, r, r))
            for gran in ("pc", "pt"):
                d = r / f"int8_{gran}_minmax_n300_c{s}"
                if (d / "metrics.json").exists():
                    out.append((c, f"int8_{gran}", s, d, r))
    return out


def variant_row(c, v, s, mdir, run):
    cfg = json.loads((run / "config.json").read_text()); prof = cfg["profile"]
    met = json.loads((mdir / "metrics.json").read_text())
    size, lat = prof["onnx_size_mb"], prof["latency_ms_median"]
    if v != "fp32":
        q = json.loads((mdir / "quant.json").read_text()); size, lat = q["size_mb_int8"], q["latency_ms_int8"]
    p95 = prof["latency_ms_p95"] if v == "fp32" else np.nan
    f = ROOT / "results" / "latency_idle.csv"                     # final idle-machine latencies (src/latency_idle.py) replace the end-of-training ones
    if f.exists():
        global _LAT
        if "_LAT" not in globals():
            _LAT = pd.read_csv(f).set_index(["config", "variant", "seed"])
        lat, p95 = _LAT.loc[(c, v, s), "latency_ms"], _LAT.loc[(c, v, s), "latency_p95_ms"]
    r = dict(config=c, variant=v, seed=s, model=cfg["model"], params=prof["params"], flops_M=prof["flops"] / 1e6, size_mb=size, latency_ms=lat,
             latency_p95_ms=p95)
    for sp, tag in [("val", "val"), ("test_ferplus", "ferplus"), ("test_rafdb", "rafdb")]:
        r[f"{tag}_acc"] = met[sp]["full"]["accuracy"]; r[f"{tag}_f1"] = met[sp]["full"]["macro_f1"]; r[f"{tag}_ece"] = met[sp]["full"]["ece"]
        if "dedup" in met[sp]:
            r[f"{tag}_acc_dedup"] = met[sp]["dedup"]["accuracy"]
        if tag != "val":
            for k, x in zip(CLASSES, met[sp]["full"]["per_class_recall"]):
                r[f"recall_{tag}_{k}"] = np.nan if x is None else x
    r["shift_gap"] = r["ferplus_acc"] - r["rafdb_acc"]
    return r


def master_results():
    """results/master_results.csv: one row per (config, variant), mean and std over seeds 0-2 (columns <metric> and <metric>_std)."""
    df = pd.DataFrame([variant_row(*v) for v in variant_dirs()])
    df.to_csv(ROOT / "results" / "master_runs.csv", index=False)
    num = [c for c in df.columns if c not in ("config", "variant", "seed", "model")]
    g = df.groupby(["model", "config", "variant"], sort=False)
    m = g[num].mean(); sd = g[num].std(ddof=1).add_suffix("_std")
    out = pd.concat([g.size().rename("n_seeds"), m, sd], axis=1).reset_index()
    out.to_csv(ROOT / "results" / "master_results.csv", index=False)
    print(f"{len(out)} rows ({len(df)} runs) -> results/master_results.csv")
    print(out[["config", "variant", "n_seeds", "size_mb", "latency_ms", "ferplus_acc", "rafdb_acc", "shift_gap", "ferplus_ece", "rafdb_ece"]].round(4).to_string(index=False))


def _correct(config, variant, split):
    """(seeds, N) boolean correctness matrix from saved logits."""
    rows = []
    for c, v, s, mdir, run in variant_dirs():
        if c == config and v == variant:
            rows.append(np.load(mdir / f"logits_{split}.npy").argmax(1) == np.load(run / f"labels_{split}.npy"))
    return np.array(rows)


def shift_analysis(B=1000, seed=0):
    """Does compression change the shift gap (FER+ test acc - RAF-DB acc)? Test images are resampled with replacement B times (same resample for
    every model, FER+ and RAF-DB resampled independently); each model's accuracy is the mean over its 3 seeds. 95% percentile CI of the paired
    difference (compressed - reference). 'seed z' = difference / std of the per-seed paired difference (the plan's 2x-std rule)."""
    refs = {"resnet18": "resnet18_base", "mbv2": "mbv2_base", "mini_xception": "mini_xception_base"}
    df = pd.read_csv(ROOT / "results" / "master_results.csv")
    rng = np.random.default_rng(seed)
    nf, nr = _correct("resnet18_base", "fp32", "test_ferplus").shape[1], _correct("resnet18_base", "fp32", "test_rafdb").shape[1]
    idx_f = rng.integers(0, nf, (B, nf)); idx_r = rng.integers(0, nr, (B, nr))

    def boot(cfg, var):
        cf, cr = _correct(cfg, var, "test_ferplus").mean(0), _correct(cfg, var, "test_rafdb").mean(0)     # mean over seeds, per image
        return cf[idx_f].mean(1), cr[idx_r].mean(1)

    cache = {}
    def get(cfg, var):
        if (cfg, var) not in cache:
            cache[(cfg, var)] = boot(cfg, var)
        return cache[(cfg, var)]

    rows = []
    for _, r in df.iterrows():
        ref = refs[r.model]
        if (r.config, r.variant) == (ref, "fp32"):
            continue
        (f1, r1), (f0, r0) = get(r.config, r.variant), get(ref, "fp32")
        diffs = {"ferplus": f1 - f0, "rafdb": r1 - r0, "gap": (f1 - r1) - (f0 - r0)}
        row = dict(config=r.config, variant=r.variant, reference=ref)
        for k, d in diffs.items():
            lo, hi = np.percentile(d, [2.5, 97.5])
            row[f"d_{k}"] = d.mean() * 100; row[f"{k}_ci_lo"] = lo * 100; row[f"{k}_ci_hi"] = hi * 100; row[f"{k}_excludes_0"] = bool(lo > 0 or hi < 0)
        # seed rule: paired per-seed difference of the gap
        cf1, cr1 = _correct(r.config, r.variant, "test_ferplus").mean(1), _correct(r.config, r.variant, "test_rafdb").mean(1)
        cf0, cr0 = _correct(ref, "fp32", "test_ferplus").mean(1), _correct(ref, "fp32", "test_rafdb").mean(1)
        pd_gap = (cf1 - cr1) - (cf0 - cr0)
        row["seed_gap_diff_mean"] = pd_gap.mean() * 100; row["seed_gap_diff_std"] = pd_gap.std(ddof=1) * 100
        row["gap_gt_2seed_std"] = bool(abs(pd_gap.mean()) > 2 * pd_gap.std(ddof=1))
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "results" / "shift_analysis.csv", index=False)
    pd.set_option("display.width", 250)
    show = res[["config", "variant", "d_ferplus", "d_rafdb", "d_gap", "gap_ci_lo", "gap_ci_hi", "gap_excludes_0", "seed_gap_diff_std", "gap_gt_2seed_std"]]
    print(show.round(2).to_string(index=False))


EXTRA_SCRATCH = [("scratch_40ep", "resnet18_p50uniform_scratch_kd_s{s}", "random init, 40 epochs (main experiment)"),
                 ("scratch_15ep", "extra_p50uniform_scratch15_kd_s{s}", "random init, 15 epochs"),
                 ("finetune_15ep", "resnet18_p50uniform_kd_s{s}", "pruned weights, 15 epochs (main experiment)"),
                 ("finetune_40ep", "extra_p50uniform_ft40_kd_s{s}", "pruned weights, 40 epochs")]


def extra_scratch():
    """Schedule-matched comparison of the 50% uniform architecture: random init vs pruned init, at 15 and 40 epochs (KD, T=4, alpha=0.5), seeds 0-2."""
    rows = []
    for key, tmpl, desc in EXTRA_SCRATCH:
        for s in (0, 1, 2):
            r = load_run(ROOT / "runs" / tmpl.format(s=s)); r.update(key=key, desc=desc, seed=s)
            r["epochs_run"] = json.loads((ROOT / "runs" / tmpl.format(s=s) / "config.json").read_text())["epochs_run"]
            rows.append(r)
    df = pd.DataFrame(rows); df.to_csv(ROOT / "results" / "extra_scratch_runs.csv", index=False)
    cols = ["val_acc", "ferplus_acc", "ferplus_acc_dedup", "rafdb_acc", "shift_gap", "ece_rafdb", "epochs_run"]
    g = df.groupby("key", sort=False)[cols]; m, sd = g.mean(), g.std(ddof=1)
    out = pd.concat([m, sd.add_suffix("_std")], axis=1); out.insert(0, "desc", [d for _, _, d in EXTRA_SCRATCH])
    out.to_csv(ROOT / "results" / "extra_scratch.csv"); print(out.round(4).to_string())
    for a, b in [("scratch_15ep", "finetune_15ep"), ("scratch_40ep", "finetune_40ep")]:
        d = (df[df.key == a].set_index("seed")[["ferplus_acc", "rafdb_acc", "shift_gap"]] - df[df.key == b].set_index("seed")[["ferplus_acc", "rafdb_acc", "shift_gap"]]) * 100
        print(f"\n{a} minus {b} (points, per seed):"); print(d.round(2).to_string()); print("mean", d.mean().round(2).to_dict(), "std", d.std(ddof=1).round(2).to_dict())


FINAL_KD ={"mini_xception": (2, 0.3), "mbv2": (4, 0.7)}   # chosen on validation (results/kd_best.txt)


def kd_finals():
    """Baseline vs KD at the chosen (T, alpha), 3 seeds: mean ± std, plus per-class recall."""
    rows = []
    for m, (T, a) in FINAL_KD.items():
        for s in (0, 1, 2):
            for kind, name in [("baseline", f"{m}_base_s{s}"), ("kd", f"{m}_kd_T{T}_a{a}_s{s}")]:
                r = load_run(ROOT / "runs" / name); r["kind"] = kind; rows.append(r)
    df = pd.DataFrame(rows)
    out = ROOT / "results"; df.to_csv(out / "kd_finals_runs.csv", index=False)
    cols = ["val_acc", "ferplus_acc", "ferplus_acc_dedup", "ferplus_f1", "rafdb_acc", "rafdb_f1", "shift_gap", "ece_ferplus", "ece_rafdb"]
    g = df.groupby(["model", "kind"])[cols + [c for c in df.columns if c.startswith("recall_")]]
    mean, std = g.mean(), g.std(ddof=1)
    tab = mean[cols].copy().astype(object)
    for c in cols:
        for i in mean.index:
            tab.loc[i, c] = f"{mean.loc[i, c]:.4f} ± {std.loc[i, c]:.4f}"
    tab.to_csv(out / "kd_finals_table.csv")
    print(tab.T.to_string())
    for m in FINAL_KD:
        d = df[df.model == m].pivot(index="seed", columns="kind", values=["ferplus_acc", "rafdb_acc", "shift_gap"])
        print(f"\n{m}: KD minus baseline per seed (paired)")
        print((d.xs("kd", axis=1, level=1) - d.xs("baseline", axis=1, level=1)).round(4).to_string())
        print("RAF-DB recall baseline -> KD:")
        print("  " + "  ".join(f"{c} {mean.loc[(m,'baseline'),f'recall_rafdb_{c}']:.2f}->{mean.loc[(m,'kd'),f'recall_rafdb_{c}']:.2f}" for c in CLASSES))


if __name__ == "__main__":
    {"baselines": baselines, "kd_grid": kd_grid, "kd_finals": kd_finals, "prune_grid": prune_grid, "prune_summary": prune_summary, "quant_table": quant_table, "pipelines": pipelines,
     "master": master_results, "shift": shift_analysis, "extra_scratch": extra_scratch}[sys.argv[1] if len(sys.argv) > 1 else "baselines"]()
