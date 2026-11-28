"""Builds report/report.md from report/report_src.md. Every table and every inline number is generated from results/*.csv.

Placeholders in report_src.md:
  {{table NAME}}                      NAME in baselines | kd | prune | quant | pipelines | gap | perclass | calib
  {{m CONFIG VARIANT COLUMN FMT}}     mean of a master_results.csv column; COLUMN_std for its std; FMT = pct (x100, 1 dp) | pct2 | f2 | f3 | int | mb
  {{d CONFIG VARIANT METRIC}}         shift_analysis.csv: d_ferplus | d_rafdb | d_gap (points, signed, 2 dp)
  {{ci CONFIG VARIANT METRIC}}        its 95% bootstrap CI, e.g. [-2.42, -0.44]   (METRIC = ferplus | rafdb | gap)
  {{q CONFIG VARIANT COLUMN FMT}}     quant_table.csv column (INT8 minus FP32 differences, vs the same model in ONNX Runtime FP32)
Usage: python src/build_report.py
"""
import re

import numpy as np
import pandas as pd

from data import ROOT

R = ROOT / "results"
M = pd.read_csv(R / "master_results.csv").set_index(["config", "variant"])
S = pd.read_csv(R / "shift_analysis.csv").set_index(["config", "variant"])
TS = pd.read_csv(R / "temperature_scaling.csv").set_index(["config", "variant"])
CLASSES = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear"]
NAMES = {"resnet18_base": "ResNet-18", "mbv2_base": "MobileNetV2", "mini_xception_base": "Mini-Xception", "mbv2_kd_T4_a0.7": "MobileNetV2 + KD (T=4, α=0.7)",
         "mini_xception_kd_T2_a0.3": "Mini-Xception + KD (T=2, α=0.3)", "resnet18_p30uniform_ce": "prune 30%, CE", "resnet18_p30uniform_kd": "prune 30%, KD",
         "resnet18_p50uniform_ce": "prune 50%, CE", "resnet18_p50uniform_kd": "prune 50%, KD", "resnet18_p50skip_ce": "prune 50% (skip), CE",
         "resnet18_p50skip_kd": "prune 50% (skip), KD", "resnet18_p70uniform_ce": "prune 70%, CE", "resnet18_p70uniform_kd": "prune 70%, KD",
         "resnet18_p50uniform-random_kd": "50% random filters, KD (control)", "resnet18_p50uniform_scratch_kd": "50% architecture from scratch, KD (control)"}
VARS = {"fp32": "FP32", "int8_pc": "INT8 per-channel", "int8_pt": "INT8 per-tensor"}


def name(c, v):
    return f"{NAMES.get(c, c)}" + ("" if v == "fp32" else f" → {VARS[v]}")


def fmt(x, f):
    if f == "pct":
        return f"{100 * x:.1f}"
    if f == "pct0":
        return f"{100 * x:.0f}"
    if f == "pct2":
        return f"{100 * x:.2f}"
    if f == "f1":
        return f"{x:.1f}"
    if f == "f2":
        return f"{x:.2f}"
    if f == "f3":
        return f"{x:.3f}"
    if f == "int":
        return f"{int(round(x)):,}"
    if f == "mb":
        return f"{x:.2f}" if x < 1 else f"{x:.1f}"
    raise ValueError(f)


def pm(c, v, col, f="pct"):
    """mean ± std, in the same unit."""
    r = M.loc[(c, v)]
    return f"{fmt(r[col], f)} ± {fmt(r[col + '_std'], f)}"


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def row_main(c, v):
    r = M.loc[(c, v)]
    return [name(c, v), f"{fmt(r.size_mb, 'mb')}", f"{r.latency_ms:.2f}", pm(c, v, "ferplus_acc"), pm(c, v, "rafdb_acc"), pm(c, v, "shift_gap"), f"{r.rafdb_ece:.3f}"]


MAIN_H = ["Model", "Size (MB)", "Latency (ms)", "FER+ test acc (%)", "RAF-DB acc (%)", "Shift gap (pts)", "ECE RAF-DB"]


def t_baselines():
    rows = []
    for c in ("resnet18_base", "mbv2_base", "mini_xception_base"):
        r = M.loc[(c, "fp32")]
        rows.append([NAMES[c], fmt(r.params, "int"), f"{r.flops_M:.1f}", fmt(r.size_mb, "mb"), f"{r.latency_ms:.2f}", pm(c, "fp32", "ferplus_acc"),
                     pm(c, "fp32", "ferplus_acc_dedup"), pm(c, "fp32", "ferplus_f1", "pct"), pm(c, "fp32", "rafdb_acc"), pm(c, "fp32", "rafdb_f1", "pct"),
                     pm(c, "fp32", "shift_gap"), f"{r.ferplus_ece:.3f} / {r.rafdb_ece:.3f}"])
    return md(["Model", "Params", "FLOPs (M)", "Size (MB)", "Latency (ms)", "FER+ acc", "FER+ acc, de-dup.", "FER+ macro-F1", "RAF-DB acc", "RAF-DB macro-F1",
               "Shift gap", "ECE FER+ / RAF-DB"], rows)


def t_kd():
    rows = []
    for b, k in (("mbv2_base", "mbv2_kd_T4_a0.7"), ("mini_xception_base", "mini_xception_kd_T2_a0.3")):
        for c in (b, k):
            r = M.loc[(c, "fp32")]
            rows.append([NAMES[c], pm(c, "fp32", "val_acc"), pm(c, "fp32", "ferplus_acc"), pm(c, "fp32", "ferplus_acc_dedup"), pm(c, "fp32", "rafdb_acc"),
                         pm(c, "fp32", "shift_gap"), f"{r.ferplus_ece:.3f} / {r.rafdb_ece:.3f}"])
    return md(["Model", "Validation acc", "FER+ acc", "FER+ acc, de-dup.", "RAF-DB acc", "Shift gap", "ECE FER+ / RAF-DB"], rows)


def t_prune():
    base = ("resnet18_base", "fp32")
    cs = ["resnet18_p30uniform_ce", "resnet18_p30uniform_kd", "resnet18_p50uniform_ce", "resnet18_p50uniform_kd", "resnet18_p50skip_ce", "resnet18_p50skip_kd",
          "resnet18_p70uniform_ce", "resnet18_p70uniform_kd", "resnet18_p50uniform-random_kd", "resnet18_p50uniform_scratch_kd"]
    rows = []
    for c, v in [base] + [(c, "fp32") for c in cs]:
        r = M.loc[(c, v)]
        rows.append([name(c, v), f"{r.params / 1e6:.2f}", f"{r.flops_M:.0f}", f"{r.latency_ms:.2f}", pm(c, v, "val_acc"), pm(c, v, "ferplus_acc"), pm(c, v, "rafdb_acc"), pm(c, v, "shift_gap")])
    return md(["Model", "Params (M)", "FLOPs (M)", "Latency (ms)", "Validation acc", "FER+ acc", "RAF-DB acc", "Shift gap"], rows)


def t_quant():
    items = []
    for fam in (("resnet18_base",), ("resnet18_p50skip_kd",), ("mbv2_base", "mbv2_kd_T4_a0.7"), ("mini_xception_base", "mini_xception_kd_T2_a0.3")):
        for c in fam:
            for v in ("fp32", "int8_pc", "int8_pt"):
                if (c, v) in M.index:
                    items.append((c, v))
    return md(MAIN_H, [row_main(c, v) for c, v in items])


def t_pipelines():
    seq = [("A: ResNet-18 baseline", "resnet18_base", "fp32"), ("A: + prune 50% (skip) + KD fine-tune", "resnet18_p50skip_kd", "fp32"), ("A: + INT8", "resnet18_p50skip_kd", "int8_pc"),
           ("A′: + prune 50% (uniform) + KD fine-tune", "resnet18_p50uniform_kd", "fp32"), ("A′: + INT8", "resnet18_p50uniform_kd", "int8_pc"),
           ("Order check: 50% architecture from scratch, KD", "resnet18_p50uniform_scratch_kd", "fp32"), ("Order check: + INT8", "resnet18_p50uniform_scratch_kd", "int8_pc"),
           ("B: MobileNetV2 baseline", "mbv2_base", "fp32"), ("B: + KD", "mbv2_kd_T4_a0.7", "fp32"), ("B: + INT8 per-channel", "mbv2_kd_T4_a0.7", "int8_pc"),
           ("C: Mini-Xception baseline", "mini_xception_base", "fp32"), ("C: + KD", "mini_xception_kd_T2_a0.3", "fp32"), ("C: + INT8 per-channel", "mini_xception_kd_T2_a0.3", "int8_pc")]
    rows = []
    for lab, c, v in seq:
        r = row_main(c, v); r[0] = lab; rows.append(r)
    return md(MAIN_H, rows)


def signed(x):
    return f"{x:+.2f}"


def t_gap():
    rows = []
    for (c, v), r in S.iterrows():
        rows.append([name(c, v), signed(r.d_ferplus), signed(r.d_rafdb), f"{signed(r.d_gap)} [{signed(r.gap_ci_lo)}, {signed(r.gap_ci_hi)}]",
                     "yes" if r.gap_excludes_0 else "no", "yes" if r.gap_gt_2seed_std else "no"])
    return md(["Model (vs its family's FP32 baseline)", "Δ FER+ acc (pts)", "Δ RAF-DB acc (pts)", "Δ shift gap [95% CI]", "CI excludes 0", "> 2 × seed std"], rows)


def t_perclass():
    keys = [("resnet18_base", "fp32"), ("resnet18_p50skip_kd", "int8_pc"), ("resnet18_p70uniform_kd", "fp32"), ("resnet18_p50uniform_scratch_kd", "fp32"),
            ("mbv2_base", "fp32"), ("mbv2_kd_T4_a0.7", "fp32"), ("mbv2_kd_T4_a0.7", "int8_pc"), ("mbv2_base", "int8_pt"), ("mini_xception_base", "fp32"), ("mini_xception_kd_T2_a0.3", "int8_pc")]
    rows = [[name(c, v)] + [f"{M.loc[(c, v), f'recall_rafdb_{k}']:.2f}" for k in CLASSES] for c, v in keys]
    return md(["Model (RAF-DB recall)"] + CLASSES, rows)


def t_calib():
    keys = [("resnet18_base", "fp32"), ("resnet18_p50skip_kd", "int8_pc"), ("resnet18_p50uniform_scratch_kd", "fp32"), ("mbv2_base", "fp32"), ("mbv2_kd_T4_a0.7", "fp32"),
            ("mbv2_base", "int8_pt"), ("mini_xception_base", "fp32"), ("mini_xception_kd_T2_a0.3", "fp32")]
    rows = []
    for c, v in keys:
        r = TS.loc[(c, v)]
        rows.append([name(c, v), f"{r['T']:.2f}", f"{r.ece_test_ferplus:.3f} → {r.ece_test_ferplus_ts:.3f}", f"{r.ece_test_rafdb:.3f} → {r.ece_test_rafdb_ts:.3f}"])
    return md(["Model", "Fitted T (FER+ validation)", "ECE FER+ before → after", "ECE RAF-DB before → after"], rows)


def t_recipe():
    spec = [("Highest FER+ accuracy at low cost", "resnet18_p50skip_kd", "int8_pc", "gap not distinguishable from the ResNet-18 baseline"),
            ("Best accuracy on the unseen dataset", "resnet18_p50uniform_scratch_kd", "int8_pc", "needs 40 epochs: at 15 it loses about 2 points of FER+; RAF-DB advantage small vs seed spread"),
            ("Fastest accurate model", "mbv2_kd_T4_a0.7", "int8_pc", "per-tensor scales only after the range-balanced training of Section 4.13"),
            ("Smallest file", "mini_xception_kd_T2_a0.3", "int8_pc", "about 4 points lower FER+ than the larger models"),
            ("Fastest of all on this CPU", "mini_xception_kd_T2_a0.3", "fp32", "INT8 is slower here")]
    rows = []
    for need, c, v, cav in spec:
        r = M.loc[(c, v)]
        rows.append([need, name(c, v), pm(c, v, "ferplus_acc"), pm(c, v, "rafdb_acc"), fmt(r.size_mb, "mb"), f"{r.latency_ms:.2f}", cav])
    return md(["If you need", "Use", "FER+ acc (%)", "RAF-DB acc (%)", "Size (MB)", "Latency (ms)", "Caveat"], rows)


def t_hparams():
    rows = [["Optimizer / schedule", "AdamW, weight decay 1e-4, cosine decay, batch 128"], ["Baselines and KD students", "up to 40 epochs, patience 8; lr 3e-4 (ResNet-18, MobileNetV2), 1e-3 (Mini-Xception)"],
            ["KD grid (seed 0)", "T ∈ {1, 2, 4, 8} × α ∈ {0.3, 0.5, 0.7}, 12 runs per student; chosen: MobileNetV2 T=4 α=0.7, Mini-Xception T=2 α=0.3"],
            ["Pruned fine-tuning", "up to 15 epochs, patience 5, lr 1e-4; KD with T=4, α=0.5 from the unpruned teacher"], ["Scratch control", "lr 1e-3, up to 40 epochs, patience 8, KD T=4, α=0.5"],
            ["Augmentation (train only)", "flip, rotation ±10°, shift ±4 px, brightness and contrast ±20%"], ["INT8", "ONNX Runtime static QDQ, int8 weights, uint8 activations, MinMax, 300 training images, calibration subset seed = run seed"],
            ["Seeds", "0, 1, 2 for every reported configuration"], ["Hardware", "Intel i7-11800H, 15.7 GB RAM, RTX 3050 Laptop 4 GB (training); latency on the CPU, 1 thread"],
            ["Software", "Python 3.11.4, PyTorch 2.14.1 (CUDA 13.0 build), torchvision 0.29.1, ONNX Runtime 1.31.1, ONNX 1.23.2, fvcore 0.1.5"]]
    return md(["Item", "Setting"], rows)


def t_extra_scratch():
    E = pd.read_csv(R / "extra_scratch.csv").set_index("key")
    f = lambda k, c: f"{100 * E.loc[k, c]:.1f} ± {100 * E.loc[k, c + '_std']:.1f}"
    rows = [[E.loc[k, "desc"], f"{E.loc[k, 'epochs_run']:.0f}" if E.loc[k, "epochs_run_std"] == 0 else f"{E.loc[k, 'epochs_run']:.0f} (early stop)", f(k, "val_acc"), f(k, "ferplus_acc"),
             f(k, "rafdb_acc"), f(k, "shift_gap")] for k in E.index]
    return md(["50% uniform architecture, KD", "Epochs run (mean)", "Validation acc", "FER+ acc", "RAF-DB acc", "Shift gap"], rows)


def t_temp_target():
    T = pd.read_csv(R / "temperature_target.csv").set_index("config")
    rows = [[NAMES.get(c, c), f"{r.ece_none:.3f}", f"{r.ece_T_ferplus_val:.3f}", f"{r.ece_T_raf_50:.3f}", f"{r.ece_T_raf_200:.3f}", f"{r.ece_T_raf_1000:.3f}", f"{r.ece_T_raf_all:.3f}",
             f"{r.T_ferplus_val:.2f} / {r.T_raf_all:.2f}"] for c, r in T.iterrows()]
    return md(["Model", "No scaling", "T from FER+ val", "T from 50 RAF-DB images", "200", "1,000", "all 12,271", "T (FER+ val / RAF-DB)"], rows)


def t_margin():
    A = pd.read_csv(R / "margin_analysis.csv")
    rows = [[name(r.config, r.variant), f"{r.median_margin_ferplus:.2f} / {r.median_margin_rafdb:.2f}", f"{100 * r.flip_ferplus:.1f} / {100 * r.flip_rafdb:.1f}",
             f"{100 * r.flip_rafdb_predicted_from_ferplus_curve:.1f}", f"{100 * r.share_of_extra_flips_explained_by_margin:.0f}%",
             f"{100 * r.corrective_share_of_flips_ferplus:.0f}% / {100 * r.corrective_share_of_flips_rafdb:.0f}%"] for r in A.itertuples()]
    return md(["INT8 model", "Median logit margin FER+ / RAF-DB", "Predictions changed (%) FER+ / RAF-DB", "RAF-DB changed (%) predicted from FER+ margin curve",
               "Extra RAF-DB flips explained by margin", "Flips that fix a mistake FER+ / RAF-DB"], rows)


def t_stress():
    S = pd.read_csv(R / "stress_test.csv")
    rows = [[name(r.config, r.variant), f"{100 * r.clean:.1f}"] + [f"{100 * getattr(r, 'drop_' + k):.1f}" for k in ("blur", "dark", "occlude", "jpeg", "noise")] for r in S.itertuples()]
    return md(["Model", "Clean acc (%)", "Blur", "Darkening", "Occlusion", "JPEG", "Noise"], rows)


def t_reverse():
    T = pd.read_csv(R / "reverse_table.csv")
    g = lambda r, c: f"{100 * r[c]:.1f} ± {100 * r[c + '_std']:.1f}"
    rows = [[name(r.config[4:], r.variant), fmt(r.size_mb, "mb"), g(r, "in_acc"), g(r, "unseen_acc"), g(r, "gap"), f"{r.in_ece:.3f} / {r.unseen_ece:.3f}"] for _, r in T.iterrows()]
    return md(["Model (trained on RAF-DB)", "Size (MB)", "RAF-DB test acc (%), same dataset", "FER+ test acc (%), unseen", "Shift gap (pts)", "ECE same / unseen"], rows)


def t_revcmp():
    C = pd.read_csv(R / "reverse_vs_forward.csv")
    ci = lambda d, lo, hi: f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]"
    rows = [[name(r.config, r.variant), f"{r.fwd_d_rafdb:+.2f} / {r.rev_d_rafdb:+.2f}", f"{r.fwd_d_ferplus:+.2f} / {r.rev_d_ferplus:+.2f}",
             ci(r.fwd_d_gap, r.fwd_lo, r.fwd_hi), ci(r.rev_d_gap, r.rev_lo, r.rev_hi)] for r in C.itertuples()]
    return md(["Model (vs its family's FP32 baseline)", "Δ RAF-DB acc, forward / reverse", "Δ FER+ acc, forward / reverse", "Δ shift gap [95% CI], forward: FER+ → RAF-DB",
               "Δ shift gap [95% CI], reverse: RAF-DB → FER+"], rows)


def slug(s):
    return re.sub(r"[^a-z0-9+]+", "_", str(s).lower()).strip("_")


def pmd(r, c, d=1):  # mean ± std of column c (std in column c + '_std')
    return f"{r[c]:.{d}f} ± {r[c + '_std']:.{d}f}"


def t_cle():
    T = pd.read_csv(R / "cle_table.csv"); G = pd.read_csv(R / "cle_ranges.csv")
    over = G.groupby("model").ratio.agg(over100=lambda x: int((x > 100).sum()), mx="max")
    rows = []
    for _, r in T[T.variant != "fp32"].iterrows():
        rows.append([r.model, "per-tensor" if r.variant == "int8_pt" else "per-channel", f"{int(over.loc[r.model, 'over100'])} of 17 / {over.loc[r.model, 'mx']:,.0f}×",
                     pmd(r, "ferplus_loss"), pmd(r, "rafdb_loss"), pmd(r, "dark_loss"), f"{r.gap_change:+.2f}"])
    return md(["MobileNetV2 variant", "INT8 weight scale", "Depthwise layers > 100× / largest ratio", "FER+ loss (pts)", "RAF-DB loss (pts)", "Darkened FER+ loss (pts)", "Δ shift gap (pts)"], rows)


def t_diag():
    T = pd.read_csv(R / "quant_diagnosis.csv")
    keep = ["weights pt", "weights pc", "activations", "both (pt weights)"]
    lab = {"weights pt": "weights, one scale per tensor", "weights pc": "weights, one scale per channel", "activations": "activations only",
           "both (pt weights)": "both (per-tensor weights)"}
    rows = [[r.model, lab[r.combo], pmd(r, "ferplus_loss"), pmd(r, "rafdb_loss"), pmd(r, "dark_loss")] for _, r in T[T.combo.isin(keep)].iterrows()]
    return md(["MobileNetV2 variant", "What is rounded to 8 bits", "FER+ loss (pts)", "RAF-DB loss (pts)", "Darkened FER+ loss (pts)"], rows)


def t_calibdom():
    T = pd.read_csv(R / "calib_domain.csv")
    rows = [[r.direction, "per-tensor" if r.gran == "pt" else "per-channel", "own training data" if r.calib == "default" else "other dataset's training data",
             pmd(r, "rafdb_loss"), pmd(r, "ferplus_loss")] for _, r in T.iterrows()]
    return md(["Model direction", "Weight scale", "300 calibration images from", "RAF-DB test loss (pts)", "FER+ test loss (pts)"], rows)


def t_props():
    T = pd.read_csv(R / "input_props.csv"); S = pd.read_csv(R / "input_stats.csv").set_index("set")
    rows = []
    for v in T.variant.unique():
        pt, pc = T[(T.variant == v) & (T.quant == "int8_pt")].iloc[0], T[(T.variant == v) & (T.quant == "int8_pc")].iloc[0]
        rows.append([v, f"{S.loc[v, 'sharpness']:.1f}", f"{S.loc[v, 'mean_img_std']:.1f}", f"{100 * pt.acc_fp32_mean:.1f}", f"{100 * pt.loss_mean:.2f} ± {100 * pt.loss_std:.2f}",
                     f"{100 * pc.loss_mean:.2f} ± {100 * pc.loss_std:.2f}"])
    return md(["Test images", "Sharpness", "Contrast", "FP32 acc (%)", "Per-tensor INT8 loss (pts)", "Per-channel INT8 loss (pts)"], rows)


M6NAMES = {"plain PTQ": "plain post-training INT8", "equalisation only": "equalisation only", "post-hoc control": "equalise + fine-tune without rounding (post-hoc control)",
           "Part A": "Part A: equalise + fine-tune with weight rounding", "Part B": "Part B: wide-augmentation training", "Parts A and B": "Parts A + B"}


def t_m6():
    T = pd.read_csv(R / "m6_table.csv"); V = pd.read_csv(R / "m6_verdict.csv").set_index("variant")
    rows = []
    for _, r in T.iterrows():
        if r.scale == "per-channel" and r.variant != "plain PTQ":
            continue
        rows.append([M6NAMES[r.variant], r.scale, f"{100 * r.fp32_ferplus:.1f}", f"{100 * r.fp32_rafdb:.1f}", f"{100 * r.int8_ferplus:.1f}", f"{100 * r.int8_rafdb:.1f}",
                     pmd(r, "loss_ferplus", 2), pmd(r, "loss_rafdb", 2), V.loc[r.variant, "verdict"].lower() if (r.variant in V.index and r.scale == "per-tensor") else ""])
    return md(["MobileNetV2 variant", "INT8 weight scale", "FP32 FER+ (%)", "FP32 RAF-DB (%)", "INT8 FER+ (%)", "INT8 RAF-DB (%)", "Loss FER+ (pts)", "Loss RAF-DB (pts)",
               "Pre-registered criterion"], rows)


def t_m6s():
    T = pd.read_csv(R / "m6_table.csv"); T = T[T.scale == "per-tensor"]
    f = lambda r, c: f"{100 * r['int8_' + c]:.1f}" + (f" ({100 * r['fp32_' + c]:.1f})" if c in ("dark", "blur") else "")
    rows = [[M6NAMES[r.variant], f(r, "dark"), f(r, "blur"), f(r, "noise"), f(r, "jpeg"), f(r, "occlude")] for _, r in T.iterrows()]
    return md(["MobileNetV2 variant (per-tensor INT8)", "Darkened × 0.3: INT8 (FP32)", "Blurred σ 1.5: INT8 (FP32)", "Noise", "JPEG q10", "Occlusion"], rows)


def ex(file, key, col, f):
    df = pd.read_csv(R / f"{file}.csv")
    if file == "input_stats":
        df.index = df.set.map(slug)
    elif file == "m6_verdict":
        df.index = df.variant.map(slug)
    elif file in ("cle_table", "quant_diagnosis", "input_props", "calib_domain", "m6_table"):
        df.index = df.iloc[:, 0].map(slug) + "|" + df.iloc[:, 1].map(slug) if file != "calib_domain" else df.direction + "|" + df.gran + "|" + df.calib
    elif file in ("margin_analysis", "stress_test", "reverse_table", "reverse_shift"):
        df.index = df.config + "|" + df.variant
    else:
        df = df.set_index(df.columns[0])
    return fmt(df.loc[key, col], f)


TABLES = {"m6": t_m6, "m6s": t_m6s, "cle": t_cle, "diag": t_diag, "calibdom": t_calibdom, "props": t_props, "reverse": t_reverse, "revcmp": t_revcmp, "stress": t_stress, "extra_scratch": t_extra_scratch, "temp_target": t_temp_target, "margin": t_margin, "recipe": t_recipe, "hparams": t_hparams, "baselines": t_baselines, "kd": t_kd, "prune": t_prune, "quant": t_quant, "pipelines": t_pipelines, "gap": t_gap, "perclass": t_perclass, "calib": t_calib}


def sub(m):
    tok = m.group(1).split()
    if tok[0] == "table":
        return TABLES[tok[1]]()
    if tok[0] == "m":
        c, v, col, f = tok[1:5]
        return fmt(M.loc[(c, v), col], f)
    if tok[0] == "x":                       # {{x FILE KEY COLUMN FMT}} from results/FILE.csv (first column = key; margin_analysis: config|variant)
        return ex(*tok[1:5])
    if tok[0] == "d":
        return signed(S.loc[(tok[1], tok[2]), tok[3]])
    if tok[0] == "ci":
        r = S.loc[(tok[1], tok[2])]
        return f"[{signed(r[tok[3] + '_ci_lo'])}, {signed(r[tok[3] + '_ci_hi'])}]"
    if tok[0] == "q":
        Q = pd.read_csv(R / "quant_table.csv").set_index(["config", "gran"])
        c, g, col, f = tok[1:5]
        return fmt(Q.loc[(c, g), col], f)
    raise ValueError(m.group(0))


def main():
    src = (ROOT / "report" / "report_src.md").read_text(encoding="utf-8")
    out = re.sub(r"\{\{(.+?)\}\}", sub, src)
    (ROOT / "report" / "report.md").write_text(out, encoding="utf-8")
    print(f"report/report.md written ({len(out.split())} words)")


if __name__ == "__main__":
    main()
