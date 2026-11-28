"""Numbers audit: recompute every headline number quoted in the slides, README and report prose from results/*.csv and compare.
Each claim = (where, text, value claimed, value computed, tolerance). Prints a table and exits non-zero if any claim is off.
Usage: python src/audit_numbers.py
"""
import sys

import pandas as pd

from data import ROOT

R = ROOT / "results"
M = pd.read_csv(R / "master_results.csv").set_index(["config", "variant"])
S = pd.read_csv(R / "shift_analysis.csv").set_index(["config", "variant"])
W = pd.read_csv(R / "weight_ranges.csv")
X = pd.read_csv(R / "extra_scratch.csv").set_index("key")
MA = pd.read_csv(R / "margin_analysis.csv").set_index(["config", "variant"])
TT = pd.read_csv(R / "temperature_target.csv").set_index("config")
ST = pd.read_csv(R / "stress_test.csv").set_index(["config", "variant"])
TS = pd.read_csv(R / "temperature_scaling.csv").set_index(["config", "variant"])

claims = []


def c(where, text, claimed, computed, tol):
    claims.append((where, text, claimed, computed, tol))


def m(cfg, var, col, scale=1):
    return M.loc[(cfg, var), col] * scale


def gap(cfg, var):
    return (M.loc[(cfg, var), "ferplus_acc"] - M.loc[(cfg, var), "rafdb_acc"]) * 100


# baselines (abstract, slides gap/backup, PROJECT_EXPLAINED 16.1)
for cfg, f, r, g, lat, mb in [("resnet18_base", 83.0, 67.2, 15.8, 4.14, 44.7), ("mbv2_base", 82.0, 64.5, 17.6, 0.64, 8.9), ("mini_xception_base", 78.5, 66.3, 12.2, 0.31, 0.23)]:
    c("baselines", f"{cfg} FER+", f, m(cfg, "fp32", "ferplus_acc", 100), 0.05)
    c("baselines", f"{cfg} RAF-DB", r, m(cfg, "fp32", "rafdb_acc", 100), 0.05)
    c("baselines", f"{cfg} gap", g, gap(cfg, "fp32"), 0.06)
    c("baselines", f"{cfg} latency", lat, m(cfg, "fp32", "latency_ms"), 0.005)
    c("baselines", f"{cfg} size MB", mb, m(cfg, "fp32", "size_mb"), 0.05)
# pipeline A and order check, backup slide, recipe
for cfg, var, f, r, mb, lat in [("resnet18_p50skip_kd", "int8_pc", 83.7, 67.4, 6.3, 0.61), ("resnet18_p50skip_kd", "fp32", 83.8, 67.4, 24.9, 2.19),
                                ("resnet18_p50uniform_scratch_kd", "int8_pc", 83.3, 69.0, 5.8, 0.55), ("resnet18_p50uniform_scratch_kd", "fp32", 83.3, 68.8, 22.7, 1.83),
                                ("mbv2_kd_T4_a0.7", "int8_pc", 82.9, 66.3, 2.6, 0.38), ("mini_xception_kd_T2_a0.3", "int8_pc", 79.4, 66.5, 0.12, 0.62),
                                ("mini_xception_kd_T2_a0.3", "fp32", 79.6, 66.8, 0.23, 0.32)]:
    c("recipe/backup", f"{cfg} {var} FER+", f, m(cfg, var, "ferplus_acc", 100), 0.05)
    c("recipe/backup", f"{cfg} {var} RAF-DB", r, m(cfg, var, "rafdb_acc", 100), 0.05)
    c("recipe/backup", f"{cfg} {var} MB", mb, m(cfg, var, "size_mb"), 0.0501 if mb >= 1 else 0.006)
    c("recipe/backup", f"{cfg} {var} ms", lat, m(cfg, var, "latency_ms"), 0.005)
# INT8 slide
c("int8 slide", "mbv2 per-tensor FER+ change", -1.98, S.loc[("mbv2_base", "int8_pt"), "d_ferplus"], 0.006)
c("int8 slide", "mbv2 per-tensor RAF change", -3.60, S.loc[("mbv2_base", "int8_pt"), "d_rafdb"], 0.006)
c("int8 slide", "mbv2 per-tensor gap change", 1.62, S.loc[("mbv2_base", "int8_pt"), "d_gap"], 0.006)
c("int8 slide", "gap CI lo", 0.75, S.loc[("mbv2_base", "int8_pt"), "gap_ci_lo"], 0.006)
c("int8 slide", "gap CI hi", 2.55, S.loc[("mbv2_base", "int8_pt"), "gap_ci_hi"], 0.006)
c("shiftgap slide", "mbv2 KD gap change", -1.43, S.loc[("mbv2_kd_T4_a0.7", "fp32"), "d_gap"], 0.006)
c("shiftgap slide", "resnet18 INT8 pc gap change", 0.16, S.loc[("resnet18_base", "int8_pc"), "d_gap"], 0.006)
c("shiftgap slide", "mbv2 INT8 pc gap change", 1.19, S.loc[("mbv2_base", "int8_pc"), "d_gap"], 0.006)
c("shiftgap slide", "scratch gap change", -1.30, S.loc[("resnet18_p50uniform_scratch_kd", "fp32"), "d_gap"], 0.006)
pr = [i for i in S.index if i[0].startswith("resnet18_p") and "scratch" not in i[0] and "random" not in i[0]]
c("shiftgap slide", "pruned configs with gap CI excluding 0 (all 8 include 0)", 0, int(sum(S.loc[i, "gap_excludes_0"] for i in pr if i[1] == "fp32")), 0)
# weight ranges
dw = W[(W.model == "MobileNetV2") & (W.kind == "depthwise")]
c("int8 slide", "mbv2 depthwise layers", 17, len(dw), 0)
c("int8 slide", "mbv2 depthwise layers >100x", 8, int((dw.ratio > 100).sum()), 0)
c("int8 slide", "mbv2 worst depthwise ratio", 1640, dw.ratio.max(), 1)
c("int8 slide", "mini-xception depthwise max ratio (<=3)", 3, W[(W.model == "Mini-Xception") & (W.kind == "depthwise")].ratio.max(), 0.5)  # shown as computed <= claimed
# extras
for k, f, r, g in [("scratch_15ep", 81.1, 67.9, 13.2), ("finetune_15ep", 83.3, 67.2, 16.2), ("scratch_40ep", 83.3, 68.8, 14.5), ("finetune_40ep", 83.5, 67.5, 16.0)]:
    c("scratch slide", f"{k} FER+", f, X.loc[k, "ferplus_acc"] * 100, 0.05)
    c("scratch slide", f"{k} RAF", r, X.loc[k, "rafdb_acc"] * 100, 0.05)
    c("scratch slide", f"{k} gap", g, X.loc[k, "shift_gap"] * 100, 0.06)
c("scratch slide", "FER+ cost of random start at 15 ep", 2.3, (X.loc["finetune_15ep", "ferplus_acc"] - X.loc["scratch_15ep", "ferplus_acc"]) * 100, 0.1)
mb = MA.loc[("mbv2_base", "int8_pt")]
for t, v, x in [("median margin RAF", 3.74, mb.median_margin_rafdb), ("median margin FER+", 4.46, mb.median_margin_ferplus), ("flips RAF %", 11.3, mb.flip_rafdb * 100), ("flips FER+ %", 9.4, mb.flip_ferplus * 100),
                ("share explained %", 71, mb.share_of_extra_flips_explained_by_margin * 100), ("corrective RAF %", 20, mb.corrective_share_of_flips_rafdb * 100), ("corrective FER+ %", 32, mb.corrective_share_of_flips_ferplus * 100),
                ("min share over 8 models %", 21, MA.share_of_extra_flips_explained_by_margin.min() * 100), ("max share over 8 models %", 80, MA.share_of_extra_flips_explained_by_margin.max() * 100)]:
    c("margin slide", t, v, x, 0.6)
r18 = TT.loc["resnet18_base"]
for t, v, x in [("none", 0.250, r18.ece_none), ("T FER+", 0.151, r18.ece_T_ferplus_val), ("50 imgs", 0.058, r18.ece_T_raf_50), ("200", 0.049, r18.ece_T_raf_200), ("all", 0.046, r18.ece_T_raf_all),
                ("T RAF", 3.8, r18.T_raf_all), ("T FER+ val", 2.15, r18.T_ferplus_val)]:
    c("targetT slide", t, v, x, 0.0006 if v < 1 else 0.06)
c("targetT slide", "max |ece200 - ece_all| over configs (about 0.01)", 0.01, (TT.ece_T_raf_200 - TT.ece_T_raf_all).abs().max(), 0.005)
for cfg, var, col, v in [("mbv2_base", "int8_pt", "drop_dark", -19.2), ("mbv2_base", "fp32", "drop_dark", -6.0), ("mbv2_kd_T4_a0.7", "int8_pt", "drop_dark", -28.4), ("mbv2_kd_T4_a0.7", "fp32", "drop_dark", -6.6),
                         ("resnet18_base", "fp32", "drop_noise", -43.3), ("mini_xception_base", "fp32", "drop_noise", -35.0), ("mbv2_base", "int8_pc", "drop_dark", -9.8)]:
    c("stress slide", f"{cfg} {var} {col}", v, ST.loc[(cfg, var), col] * 100, 0.06)
# reverse direction (slide + report 4.11); reverse_shift is in points, reverse_table in fractions
RT = pd.read_csv(R / "reverse_table.csv").set_index(["config", "variant"])
RS = pd.read_csv(R / "reverse_shift.csv").set_index(["config", "variant"])
for cfg, g, i, u in [("rev_resnet18_base", 27.4, 78.5, 51.1), ("rev_mbv2_base", 26.6, 77.4, 50.8), ("rev_mini_xception_base", 29.0, 74.7, 45.7)]:
    c("reverse", f"{cfg} gap", g, RT.loc[(cfg, "fp32"), "gap"] * 100, 0.06)
    c("reverse", f"{cfg} same-dataset acc", i, RT.loc[(cfg, "fp32"), "in_acc"] * 100, 0.06)
    c("reverse", f"{cfg} unseen acc", u, RT.loc[(cfg, "fp32"), "unseen_acc"] * 100, 0.06)
for t, v, x in [("mbv2 int8 pt gap change", -2.83, RS.loc[("rev_mbv2_base", "int8_pt"), "d_gap"]), ("mbv2 int8 pt RAF-DB change", -5.84, RS.loc[("rev_mbv2_base", "int8_pt"), "d_in"]),
                ("mbv2 int8 pt FER+ change", -3.01, RS.loc[("rev_mbv2_base", "int8_pt"), "d_unseen"]), ("mbv2 int8 pc gap change", -1.42, RS.loc[("rev_mbv2_base", "int8_pc"), "d_gap"]),
                ("mbv2 KD gap change", -0.68, RS.loc[("rev_mbv2_kd_T4_a0.7", "fp32"), "d_gap"]), ("uniform prune in-dataset change", -2.00, RS.loc[("rev_resnet18_p50uniform_kd", "fp32"), "d_in"])]:
    c("reverse", t, v, x, 0.006)
c("reverse", "mbv2 pt gap CI excludes 0 (1=yes)", 1, int(RS.loc[("rev_mbv2_base", "int8_pt"), "gap_excludes_0"]), 0)
c("reverse", "resnet18 pruned/KD/INT8 gap CIs that exclude 0 (expect 0)", 0, int(RS.loc[[i for i in RS.index if i[0].startswith("rev_resnet18")], "gap_excludes_0"].sum()), 0)
c("reverse", "neutral recall FER+ resnet18", 0.34, RT.loc[("rev_resnet18_base", "fp32"), "recall_unseen_neutral"], 0.006)
c("reverse", "surprise recall FER+ resnet18", 0.87, RT.loc[("rev_resnet18_base", "fp32"), "recall_unseen_surprise"], 0.006)
c("reverse", "std unseen acc mini-xception (pts)", 5.1, RT.loc[("rev_mini_xception_base", "fp32"), "unseen_acc_std"] * 100, 0.06)
# extra 6 (report 4.12 and slides): equalisation, simulated quantization, calibration domain, input interventions
CT = pd.read_csv(R / "cle_table.csv").set_index(["model", "variant"]); CG = pd.read_csv(R / "cle_ranges.csv"); QD = pd.read_csv(R / "quant_diagnosis.csv").set_index(["model", "combo"])
CD = pd.read_csv(R / "calib_domain.csv").set_index(["direction", "gran", "calib"]); IR = pd.read_csv(R / "input_props_runs.csv"); IS = pd.read_csv(R / "input_stats.csv").set_index("set")
CR = pd.read_csv(R / "cle_runs.csv")
for mdl, over, mx in [("original (ReLU6)", 8, 1640), ("equalised", 2, 243)]:
    g = CG[CG.model == mdl].ratio
    c("extra6", f"{mdl} depthwise layers >100x", over, int((g > 100).sum()), 0); c("extra6", f"{mdl} max ratio", mx, g.max(), 1)
for t, v, x in [("ReLU control pt FER+ loss", 2.37, CT.loc[("ReLU control", "int8_pt"), "ferplus_loss"]), ("equalised pt FER+ loss", 0.76, CT.loc[("equalised", "int8_pt"), "ferplus_loss"]),
                ("ReLU control pt RAF loss", 3.60, CT.loc[("ReLU control", "int8_pt"), "rafdb_loss"]), ("equalised pt RAF loss", 2.74, CT.loc[("equalised", "int8_pt"), "rafdb_loss"]),
                ("ReLU control pt dark loss", 15.96, CT.loc[("ReLU control", "int8_pt"), "dark_loss"]), ("equalised pt dark loss", 8.74, CT.loc[("equalised", "int8_pt"), "dark_loss"]),
                ("original pt dark loss (ORT)", 15.2, CT.loc[("original (ReLU6)", "int8_pt"), "dark_loss"]),
                ("sim weights pt FER+", 1.32, QD.loc[("original (ReLU6)", "weights pt"), "ferplus_loss"]), ("sim weights pt RAF", 2.59, QD.loc[("original (ReLU6)", "weights pt"), "rafdb_loss"]),
                ("sim weights pt dark", 12.83, QD.loc[("original (ReLU6)", "weights pt"), "dark_loss"]), ("sim activations RAF", 1.13, QD.loc[("original (ReLU6)", "activations"), "rafdb_loss"]),
                ("sim both pt FER+ (matches ORT 2.0)", 2.02, QD.loc[("original (ReLU6)", "both (pt weights)"), "ferplus_loss"]),
                ("calib forward pt RAF default", 4.03, CD.loc[("forward", "pt", "default"), "rafdb_loss"]), ("calib forward pt RAF other", 3.99, CD.loc[("forward", "pt", "other"), "rafdb_loss"]),
                ("RAF-DB sharpness", 10.9, IS.loc["RAF-DB box", "sharpness"]), ("FER+ sharpness", 13.1, IS.loc["FER+ native", "sharpness"]),
                ("RAF-DB contrast", 48.1, IS.loc["RAF-DB box", "mean_img_std"]), ("FER+ contrast", 54.3, IS.loc["FER+ native", "mean_img_std"])]:
    c("extra6", t, v, x, 0.006 if v < 100 and v != 10.9 and v != 13.1 and v != 48.1 and v != 54.3 and v != 15.2 else 0.06)
pc_s = {s: CR[(CR.model == "ReLU control") & (CR.variant == "int8_pt") & (CR.seed == s)].ferplus_loss.iloc[0] - CR[(CR.model == "equalised") & (CR.variant == "int8_pt") & (CR.seed == s)].ferplus_loss.iloc[0] for s in (0, 1, 2)}
c("extra6", "equalisation lowers FER+ loss in all 3 seeds (min paired gain >0)", 1, int(min(pc_s.values()) > 0), 0)
IR["loss"] = (IR.acc_fp32 - IR.acc_int8) * 100
P = IR.pivot_table(index=["quant", "seed"], columns="variant", values="loss")
for q, a, b, v in [("int8_pt", "RAF-DB box", "RAF-DB both", 1.23), ("int8_pt", "FER+ both", "FER+ native", 1.29), ("int8_pt", "RAF-DB box", "FER+ native", 1.58), ("int8_pt", "RAF-DB both", "FER+ both", -0.95),
                   ("int8_pc", "RAF-DB box", "FER+ native", 1.17), ("int8_pc", "RAF-DB both", "FER+ both", 0.11)]:
    x = P.loc[q][a] - P.loc[q][b]
    c("extra6", f"{q}: {a} minus {b}", v, x.mean(), 0.006)
for q, a, b in [("int8_pt", "RAF-DB box", "RAF-DB both"), ("int8_pt", "FER+ both", "FER+ native")]:
    x = P.loc[q][a] - P.loc[q][b]; c("extra6", f"{a} vs {b} positive in all seeds (1=yes)", 1, int((x > 0).all()), 0)
# extra 7 (method; report 4.13 and slide): ablation and the pre-registered verdict
MT = pd.read_csv(R / "m6_table.csv").set_index(["variant", "scale"]); MV = pd.read_csv(R / "m6_verdict.csv").set_index("variant"); MR = pd.read_csv(R / "m6_runs.csv")
for t, v, x in [("plain pt loss FER+", 2.01, MT.loc[("plain PTQ", "per-tensor"), "loss_ferplus"]), ("plain pt loss RAF", 3.59, MT.loc[("plain PTQ", "per-tensor"), "loss_rafdb"]),
                ("plain pc loss FER+", 0.17, MT.loc[("plain PTQ", "per-channel"), "loss_ferplus"]), ("plain pc loss RAF", 1.34, MT.loc[("plain PTQ", "per-channel"), "loss_rafdb"]),
                ("control pt loss FER+", 0.55, MT.loc[("post-hoc control", "per-tensor"), "loss_ferplus"]), ("control pt loss RAF", 1.97, MT.loc[("post-hoc control", "per-tensor"), "loss_rafdb"]),
                ("A pt loss FER+", -0.32, MT.loc[("Part A", "per-tensor"), "loss_ferplus"]), ("A pt loss RAF", 0.84, MT.loc[("Part A", "per-tensor"), "loss_rafdb"]),
                ("B pt loss FER+", 1.37, MT.loc[("Part B", "per-tensor"), "loss_ferplus"]), ("B pt loss RAF", 2.10, MT.loc[("Part B", "per-tensor"), "loss_rafdb"]),
                ("AB pt loss FER+", -0.02, MT.loc[("Parts A and B", "per-tensor"), "loss_ferplus"]), ("AB pt loss RAF", 0.45, MT.loc[("Parts A and B", "per-tensor"), "loss_rafdb"])]:
    c("extra7", t, v, x, 0.006)
for t, v, x in [("AB INT8 FER+ %", 82.6, MT.loc[("Parts A and B", "per-tensor"), "int8_ferplus"] * 100), ("AB INT8 RAF %", 65.3, MT.loc[("Parts A and B", "per-tensor"), "int8_rafdb"] * 100),
                ("plain FP32 FER+ %", 82.1, MT.loc[("plain PTQ", "per-tensor"), "fp32_ferplus"] * 100), ("plain FP32 RAF %", 64.5, MT.loc[("plain PTQ", "per-tensor"), "fp32_rafdb"] * 100),
                ("AB INT8 dark %", 80.5, MT.loc[("Parts A and B", "per-tensor"), "int8_dark"] * 100), ("plain INT8 dark %", 60.8, MT.loc[("plain PTQ", "per-tensor"), "int8_dark"] * 100),
                ("AB INT8 blur %", 72.4, MT.loc[("Parts A and B", "per-tensor"), "int8_blur"] * 100), ("plain INT8 blur %", 49.0, MT.loc[("plain PTQ", "per-tensor"), "int8_blur"] * 100),
                ("B FP32 blur %", 75.5, MT.loc[("Part B", "per-tensor"), "fp32_blur"] * 100), ("plain FP32 blur %", 53.0, MT.loc[("plain PTQ", "per-tensor"), "fp32_blur"] * 100)]:
    c("extra7", t, v, x, 0.06)
for vname, vals in (("Part A", [2.09, -0.55, 0.98]), ("Parts A and B", [0.65, 0.78, -0.10])):
    got = MR[(MR.variant == vname) & (MR.scale == "per-tensor")].sort_values("seed").loss_rafdb.values
    for s, (a, b) in enumerate(zip(vals, got)):
        c("extra7", f"{vname} per-seed RAF loss seed {s}", a, b, 0.006)
for vname, want in (("Part A", "SUCCESS"), ("Part B", "FAILURE"), ("Parts A and B", "SUCCESS")):
    c("extra7", f"verdict {vname} = {want} (1=yes)", 1, int(MV.loc[vname, "verdict"] == want), 0)
# calibration (emotions slide, report table 8)
c("calibration", "resnet18 T", 2.15, TS.loc[("resnet18_base", "fp32"), "T"], 0.006)
c("calibration", "resnet18 RAF ECE before", 0.250, TS.loc[("resnet18_base", "fp32"), "ece_test_rafdb"], 0.0006)
c("calibration", "resnet18 RAF ECE after", 0.151, TS.loc[("resnet18_base", "fp32"), "ece_test_rafdb_ts"], 0.0006)

bad = 0
print(f"{'where':16} {'claim':58} {'claimed':>9} {'computed':>10}  ok")
for where, text, cl, cp, tol in claims:
    ok = abs(cl - cp) <= tol
    if "depthwise max ratio" in text:
        ok = cp <= cl
    bad += not ok
    print(f"{where:16} {text[:58]:58} {cl:>9.4g} {cp:>10.4g}  {'ok' if ok else 'MISMATCH'}")
print(f"\n{len(claims)} claims checked, {bad} mismatches")
sys.exit(1 if bad else 0)
