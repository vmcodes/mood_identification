"""Extra 6a/6b analysis: cross-layer equalisation of MobileNetV2 and the calibration-domain test.

6a: for original (ReLU6), ReLU control and equalised MobileNetV2 (3 seeds): FP32 accuracy and the INT8 loss (FP32 - INT8, points) on val, FER+ test,
    RAF-DB test, per-tensor and per-channel; weight ranges of the depthwise layers before/after; accuracy on darkened FER+ test images.
6b: INT8 loss with the default calibration images vs calibration on the other dataset's training images, forward and reverse models.
Usage: python src/ext6_analysis.py -> results/cle_table.csv, cle_ranges.csv, calib_domain.csv
"""
import json

import numpy as np
import pandas as pd

from data import ROOT, _load_arrays
from quantize import prep
from stress_test import corrupt, logits
from weight_range import conv_layers

R = ROOT / "results"
SPL = [("val", "val"), ("test_ferplus", "ferplus"), ("test_rafdb", "rafdb")]


def acc(mdir):
    m = json.loads((mdir / "metrics.json").read_text())
    return {t: m[sp]["full"]["accuracy"] for sp, t in SPL}


def cle_variants():
    """name -> {seed: {variant: metrics dir}} for original (mbv2_base), ReLU control and equalised models."""
    out = {}
    for name, pre in (("original (ReLU6)", "mbv2_base"), ("ReLU control", "cle_mbv2_relu"), ("equalised", "cle_mbv2_eq")):
        out[name] = {s: {"fp32": ROOT / "runs" / f"{pre}_s{s}" / "ort_fp32", "int8_pt": ROOT / "runs" / f"{pre}_s{s}" / f"int8_pt_minmax_n300_c{s}",
                         "int8_pc": ROOT / "runs" / f"{pre}_s{s}" / f"int8_pc_minmax_n300_c{s}", "onnx": ROOT / "runs" / f"{pre}_s{s}"} for s in (0, 1, 2)}
    return out


def part_a():
    rows = []
    for name, seeds in cle_variants().items():
        for s, d in seeds.items():
            fp = acc(d["fp32"])
            for var in ("fp32", "int8_pt", "int8_pc"):
                a = acc(d[var])
                r = dict(model=name, variant=var, seed=s, **{f"{k}_acc": v for k, v in a.items()})
                r.update({f"{k}_loss": (fp[k] - a[k]) * 100 for k in fp})
                r["gap"] = (a["ferplus"] - a["rafdb"]) * 100; r["gap_change"] = r["gap"] - (fp["ferplus"] - fp["rafdb"]) * 100
                rows.append(r)
    df = pd.DataFrame(rows)
    # darkened FER+ test (the stress-test corruption): accuracy of every model/variant
    A = _load_arrays()["test_ferplus"]; dark = prep(corrupt(A["X"], "dark"), 3); y = A["y"]
    dk = []
    for name, seeds in cle_variants().items():
        for s, d in seeds.items():
            for var, path in (("fp32", d["onnx"] / "model.onnx"), ("int8_pt", d["int8_pt"] / "model_int8.onnx"), ("int8_pc", d["int8_pc"] / "model_int8.onnx")):
                dk.append(dict(model=name, variant=var, seed=s, dark_acc=float((logits(path, dark).argmax(1) == y).mean())))
    df = df.merge(pd.DataFrame(dk), on=["model", "variant", "seed"])
    fp_dark = df[df.variant == "fp32"].set_index(["model", "seed"]).dark_acc
    df["dark_loss"] = [(fp_dark[(r.model, r.seed)] - r.dark_acc) * 100 for r in df.itertuples()]
    df.to_csv(R / "cle_runs.csv", index=False)
    cols = ["val_acc", "ferplus_acc", "rafdb_acc", "val_loss", "ferplus_loss", "rafdb_loss", "gap_change", "dark_acc", "dark_loss"]
    g = df.groupby(["model", "variant"], sort=False)[cols]
    t = pd.concat([g.mean(), g.std(ddof=1).add_suffix("_std")], axis=1).reset_index()
    t.to_csv(R / "cle_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(t[["model", "variant", "ferplus_acc", "rafdb_acc", "ferplus_loss", "rafdb_loss", "gap_change", "dark_acc", "dark_loss"]].round(3).to_string(index=False))

    # weight ranges of the depthwise layers (seed 0)
    rr = []
    for name, seeds in cle_variants().items():
        for lname, w, g_ in conv_layers(seeds[0]["onnx"] / "model.onnx"):
            if g_ > 1 and g_ == w.shape[0]:
                r = np.abs(w.reshape(w.shape[0], -1)).max(1); nz = r[r > 0]
                rr.append(dict(model=name, layer=lname, ratio=float(nz.max() / nz.min()), dead=int((r == 0).sum())))
    rg = pd.DataFrame(rr); rg.to_csv(R / "cle_ranges.csv", index=False)
    s = rg.groupby("model", sort=False).ratio.agg(layers="size", over100=lambda x: int((x > 100).sum()), max="max", median="median")
    print(s.round(1).to_string())


def part_b():
    rows = []
    for direction, pre, src in (("forward", "", "raf"), ("reverse", "rev_", "fer")):
        for m in ("mbv2_base", "mbv2_kd_T4_a0.7"):
            for s in (0, 1, 2):
                run = ROOT / "runs" / f"{pre}{m}_s{s}"
                fp = acc(run / "ort_fp32")
                for g in ("pt", "pc"):
                    for cal, d in (("default", run / f"int8_{g}_minmax_n300_c{s}"), ("other", run / f"int8_{g}_minmax_n300_c{s}_cal{src}")):
                        if not (d / "metrics.json").exists():
                            continue
                        a = acc(d)
                        # forward: RAF-DB is unseen; reverse: RAF-DB is the training dataset. Report by dataset, not by role.
                        rows.append(dict(direction=direction, model=m, seed=s, gran=g, calib=cal, rafdb_loss=(fp["rafdb"] - a["rafdb"]) * 100,
                                         ferplus_loss=(fp["ferplus"] - a["ferplus"]) * 100, val_loss=(fp["val"] - a["val"]) * 100,
                                         rafdb_acc=a["rafdb"], ferplus_acc=a["ferplus"]))
    df = pd.DataFrame(rows); df.to_csv(R / "calib_domain_runs.csv", index=False)
    g = df.groupby(["direction", "gran", "calib"], sort=False)[["rafdb_loss", "ferplus_loss", "val_loss"]]
    t = pd.concat([g.mean(), g.std(ddof=1).add_suffix("_std"), g.size().rename("n")], axis=1).reset_index()
    t.to_csv(R / "calib_domain.csv", index=False)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    part_a(); print(); part_b()
