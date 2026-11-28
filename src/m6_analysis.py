"""Extra 7 analysis: ablation of the range-balanced, contrast-robust training method, and the pre-registered success check.

Compared (MobileNetV2, 3 seeds, real ONNX Runtime INT8, loss = FP32 accuracy minus INT8 accuracy of the SAME model):
  plain PTQ (mbv2_base), equalisation only (cle_mbv2_eq), Part A (m6_A), Part B (m6_B), A+B (m6_AB); per-tensor and per-channel scales.
Success criterion (notes/m6_preregistration.md, fixed before any run): mean FER+ loss <= 0.5, mean RAF-DB loss <= 1.0, FP32 FER+ accuracy >= plain baseline - 0.5.
Usage: python src/m6_analysis.py -> results/m6_runs.csv, m6_table.csv, m6_verdict.csv
"""
import json

import numpy as np
import pandas as pd

from data import ROOT, _load_arrays
from quantize import prep
from stress_test import corrupt, logits

R = ROOT / "results"
VARIANTS = {"plain PTQ": "mbv2_base", "equalisation only": "cle_mbv2_eq", "post-hoc control": "m6_A0", "Part A": "m6_A", "Part B": "m6_B",
            "Parts A and B": "m6_AB"}
CORR = ["dark", "blur", "noise", "jpeg", "occlude"]


def acc(d):
    m = json.loads((d / "metrics.json").read_text())
    return {"val": m["val"]["full"]["accuracy"], "ferplus": m["test_ferplus"]["full"]["accuracy"], "rafdb": m["test_rafdb"]["full"]["accuracy"]}


def main():
    A = _load_arrays()["test_ferplus"]; y = A["y"]
    X = {c: prep(corrupt(A["X"], c), 3) for c in CORR}
    rows = []
    for vname, pre in VARIANTS.items():
        for s in (0, 1, 2):
            run = ROOT / "runs" / f"{pre}_s{s}"
            fp = acc(run / "ort_fp32")
            fp_stress = {c: float((logits(run / "model.onnx", X[c]).argmax(1) == y).mean()) for c in CORR}
            for gran in ("pt", "pc"):
                d = run / f"int8_{gran}_minmax_n300_c{s}"
                q = acc(d)
                r = dict(variant=vname, scale="per-tensor" if gran == "pt" else "per-channel", seed=s,
                         fp32_val=fp["val"], fp32_ferplus=fp["ferplus"], fp32_rafdb=fp["rafdb"], int8_ferplus=q["ferplus"], int8_rafdb=q["rafdb"],
                         loss_val=(fp["val"] - q["val"]) * 100, loss_ferplus=(fp["ferplus"] - q["ferplus"]) * 100, loss_rafdb=(fp["rafdb"] - q["rafdb"]) * 100)
                for c in CORR:
                    a8 = float((logits(d / "model_int8.onnx", X[c]).argmax(1) == y).mean())
                    r[f"loss_{c}"] = (fp_stress[c] - a8) * 100; r[f"int8_{c}"] = a8; r[f"fp32_{c}"] = fp_stress[c]
                rows.append(r)
            print(vname, "seed", s, "done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(R / "m6_runs.csv", index=False)
    cols = [c for c in df.columns if c not in ("variant", "scale", "seed")]
    g = df.groupby(["variant", "scale"], sort=False)[cols]
    t = pd.concat([g.mean(), g.std(ddof=1).add_suffix("_std")], axis=1).reset_index(); t.to_csv(R / "m6_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(t[["variant", "scale", "fp32_ferplus", "fp32_rafdb", "int8_ferplus", "int8_rafdb", "loss_ferplus", "loss_rafdb", "loss_dark", "loss_blur", "loss_noise"]].round(3).to_string(index=False))

    base_fp = t[(t.variant == "plain PTQ") & (t.scale == "per-tensor")].fp32_ferplus.iloc[0]
    ver = []
    for vname in ("Part A", "Part B", "Parts A and B"):
        r = t[(t.variant == vname) & (t.scale == "per-tensor")].iloc[0]
        c1, c2, c3 = r.loss_ferplus <= 0.5, r.loss_rafdb <= 1.0, r.fp32_ferplus >= base_fp - 0.005
        ver.append(dict(variant=vname, loss_ferplus=r.loss_ferplus, c1_ferplus_loss_le_0_5=bool(c1), loss_rafdb=r.loss_rafdb, c2_rafdb_loss_le_1_0=bool(c2),
                        fp32_ferplus=r.fp32_ferplus, c3_fp32_within_0_5=bool(c3), verdict="SUCCESS" if (c1 and c2 and c3) else ("PARTIAL" if (c1 and c3) or (c2 and c3) else "FAILURE")))
    v = pd.DataFrame(ver); v.to_csv(R / "m6_verdict.csv", index=False)
    print(v.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
