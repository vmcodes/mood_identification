"""Extra 6a-2: which part of INT8 hurts MobileNetV2, weight rounding or activation rounding?

Simulated ("fake") quantization in PyTorch on the BN-folded model, mirroring ONNX Runtime's static QDQ recipe:
  weights    int8, symmetric, per-tensor or per-channel (scale = max|w| / 127)
  activations uint8, asymmetric, per-tensor, MinMax ranges (extended to include 0) of the INPUT of every Conv2d / Linear, calibrated on the same 300
             training images as the real INT8 models (calibration seed = run seed)
Evaluating weights-only, activations-only and both separates the two mechanisms; 'both, per-tensor weights' should reproduce the real ONNX INT8 loss
(sanity check against results from quantize.py). Models: original MobileNetV2 (ReLU6), ReLU control, equalised (from equalize.py).
Usage: python src/quant_diagnosis.py -> results/quant_diagnosis.csv, quant_diagnosis_runs.csv
"""
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data import ROOT, _load_arrays
from equalize import equalize, fold_bn, relu6_to_relu
from models import build_model
from quantize import prep
from stress_test import corrupt

R = ROOT / "results"


def fq_weight(w, per_channel):
    if per_channel:
        s = w.abs().reshape(w.shape[0], -1).amax(1).clamp_min(1e-12) / 127
        s = s.reshape(-1, *[1] * (w.dim() - 1))
    else:
        s = w.abs().max().clamp_min(1e-12) / 127
    return torch.round(w / s).clamp(-127, 127) * s


def fq_act(x, lo, hi):
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    scale = max(hi - lo, 1e-12) / 255
    zp = round(-lo / scale)
    return (torch.clamp(torch.round(x / scale) + zp, 0, 255) - zp) * scale


def calibrate(model, X):
    """MinMax range of the input of every Conv2d/Linear over the calibration images."""
    rng, hooks = {}, []
    for n, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_pre_hook(lambda mod, inp, n=n: rng.__setitem__(n, (min(rng.get(n, (1e30, -1e30))[0], float(inp[0].min())),
                                                                                                max(rng.get(n, (1e30, -1e30))[1], float(inp[0].max()))))))
    with torch.no_grad():
        model(torch.from_numpy(X))
    for h in hooks:
        h.remove()
    return rng


def quantized(model, ranges, w_mode, act):
    """w_mode in {None, 'pt', 'pc'}; act True/False."""
    q = copy.deepcopy(model)
    for n, m in q.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            if w_mode:
                m.weight.data = fq_weight(m.weight.data, w_mode == "pc")
            if act:
                lo, hi = ranges[n]
                m.register_forward_pre_hook(lambda mod, inp, lo=lo, hi=hi: (fq_act(inp[0], lo, hi),))
    return q.eval()


def accuracy(model, X, y):
    with torch.no_grad():
        pred = torch.cat([model(torch.from_numpy(X[i:i + 256])).argmax(1) for i in range(0, len(X), 256)]).numpy()
    return float((pred == y).mean())


def main():
    A = _load_arrays()
    sets = {"val": (prep(A["val"]["X"], 3), A["val"]["y"]), "ferplus": (prep(A["test_ferplus"]["X"], 3), A["test_ferplus"]["y"]),
            "rafdb": (prep(A["test_rafdb"]["X"], 3), A["test_rafdb"]["y"]), "dark": (prep(corrupt(A["test_ferplus"]["X"], "dark"), 3), A["test_ferplus"]["y"])}
    combos = {"fp32": (None, False), "weights pt": ("pt", False), "weights pc": ("pc", False), "activations": (None, True),
              "both (pt weights)": ("pt", True), "both (pc weights)": ("pc", True)}
    rows = []
    for s in (0, 1, 2):
        idx = np.random.default_rng(s).choice(len(A["train"]["X"]), 300, replace=False)
        Xc = prep(A["train"]["X"][idx], 3)
        sd = torch.load(ROOT / "runs" / f"mbv2_base_s{s}" / "best.pt", map_location="cpu")
        base = build_model("mbv2"); base.load_state_dict(sd); base.eval()
        models = {"original (ReLU6)": fold_bn(copy.deepcopy(base)).eval()}
        r = relu6_to_relu(fold_bn(copy.deepcopy(base))).eval(); models["ReLU control"] = r
        e = copy.deepcopy(r); equalize(e); models["equalised"] = e.eval()
        for mname, m in models.items():
            ranges = calibrate(m, Xc)
            for cname, (w_mode, act) in combos.items():
                q = quantized(m, ranges, w_mode, act)
                row = dict(model=mname, combo=cname, seed=s)
                for k, (X, y) in sets.items():
                    row[f"{k}_acc"] = accuracy(q, X, y)
                rows.append(row)
        print("seed", s, "done", flush=True)
    df = pd.DataFrame(rows)
    fp = df[df.combo == "fp32"].set_index(["model", "seed"])
    for k in sets:
        df[f"{k}_loss"] = [(fp.loc[(r.model, r.seed), f"{k}_acc"] - getattr(r, f"{k}_acc")) * 100 for r in df.itertuples()]
    df.to_csv(R / "quant_diagnosis_runs.csv", index=False)
    cols = [f"{k}_loss" for k in sets]
    g = df.groupby(["model", "combo"], sort=False)[cols]
    t = pd.concat([g.mean(), g.std(ddof=1).add_suffix("_std")], axis=1).reset_index(); t.to_csv(R / "quant_diagnosis.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[["model", "combo"] + cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
