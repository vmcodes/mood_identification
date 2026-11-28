"""Day 7, Block E: per-output-channel weight ranges of the exported (BN-folded) FP32 ONNX models.

Paper 4: depthwise layers whose channels differ by >100x in max|w| lose accuracy under ONE per-tensor scale.
For every Conv we compute r_c = max|w| of output channel c; the layer ratio = max_c r_c / min_c r_c (min over non-zero channels).
Usage: python src/weight_range.py  ->  results/weight_ranges.csv, results/figures/weight_range_hist.png
"""
import numpy as np
import onnx
import pandas as pd
from onnx import numpy_helper

from data import ROOT

MODELS = {"MobileNetV2": "mbv2_base_s0", "Mini-Xception": "mini_xception_base_s0", "ResNet-18": "resnet18_base_s0"}


def conv_layers(path):
    m = onnx.load(str(path))
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type != "Conv" or n.input[1] not in init:
            continue
        w = init[n.input[1]]
        g = next((a.i for a in n.attribute if a.name == "group"), 1)
        yield n.name or n.output[0], w, g


def main():
    rows = []
    for label, run in MODELS.items():
        for name, w, g in conv_layers(ROOT / "runs" / run / "model.onnx"):
            r = np.abs(w.reshape(w.shape[0], -1)).max(1)
            nz = r[r > 0]
            kind = "depthwise" if g > 1 and g == w.shape[0] else "regular"
            rows.append(dict(model=label, layer=name, kind=kind, channels=len(r), dead_channels=int((r == 0).sum()),
                             max_w=float(r.max()), min_nonzero=float(nz.min()), ratio=float(nz.max() / nz.min()),
                             ratio_p90_p10=float(np.percentile(nz, 90) / np.percentile(nz, 10))))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "weight_ranges.csv", index=False)
    s = df.groupby(["model", "kind"]).agg(layers=("ratio", "size"), median_ratio=("ratio", "median"), max_ratio=("ratio", "max"),
                                          layers_over_100=("ratio", lambda x: int((x > 100).sum())), dead=("dead_channels", "sum"),
                                          median_p90_p10=("ratio_p90_p10", "median"), max_p90_p10=("ratio_p90_p10", "max"))
    print(s.round(1).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for label in MODELS:
        d = df[(df.model == label) & (df.kind == "depthwise")] if label != "ResNet-18" else df[df.model == label]
        lr = np.log10(d.ratio)
        n_off = int((lr > 4).sum())                              # layers beyond the axis (ResNet-18's first conv: near-zero filters after batch-norm folding)
        ax[0].hist(np.clip(lr, 0, 4.05), bins=np.linspace(0, 4.05, 28), histtype="stepfilled", alpha=0.35, lw=1.5,
                   label=f"{label} ({'depthwise' if label != 'ResNet-18' else 'all conv'})" + (f", {n_off} off-scale at right edge" if n_off else ""))
    ax[0].set_xlim(0, 4.1)
    ax[0].axvline(2, color="k", ls="--"); ax[0].text(2.02, ax[0].get_ylim()[1] * 0.9, "100x", fontsize=9)
    ax[0].set_xlabel("log10(largest / smallest per-channel max|w|) per layer"); ax[0].set_ylabel("layers"); ax[0].legend(fontsize=8)
    ax[0].set_title("Per-layer channel range ratio")
    worst = df[df.kind == "depthwise"].sort_values("ratio", ascending=False).iloc[0]
    w = next(w for n, w, g in conv_layers(ROOT / "runs" / MODELS[worst.model] / "model.onnx") if n == worst.layer)
    r = np.sort(np.abs(w.reshape(w.shape[0], -1)).max(1))
    ax[1].semilogy(r, ".-"); ax[1].set_xlabel("output channel (sorted)"); ax[1].set_ylabel("max|w| of channel")
    ax[1].set_title(f"Worst depthwise layer: {worst.model}, ratio {worst.ratio:,.0f}x")
    fig.tight_layout(); fig.savefig(ROOT / "results/figures/weight_range_hist.png", dpi=90)
    print("saved results/weight_ranges.csv, figures/weight_range_hist.png")


if __name__ == "__main__":
    main()
