"""Extra 4: do compressed models degrade faster than FP32 when the input is degraded?

Fixed, seeded corruptions are applied to the 48x48 uint8 FER+ PrivateTest images (before the normal resize/normalise); the same corrupted images
go to the FP32 ONNX model and its INT8 versions (batch 1, ORT). Nothing is trained or tuned on these; this is a test-time probe only.
Corruptions: blur (Gaussian sigma 1.5), dark (pixel x0.3), occlude (random 16x16 black square), jpeg (quality 10), noise (Gaussian sd 25 grey levels).
Usage: python src/stress_test.py -> results/stress_test_runs.csv, results/stress_test.csv, results/figures/stress_test.png
"""
import io

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

from data import ROOT, _load_arrays
from quantize import model_channels, prep
import onnxruntime as ort

CONFIGS = [("mbv2_base", ("int8_pt", "int8_pc")), ("mbv2_kd_T4_a0.7", ("int8_pt", "int8_pc")), ("resnet18_base", ("int8_pc",)),
           ("resnet18_p50skip_kd", ("int8_pc",)), ("mini_xception_base", ("int8_pc",)), ("mini_xception_kd_T2_a0.3", ("int8_pc",))]
CORRUPTIONS = ["clean", "blur", "dark", "occlude", "jpeg", "noise"]


def corrupt(X, kind, seed=123):
    rng = np.random.default_rng(seed)
    if kind == "clean":
        return X
    if kind == "blur":
        return np.stack([np.clip(gaussian_filter(x.astype(np.float32), 1.5), 0, 255).round() for x in X]).astype(np.uint8)
    if kind == "dark":
        return (X.astype(np.float32) * 0.3).round().astype(np.uint8)
    if kind == "occlude":
        out = X.copy()
        for x in out:
            i, j = rng.integers(0, 48 - 16 + 1, 2); x[i:i + 16, j:j + 16] = 0
        return out
    if kind == "jpeg":
        out = []
        for x in X:
            b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=10); out.append(np.array(Image.open(b)))
        return np.stack(out).astype(np.uint8)
    if kind == "noise":
        return np.clip(X.astype(np.float32) + rng.normal(0, 25, X.shape), 0, 255).round().astype(np.uint8)
    raise ValueError(kind)


def logits(onnx_path, x, threads=4):
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"]); n = s.get_inputs()[0].name
    return np.concatenate([s.run(None, {n: x[i:i + 1]})[0] for i in range(len(x))])


def main():
    d = _load_arrays()["test_ferplus"]
    X, y, dup = d["X"], d["y"], d["dup_in_train"]
    Xc = {k: corrupt(X, k) for k in CORRUPTIONS}
    rows = []
    for cfg, variants in CONFIGS:
        for s in (0, 1, 2):
            run = ROOT / "runs" / f"{cfg}_s{s}"
            ch, _ = model_channels(run)
            xs = {k: prep(Xc[k], ch) for k in CORRUPTIONS}
            models = {"fp32": run / "model.onnx", **{v: run / f"{v}_minmax_n300_c{s}" / "model_int8.onnx" for v in variants}}
            for var, path in models.items():
                for k in CORRUPTIONS:
                    p = logits(path, xs[k]).argmax(1)
                    rows.append(dict(config=cfg, variant=var, seed=s, corruption=k, acc=(p == y).mean(), acc_dedup=(p == y)[~dup].mean()))
                print(cfg, s, var, {r["corruption"]: round(r["acc"], 3) for r in rows[-len(CORRUPTIONS):]}, flush=True)
    df = pd.DataFrame(rows); df.to_csv(ROOT / "results/stress_test_runs.csv", index=False)
    m = df.groupby(["config", "variant", "corruption"], sort=False).acc.agg(["mean", "std"]).reset_index()
    wide = m.pivot_table(index=["config", "variant"], columns="corruption", values="mean", sort=False)[CORRUPTIONS]
    drop = wide[CORRUPTIONS[1:]].sub(wide["clean"], axis=0)
    drop.columns = [f"drop_{c}" for c in drop.columns]
    out = pd.concat([wide, drop], axis=1); out.to_csv(ROOT / "results/stress_test.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print((out * 100).round(1).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.8), sharey=True)
    labels = [f"{c}\n{v}".replace("_a0.7", "").replace("_a0.3", "") for c, v in out.index]
    for ax, k in zip(axes, CORRUPTIONS[1:]):
        ax.barh(range(len(out)), -out[f"drop_{k}"] * 100, color=["C0" if v == "fp32" else "C1" for _, v in out.index])
        ax.set_title(k); ax.set_xlabel("accuracy lost (points)"); ax.grid(alpha=0.3, axis="x")
    axes[0].set_yticks(range(len(out))); axes[0].set_yticklabels(labels, fontsize=7); axes[0].invert_yaxis()
    fig.tight_layout(); fig.savefig(ROOT / "results/figures/stress_test.png", dpi=90)


if __name__ == "__main__":
    main()
