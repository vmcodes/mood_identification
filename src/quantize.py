"""INT8 post-training quantization with ONNX Runtime (Day 7, Paper 4).

Static PTQ in QDQ format: weights int8 (per-channel or per-tensor), activations uint8, calibrated on training images only.
Every FP32 run already has runs/<name>/model.onnx (batch 1, exported by train.py). This module
  --check : FP32 ONNX in ONNX Runtime vs the saved PyTorch logits (agreement, max logit diff, accuracy)
  --run   : quantize one run, evaluate the INT8 model on val / FER+ test / RAF-DB test, save everything in runs/<name>/<tag>/
Usage: python src/quantize.py --check --run NAME
       python src/quantize.py --run NAME [--per-tensor] [--calib-n 300] [--calib-seed 0] [--method minmax|entropy|percentile]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from data import ROOT, _finish, _load_arrays
from evaluate import metrics_from_arrays
from models import input_channels
from profiling import file_size_mb, latency_ms

SPLITS = ["val", "test_ferplus", "test_rafdb"]
METHODS = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy, "percentile": CalibrationMethod.Percentile}


def prep(X, channels):
    """uint8 (N,48,48) -> float32 (N,1 or 3,64,64), exactly the evaluation pipeline of data.GPULoader (on CPU)."""
    out = []
    for i in range(0, len(X), 512):
        x = torch.from_numpy(X[i:i + 512]).float().div_(255).unsqueeze(1)
        out.append(_finish(x, channels))
    return torch.cat(out).numpy()


def model_channels(run):
    cfg = json.loads((run / "config.json").read_text())
    return (3 if cfg.get("prune_ratio", 0) > 0 else input_channels(cfg["model"])), cfg


class CalibReader(CalibrationDataReader):
    """Feeds `n` randomly chosen un-augmented TRAINING images (batch 1) to the calibrator."""

    def __init__(self, X, channels, n, seed, input_name="input"):
        idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
        self.data = iter([{input_name: a[None]} for a in prep(X[idx], channels)])

    def get_next(self):
        return next(self.data, None)


def run_session(onnx_path, data, channels, threads=4):
    """Logits (N,7) of an ONNX model on the three evaluation splits, batch 1 (the exported shape)."""
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    res = {}
    for sp in SPLITS:
        x = prep(data[sp]["X"], channels)
        res[sp] = np.concatenate([sess.run(None, {name: x[i:i + 1]})[0] for i in range(len(x))]).astype(np.float32)
    return res


def metrics_for(logits, data):
    return {sp: metrics_from_arrays(logits[sp], data[sp]["y"], data[sp]["dup_in_train"]) for sp in SPLITS}


def check_fp32(run_name):
    """Block B: does the exported FP32 ONNX reproduce the PyTorch logits saved at the end of training?"""
    run = ROOT / "runs" / run_name
    ch, _ = model_channels(run)
    data = _load_arrays()
    lg = run_session(run / "model.onnx", data, ch)
    out = {}
    for sp in SPLITS:
        ref = np.load(run / f"logits_{sp}.npy")
        out[sp] = {"max_abs_logit_diff": float(np.abs(lg[sp] - ref).max()),
                   "pred_agreement": float((lg[sp].argmax(1) == ref.argmax(1)).mean()),
                   "acc_onnx": float((lg[sp].argmax(1) == data[sp]["y"]).mean()),
                   "acc_pytorch": float((ref.argmax(1) == data[sp]["y"]).mean())}
    print(run_name, json.dumps({k: {a: round(b, 5) for a, b in v.items()} for k, v in out.items()}))
    return out


def calib_images(source):
    """Training images of a named dataset, for calibration-domain experiments: 'fer' = FER+ Training, 'raf' = RAF-DB train split."""
    if source == "fer":
        d = np.load(ROOT / "data/processed/ferplus_48.npz"); return d["X"][d["split"] == "Training"]
    d = np.load(ROOT / "data/processed/rafdb_48.npz"); return d["X"][d["split"] == "train"]


def quantize_run(run_name, per_channel=True, calib_n=300, calib_seed=0, method="minmax", data=None, calib_source=None):
    """calib_source (None = the run's own training data) selects another dataset's training images for calibration; the output folder gets a suffix."""
    run = ROOT / "runs" / run_name
    ch, cfg = model_channels(run)
    data = data or _load_arrays()
    tag = f"int8_{'pc' if per_channel else 'pt'}_{method}_n{calib_n}_c{calib_seed}" + (f"_cal{calib_source}" if calib_source else "")
    out = run / tag; out.mkdir(exist_ok=True)
    cal_X = calib_images(calib_source) if calib_source else data["train"]["X"]
    quant_pre_process(str(run / "model.onnx"), str(out / "model_pre.onnx"), skip_symbolic_shape=False)
    quantize_static(str(out / "model_pre.onnx"), str(out / "model_int8.onnx"),
                    CalibReader(cal_X, ch, calib_n, calib_seed), quant_format=QuantFormat.QDQ,
                    per_channel=per_channel, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=METHODS[method])
    ref = run / "ort_fp32"                     # FP32 model run in ONNX Runtime = the fair reference for INT8 (the saved PyTorch GPU logits differ by TF32 rounding)
    if not (ref / "metrics.json").exists():
        ref.mkdir(exist_ok=True)
        l32 = run_session(run / "model.onnx", data, ch)
        for sp in SPLITS:
            np.save(ref / f"logits_{sp}.npy", l32[sp])
        (ref / "metrics.json").write_text(json.dumps(metrics_for(l32, data), indent=2))
    lg = run_session(out / "model_int8.onnx", data, ch)
    for sp in SPLITS:
        np.save(out / f"logits_{sp}.npy", lg[sp])
    met = metrics_for(lg, data)
    (out / "metrics.json").write_text(json.dumps(met, indent=2))
    fp = json.loads((run / "profile.json").read_text()) if (run / "profile.json").exists() else cfg["profile"]
    lat = latency_ms(out / "model_int8.onnx", (1, ch, 64, 64))
    info = {"run": run_name, "tag": tag, "per_channel": per_channel, "calib_n": calib_n, "calib_seed": calib_seed, "method": method, "calib_source": calib_source,
            "size_mb_fp32": fp["onnx_size_mb"], "size_mb_int8": file_size_mb(out / "model_int8.onnx"),
            "latency_ms_fp32": fp["latency_ms_median"], "latency_ms_int8": lat[0]}
    (out / "quant.json").write_text(json.dumps(info, indent=2))
    (out / "model_pre.onnx").unlink()
    a = lambda m, sp: m[sp]["full"]["accuracy"]
    base = json.loads((ref / "metrics.json").read_text())
    print(f"{run_name} [{tag}] size {info['size_mb_fp32']:.1f}->{info['size_mb_int8']:.1f} MB, latency {info['latency_ms_fp32']:.2f}->{lat[0]:.2f} ms | "
          + " | ".join(f"{sp} {a(base, sp):.4f}->{a(met, sp):.4f}" for sp in SPLITS))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, nargs="+")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--per-tensor", action="store_true")
    ap.add_argument("--calib-n", type=int, default=300)
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--method", default="minmax", choices=list(METHODS))
    ap.add_argument("--calib-source", default=None, choices=["fer", "raf"], help="calibrate on this dataset's training images instead of the run's own")
    a = ap.parse_args()
    for r in a.run:
        if a.check:
            check_fp32(r)
        else:
            quantize_run(r, not a.per_tensor, a.calib_n, a.calib_seed, a.method, calib_source=a.calib_source)
