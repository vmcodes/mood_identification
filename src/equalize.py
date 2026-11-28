"""Extra 6a: is the weight-range explanation causal? Cross-layer equalisation (CLE, Nagel et al. 2019) of MobileNetV2.

Per-tensor INT8 fails on MobileNetV2 because depthwise channels have weight ranges that differ by up to 1,640x. CLE rescales each channel i of a layer
by s_i and the matching input channel of the next layer by 1/s_i, which leaves the FP32 function unchanged but balances the per-channel ranges.
It needs a positively homogeneous activation, so ReLU6 is replaced by ReLU (a function change); we therefore build TWO FP32-equivalent models per seed:
  cle_mbv2_relu_s<k>  BN folded, ReLU6 -> ReLU, no equalisation   (control: isolates the effect of the ReLU swap)
  cle_mbv2_eq_s<k>    the same after equalisation                 (identical FP32 function)
and quantize both (per-tensor and per-channel) with the standard recipe. If per-tensor INT8 of the equalised model recovers the loss, the weight-range
explanation is supported causally; if not, it is not sufficient.
Usage: python src/equalize.py [--check]   (--check only reports the FP32 accuracy of the ReLU swap on validation)
Then:  python src/quantize.py --run cle_mbv2_relu_s0 ... (see run_cle.ps1)
"""
import json
import shutil
import sys

import numpy as np
import torch
import torch.nn as nn

from data import ROOT, _load_arrays
from models import build_model
from profiling import export_onnx, file_size_mb
from quantize import prep


def fold_bn(model):
    """Fold every BatchNorm2d that follows a Conv2d (torchvision MobileNetV2 layout) into the conv; the BN becomes Identity."""
    def fold(conv, bn):
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        conv.weight.data = conv.weight.data * s.reshape(-1, 1, 1, 1)
        b = conv.bias.data if conv.bias is not None else torch.zeros(conv.out_channels)
        conv.bias = nn.Parameter(bn.bias - bn.running_mean * s + b * s)

    for m in model.modules():
        if isinstance(m, nn.Sequential):
            for i in range(len(m) - 1):
                if isinstance(m[i], nn.Conv2d) and isinstance(m[i + 1], nn.BatchNorm2d):
                    fold(m[i], m[i + 1]); m[i + 1] = nn.Identity()
    return model


def relu6_to_relu(model):
    for name, m in model.named_modules():
        for cn, c in m.named_children():
            if isinstance(c, nn.ReLU6):
                setattr(m, cn, nn.ReLU())
    return model


def pairs(model):
    """(conv_a, conv_b) consecutive convs with only a ReLU between them and no skip connection around the junction."""
    f = model.features
    out = [(f[0][0], f[1].conv[0][0])]                                  # stem conv -> depthwise of block 1 (no expand layer in block 1)
    out.append((f[1].conv[0][0], f[1].conv[1]))                         # depthwise -> project
    for i in range(2, 18):
        c = f[i].conv
        out.append((c[0][0], c[1][0])); out.append((c[1][0], c[2]))     # expand -> depthwise, depthwise -> project
    return out


def equalize(model, sweeps=200, tol=1e-8):
    ps = pairs(model)
    for sweep in range(sweeps):
        worst = 0.0
        for a, b in ps:
            r1 = a.weight.data.abs().reshape(a.out_channels, -1).amax(1)
            r2 = (b.weight.data.abs().reshape(b.out_channels, -1).amax(1) if b.groups > 1
                  else b.weight.data.abs().transpose(0, 1).reshape(b.in_channels, -1).amax(1))
            ok = (r1 > 0) & (r2 > 0)
            s = torch.ones_like(r1); s[ok] = torch.sqrt(r1[ok] / r2[ok])
            a.weight.data /= s.reshape(-1, 1, 1, 1); a.bias.data /= s
            if b.groups > 1:
                b.weight.data *= s.reshape(-1, 1, 1, 1)
            else:
                b.weight.data *= s.reshape(1, -1, 1, 1)
            worst = max(worst, float((s - 1).abs().max()))
        if worst < tol:
            break
    return sweep + 1


def evaluate(model, data, split):
    x = torch.from_numpy(prep(data[split]["X"], 3))
    with torch.no_grad():
        lg = torch.cat([model(x[i:i + 256]) for i in range(0, len(x), 256)])
    return lg.numpy(), data[split]["y"]


def make_run(name, src_run, model):
    run = ROOT / "runs" / name
    run.mkdir(exist_ok=True)
    export_onnx(model, run / "model.onnx", (1, 3, 64, 64))
    cfg = json.loads((ROOT / "runs" / src_run / "config.json").read_text())
    cfg["name"] = name; cfg["note"] = "CLE experiment (src/equalize.py); not a trained run"
    prof = json.loads((ROOT / "runs" / src_run / "profile.json").read_text())
    prof["onnx_size_mb"] = file_size_mb(run / "model.onnx")        # latency copied from the source run (FP32 latency is not part of this experiment)
    cfg["profile"] = prof
    (run / "config.json").write_text(json.dumps(cfg, indent=2)); (run / "profile.json").write_text(json.dumps(prof, indent=2))


def main(check=False):
    data = _load_arrays()
    for s in (0, 1, 2):
        src = f"mbv2_base_s{s}"
        m0 = build_model("mbv2"); m0.load_state_dict(torch.load(ROOT / "runs" / src / "best.pt", map_location="cpu")); m0.eval()
        m1 = build_model("mbv2"); m1.load_state_dict(torch.load(ROOT / "runs" / src / "best.pt", map_location="cpu")); m1.eval()
        m1 = relu6_to_relu(fold_bn(m1)).eval()
        acc = {}
        for tag, m in (("relu6_bn", m0), ("relu_folded", m1)):
            for sp in ("val", "test_ferplus", "test_rafdb"):
                lg, y = evaluate(m, data, sp); acc[(tag, sp)] = float((lg.argmax(1) == y).mean())
        print(f"seed {s} FP32 acc  original (ReLU6): val {acc[('relu6_bn','val')]:.4f} FER+ {acc[('relu6_bn','test_ferplus')]:.4f} RAF {acc[('relu6_bn','test_rafdb')]:.4f}"
              f" | ReLU swap: val {acc[('relu_folded','val')]:.4f} FER+ {acc[('relu_folded','test_ferplus')]:.4f} RAF {acc[('relu_folded','test_rafdb')]:.4f}")
        if check:
            continue
        m2 = build_model("mbv2"); m2.load_state_dict(torch.load(ROOT / "runs" / src / "best.pt", map_location="cpu")); m2.eval()
        m2 = relu6_to_relu(fold_bn(m2)).eval()
        n = equalize(m2)
        lg1, _ = evaluate(m1, data, "val"); lg2, _ = evaluate(m2, data, "val")
        print(f"  equalised in {n} sweeps; max |logit diff| ReLU vs equalised (val) = {np.abs(lg1 - lg2).max():.2e}; prediction agreement {(lg1.argmax(1) == lg2.argmax(1)).mean():.5f}")
        make_run(f"cle_mbv2_relu_s{s}", src, m1)
        make_run(f"cle_mbv2_eq_s{s}", src, m2)


if __name__ == "__main__":
    main("--check" in sys.argv)
