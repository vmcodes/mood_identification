"""Extra 7 (method): range-balanced, contrast-robust training for per-tensor INT8 (pre-registration: notes/m6_preregistration.md).

Part A: trained FP32 MobileNetV2 -> BN folded, ReLU6 -> ReLU, cross-layer equalisation, then a short fine-tune with the weights rounded to int8 with ONE scale per
        tensor in the forward pass (straight-through gradient, weights only). Part B is a normal training run with P1_AUG=wide (see run_m6.ps1, runs m6_B_s<k>).
        A+B = Part A applied to the Part B model, with the wide augmentation also used in the fine-tune.
Usage:  python src/robust_int8.py grid                       -> choose the fine-tune learning rate on validation (seed 0, variant A) -> results/m6_lr_grid.csv, m6_lr.txt
        python src/robust_int8.py run --variant A|AB --seed K --lr LR   -> runs/m6_<variant>_s<K> (ONNX) + real INT8 (per-tensor and per-channel) with quantize.py
"""
import argparse
import copy
import json
import os
import time

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from data import ROOT, make_loaders
from equalize import equalize, fold_bn, make_run, relu6_to_relu
from models import build_model

EPOCHS, PATIENCE, WD = 10, 4, 1e-4


class FQWeight(nn.Module):
    """int8 weight rounding with one scale per tensor (scale = max|w| / 127, as in ONNX Runtime's symmetric int8); straight-through gradient."""

    def forward(self, w):
        s = (w.detach().abs().max() / 127).clamp_min(1e-12)
        return w + (torch.round(w / s).clamp(-127, 127) * s - w).detach()


def add_fq(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            parametrize.register_parametrization(m, "weight", FQWeight())
    return model


def remove_fq(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)) and parametrize.is_parametrized(m, "weight"):
            parametrize.remove_parametrizations(m, "weight", leave_parametrized=False)
    return model


@torch.no_grad()
def val_acc(model, loader):
    model.eval(); c = n = 0
    for x, y, _ in loader:
        c += (model(x).argmax(1) == y).sum().item(); n += len(y)
    return c / n


def prepare(variant, seed):
    src = f"mbv2_base_s{seed}" if variant == "A" else f"m6_B_s{seed}"
    m = build_model("mbv2"); m.load_state_dict(torch.load(ROOT / "runs" / src / "best.pt", map_location="cpu")); m.eval()
    m = relu6_to_relu(fold_bn(m)).eval(); equalize(m)
    return m, src


def finetune(model, loaders, lr, seed, fq=True):
    """Fine-tune with per-tensor weight rounding in the loop (fq=True); keep the epoch with the best validation accuracy UNDER that rounding.
    fq=False is the post-hoc control: the same fine-tune without any rounding (validation accuracy of the plain FP32 model)."""
    torch.manual_seed(seed)
    model = (add_fq(model) if fq else model).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best, best_ep, best_state, hist = val_acc(model, loaders["val"]), -1, copy.deepcopy(model.state_dict()), []
    hist.append({"epoch": 0, "val_acc_fq": best})
    for ep in range(EPOCHS):
        model.train(); tot = nb = 0
        for x, y, _ in loaders["train"]:
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        sched.step()
        va = val_acc(model, loaders["val"]); hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_acc_fq": va})
        print(f"  epoch {ep + 1:2d} loss {tot / nb:.4f} val acc under per-tensor weight rounding {va:.4f}", flush=True)
        if va > best:
            best, best_ep, best_state = va, ep, copy.deepcopy(model.state_dict())
        if ep - best_ep >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, best, hist


def grid():
    os.environ["P1_AUG"] = "standard"
    rows = []
    for lr in (3e-5, 1e-4, 3e-4):
        m, _ = prepare("A", 0)
        loaders = make_loaders(128, 0, 3)
        _, best, _ = finetune(m, loaders, lr, 0)
        rows.append({"lr": lr, "val_acc_fq": best}); print("lr", lr, "best val", best, flush=True)
    df = pd.DataFrame(rows); df.to_csv(ROOT / "results" / "m6_lr_grid.csv", index=False)
    lr = float(df.loc[df.val_acc_fq.idxmax(), "lr"])
    (ROOT / "results" / "m6_lr.txt").write_text(str(lr)); print("chosen lr (validation only):", lr)


def run(variant, seed, lr):
    os.environ["P1_AUG"] = "wide" if variant == "AB" else "standard"
    name = f"m6_{variant}_s{seed}"
    m, src = prepare("A" if variant == "A0" else variant, seed)               # A0 = post-hoc control: equalise + fine-tune WITHOUT weight rounding
    loaders = make_loaders(128, seed, 3)
    t0 = time.time()
    m, best, hist = finetune(m, loaders, lr, seed, fq=(variant != "A0"))
    m = remove_fq(m).cpu().eval()
    make_run(name, src, m)
    (ROOT / "runs" / name / "finetune.json").write_text(json.dumps({"variant": variant, "seed": seed, "lr": lr, "best_val_acc_fq": best, "seconds": time.time() - t0, "history": hist}, indent=2))
    from quantize import quantize_run
    quantize_run(name, per_channel=False, calib_seed=seed)
    quantize_run(name, per_channel=True, calib_seed=seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "run"])
    ap.add_argument("--variant", choices=["A", "AB", "A0"]); ap.add_argument("--seed", type=int); ap.add_argument("--lr", type=float)
    a = ap.parse_args()
    grid() if a.cmd == "grid" else run(a.variant, a.seed, a.lr)
