"""Day 5: structured filter pruning of ResNet-18 (Li et al. 2016, Paper 3) and the per-block sensitivity analysis.

Rule: only the FIRST conv of each BasicBlock is pruned. Its filters are scored (l1 norm of the filter = sum of |weights|), the
weakest are removed, and the matching input channels of conv2 are removed with them. conv2's output and the shortcut keep their
width, so the residual addition still matches.

Usage:  python src/prune.py --selftest      checks (identity, equivalence, params/FLOPs/ONNX size, 30% accuracy)
        python src/prune.py --sensitivity   per-block sensitivity on FER+ VALIDATION (no retraining) -> results/
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = [(l, b) for l in (1, 2, 3, 4) for b in (0, 1)]          # ResNet-18: 8 BasicBlocks


def get_block(model, layer, idx):
    return getattr(model, f"layer{layer}")[idx]


def filter_scores(conv):
    """l1 norm of every filter of a conv: sum of |w| over (in_channels, kh, kw). Shape (out_channels,)."""
    return conv.weight.detach().abs().sum(dim=(1, 2, 3))


def choose_keep(conv, prune_fraction, mode="l1", gen=None):
    """Indices (sorted) of the filters to keep. mode: l1 (drop smallest), largest (drop biggest), random."""
    n = conv.out_channels
    k = max(1, n - int(round(prune_fraction * n)))
    if mode == "random":
        keep = torch.randperm(n, generator=gen)[:k]
    else:
        order = torch.argsort(filter_scores(conv).cpu(), descending=(mode == "l1"))
        keep = order[:k]
    return torch.sort(keep).values


@torch.no_grad()
def prune_block_conv1(block, prune_fraction, mode="l1", gen=None):
    """In place: replace block.conv1 / bn1 / conv2 by smaller layers that keep only the chosen conv1 filters."""
    if prune_fraction <= 0:
        return
    keep = choose_keep(block.conv1, prune_fraction, mode, gen).to(block.conv1.weight.device)
    k = len(keep)
    c1, bn, c2 = block.conv1, block.bn1, block.conv2
    kw = {"device": c1.weight.device, "dtype": c1.weight.dtype}
    n1 = nn.Conv2d(c1.in_channels, k, c1.kernel_size, c1.stride, c1.padding, bias=False, **kw)
    n1.weight.copy_(c1.weight[keep])
    nbn = nn.BatchNorm2d(k, **kw)
    nbn.weight.copy_(bn.weight[keep]); nbn.bias.copy_(bn.bias[keep])
    nbn.running_mean.copy_(bn.running_mean[keep]); nbn.running_var.copy_(bn.running_var[keep])
    n2 = nn.Conv2d(k, c2.out_channels, c2.kernel_size, c2.stride, c2.padding, bias=False, **kw)
    n2.weight.copy_(c2.weight[:, keep])
    block.conv1, block.bn1, block.conv2 = n1, nbn, n2


SKIP_FRAGILE = {(2, 0), (3, 0)}      # most sensitive blocks in the Day 5 analysis (validation only)


def make_ratios(ratio, rule="uniform"):
    """uniform: same fraction in every block; skip: same, but SKIP_FRAGILE blocks are left unpruned."""
    return ratio if rule == "uniform" else {k: (0.0 if k in SKIP_FRAGILE else ratio) for k in BLOCKS}


def build_pruned(ratio, rule="uniform", mode="l1", seed=0, base="auto"):
    """Pruned ResNet-18 built from the teacher's weights (also how a saved pruned run is rebuilt before load_state_dict)."""
    from train import load_teacher
    teacher, _, _ = load_teacher(base)
    m = prune_resnet18(teacher, make_ratios(ratio, rule), mode, seed)
    for p in m.parameters():
        p.requires_grad_(True)           # load_teacher froze the copy
    return m


def prune_resnet18(model, ratios, mode="l1", seed=0):
    """Return a pruned deep copy. ratios: one float for every block, or dict {(layer, idx): fraction}."""
    m = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    for key in BLOCKS:
        r = ratios.get(key, 0.0) if isinstance(ratios, dict) else ratios
        prune_block_conv1(get_block(m, *key), r, mode, gen)
    return m


# ---------------------------------------------------------------- checks and sensitivity
def load_teacher_model():
    from train import load_teacher
    teacher, name, _ = load_teacher("auto")
    return teacher, name


def selftest():
    from profiling import count_flops, count_params, export_onnx, file_size_mb
    from train import val_accuracy
    from data import make_loaders
    teacher, name = load_teacher_model()
    x = torch.randn(8, 3, 64, 64, device="cuda")
    with torch.no_grad():
        ref = teacher(x)
    # 1. 0% prune is the identity
    same = prune_resnet18(teacher, 0.0).eval()
    with torch.no_grad():
        assert torch.equal(same(x), ref)
    print("test 1 PASS: 0% pruning leaves the network unchanged")
    # 2. equivalence: the physically smaller net == original with the removed conv1 filters cut off from conv2 (columns zeroed)
    # (float64 on CPU: on the GPU, TF32/cuDNN rounding alone gives ~1e-3 differences between any two equal networks)
    t64 = copy.deepcopy(teacher).cpu().double().eval()
    pruned = prune_resnet18(t64, 0.5).eval()
    masked = copy.deepcopy(t64).eval()
    for key in BLOCKS:
        blk = get_block(masked, *key)
        keep = set(choose_keep(blk.conv1, 0.5).tolist())
        drop = torch.tensor([i for i in range(blk.conv1.out_channels) if i not in keep])
        with torch.no_grad():
            blk.conv2.weight[:, drop] = 0
    x64 = x.cpu().double()
    with torch.no_grad():
        err = (pruned(x64) - masked(x64)).abs().max().item()
    assert err < 1e-9, err
    print(f"test 2 PASS: pruned 50% net equals the original with the removed channels zeroed (float64, max diff {err:.1e})")
    # 3. selection really keeps the largest l1 scores
    blk = get_block(teacher, 4, 1)
    keep = choose_keep(blk.conv1, 0.5)
    sc = filter_scores(blk.conv1).cpu()
    assert sc[keep].min() >= torch.sort(sc, descending=True).values[len(keep) - 1] - 1e-9
    print(f"test 3 PASS: layer4.1 keeps {len(keep)} of {blk.conv1.out_channels} filters, all with the largest l1 scores")
    # 4. parameters, FLOPs, ONNX size
    base_p, base_f = count_params(teacher), count_flops(teacher)
    out = ROOT / "results" / "prune_check"; out.mkdir(parents=True, exist_ok=True)
    export_onnx(teacher, out / "r18.onnx"); base_mb = file_size_mb(out / "r18.onnx")
    print(f"unpruned: {base_p:,} params, {base_f / 1e6:.1f} M FLOPs, {base_mb:.1f} MB")
    for r in (0.3, 0.5, 0.7):
        pm = prune_resnet18(teacher, r).eval()
        p, f = count_params(pm), count_flops(pm)
        export_onnx(pm, out / f"r18_p{int(r * 100)}.onnx"); mb = file_size_mb(out / f"r18_p{int(r * 100)}.onnx")
        assert p < base_p and f < base_f and mb < base_mb
        print(f"  prune {int(r * 100)}%: {p:,} params ({p / base_p:.0%}), {f / 1e6:.1f} M FLOPs ({f / base_f:.0%}), {mb:.1f} MB")
    print("test 4 PASS: params, FLOPs and ONNX size all drop")
    # 5. accuracy at 30% before fine-tuning: lower than the unpruned, far above random (14%)/majority (37%)
    teacher.cuda().eval()                               # profiling above moves the model to the CPU
    L = make_loaders(128, 0, 3)
    a0, a30 = val_accuracy(teacher, L["val"]), val_accuracy(prune_resnet18(teacher, 0.3), L["val"])
    print(f"test 5: validation accuracy unpruned {a0:.4f}, pruned 30% without retraining {a30:.4f}")
    assert 0.3683 < a30 <= a0 + 1e-6
    print("ALL PRUNING TESTS PASS")


def sensitivity():
    """Prune ONE block at a time (10..90%, no retraining), l1 vs random; accuracy on FER+ VALIDATION only."""
    import pandas as pd
    from train import val_accuracy
    from data import make_loaders
    teacher, name = load_teacher_model()
    L = make_loaders(128, 0, 3)
    base = val_accuracy(teacher, L["val"])
    rows = []
    for key in BLOCKS:
        for r in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            for mode in ("l1", "random"):
                accs = [val_accuracy(prune_resnet18(teacher, {key: r}, mode, seed=s), L["val"]) for s in (range(3) if mode == "random" else [0])]
                rows.append({"layer": key[0], "block": key[1], "ratio": r, "mode": mode, "val_acc": float(np.mean(accs))})
        print(f"  layer{key[0]}.{key[1]} done")
    df = pd.DataFrame(rows); df["drop"] = base - df.val_acc
    out = ROOT / "results"; (out / "figures").mkdir(exist_ok=True, parents=True)
    df.to_csv(out / "prune_sensitivity.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, mode in zip(axes, ("l1", "random")):
        for key in BLOCKS:
            d = df[(df.layer == key[0]) & (df.block == key[1]) & (df["mode"] == mode)]
            ax.plot(d.ratio * 100, d.val_acc * 100, marker="o", ms=3, label=f"layer{key[0]}.{key[1]}", ls="-" if key[1] == 0 else "--")
        ax.axhline(base * 100, color="k", lw=0.8); ax.set_title(f"one block pruned at a time, {mode} filters, no retraining")
        ax.set_xlabel("% of conv1 filters removed"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("FER+ validation accuracy (%)"); axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(out / "figures/prune_sensitivity.png", dpi=90)
    piv = df[df["mode"] == "l1"].pivot_table(index=["layer", "block"], columns="ratio", values="drop").mul(100).round(1)
    print(f"\nunpruned teacher {name}: validation accuracy {base:.4f}\naccuracy DROP in points (l1, one block at a time, no retraining):")
    print(piv.to_string())
    gap = (df[df["mode"] == "random"].set_index(["layer", "block", "ratio"]).val_acc - df[df["mode"] == "l1"].set_index(["layer", "block", "ratio"]).val_acc)
    print(f"\nl1 minus random accuracy, mean over all cells: {-gap.mean() * 100:+.2f} points (positive = l1 better)")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true"); p.add_argument("--sensitivity", action="store_true")
    a = p.parse_args()
    selftest() if a.selftest else sensitivity() if a.sensitivity else p.print_help()
