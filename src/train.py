"""Step 1.18: training script (plain cross-entropy for now; distillation and fine-tuning are added in later steps).

Recipe (plan section 5): AdamW, cosine learning-rate schedule, weight decay 1e-4, batch 128, up to 40 epochs,
early stopping on FER+ validation accuracy (patience 8). The best-validation checkpoint is kept.
Each run writes runs/<name>/: config.json, history.json, best.pt, logits/labels/metrics (evaluate_run), profile.json + model.onnx.

Usage:  python src/train.py --model mini_xception --seed 0
        python src/train.py --selftest
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import _finish, make_loaders
from evaluate import evaluate_run, predict_logits
from models import build_model, input_channels

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LR = {"mini_xception": 1e-3, "resnet18": 3e-4, "mbv2": 3e-4}   # pretrained models use the lower rate


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def kd_loss(student_logits, teacher_logits, y, T=4.0, alpha=0.5):
    """Hinton et al. 2015: alpha * T^2 * KL(softmax(teacher/T) || softmax(student/T)) + (1 - alpha) * CE(student, y).
    The T^2 factor keeps the soft-term gradients at the same scale when T changes."""
    soft = F.kl_div(F.log_softmax(student_logits / T, 1), F.softmax(teacher_logits / T, 1), reduction="batchmean")
    return alpha * T * T * soft + (1 - alpha) * F.cross_entropy(student_logits, y)


def compute_loss(logits, y, soft=None, method="ce", teacher_logits=None, T=4.0, alpha=0.5):
    if method == "ce":
        return F.cross_entropy(logits, y)
    if method == "kd":
        return kd_loss(logits, teacher_logits, y, T, alpha)
    raise NotImplementedError(method)


def load_teacher(run_name, device="cuda"):
    """Frozen teacher from runs/<run_name>/best.pt (name read from results/teacher.txt if run_name is 'auto')."""
    if run_name == "auto":
        run_name = (ROOT / "results" / "teacher.txt").read_text().strip()
    cfg = json.loads((ROOT / "runs" / run_name / "config.json").read_text())
    teacher = build_model(cfg["model"]).to(device)
    teacher.load_state_dict(torch.load(ROOT / "runs" / run_name / "best.pt"))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, run_name, input_channels(cfg["model"])


def teacher_forward(teacher, t_channels, x):
    """The loader gives the student's channel count; repeat the grey channel for a 3-channel teacher (same as the data pipeline)."""
    if x.shape[1] != t_channels:
        x = x.expand(-1, t_channels, -1, -1)
    with torch.no_grad():
        return teacher(x)


@torch.no_grad()
def val_accuracy(model, loader):
    model.eval()
    correct = n = 0
    for x, y, _ in loader:
        correct += (model(x).argmax(1) == y).sum().item(); n += len(y)
    return correct / n


def train(args):
    set_seed(args.seed)
    kd = args.method == "kd"
    pr = args.prune_ratio > 0
    if args.name:
        name = args.name
    elif pr:
        tag = f"{args.model}_p{round(args.prune_ratio * 100)}{args.prune_rule}{'' if args.prune_mode == 'l1' else '-' + args.prune_mode}"
        name = f"{tag}{'_scratch' if args.scratch else ''}_{'kd' if kd else 'ce'}_s{args.seed}"
    else:
        name = f"{args.model}_kd_T{args.T:g}_a{args.alpha:g}_s{args.seed}" if kd else f"{args.model}_base_s{args.seed}"
    run = ROOT / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    dev = "cuda"

    loaders = make_loaders(args.batch_size, args.seed, input_channels(args.model))
    if pr:                                   # pruned ResNet-18 from the teacher's weights (Day 6)
        from prune import build_pruned
        model = build_pruned(args.prune_ratio, args.prune_rule, args.prune_mode, args.seed, args.teacher).to(dev)
        if args.scratch:                     # control: same pruned architecture, random initialisation
            for mod in model.modules():
                if hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()
    else:
        model = build_model(args.model).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    lr = args.lr or DEFAULT_LR[args.model]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    cfg = {**vars(args), "name": name, "lr": lr, "params": n_params}
    if kd:
        teacher, t_name, t_ch = load_teacher(args.teacher)
        cfg["teacher"] = t_name
        print(f"distilling from {t_name} (T={args.T:g}, alpha={args.alpha:g})")
    print(f"run {name}: {n_params:,} params, lr {lr}, up to {args.epochs} epochs (patience {args.patience})")

    best, best_ep, hist, t0 = -1.0, -1, [], time.time()
    for ep in range(args.epochs):
        model.train()
        tot, nb, te = 0.0, 0, time.time()
        for x, y, soft in loaders["train"]:
            if kd:
                loss = compute_loss(model(x), y, method="kd", teacher_logits=teacher_forward(teacher, t_ch, x), T=args.T, alpha=args.alpha)
            else:
                loss = compute_loss(model(x), y, soft)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        va = val_accuracy(model, loaders["val"])
        hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_acc": va, "lr": opt.param_groups[0]["lr"], "sec": time.time() - te})
        flag = ""
        if va > best:
            best, best_ep, flag = va, ep, " *"
            torch.save(model.state_dict(), run / "best.pt")
        print(f"  epoch {ep + 1:2d}  loss {tot / nb:.4f}  val acc {va:.4f}  ({hist[-1]['sec']:.1f}s){flag}")
        if ep - best_ep >= args.patience:
            print(f"  early stop (no improvement for {args.patience} epochs)")
            break

    cfg.update({"best_val_acc": best, "best_epoch": best_ep + 1, "epochs_run": len(hist), "train_seconds": time.time() - t0,
                "gpu_mem_note": f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB"})
    model.load_state_dict(torch.load(run / "best.pt"))
    metrics = evaluate_run(model, loaders, run)
    if not args.no_profile:
        from profiling import profile_model
        shape = (1, input_channels(args.model), 64, 64)
        cfg["profile"] = profile_model(model, run, shape, name="model")
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    (run / "history.json").write_text(json.dumps(hist, indent=2))

    print(f"best val acc {best:.4f} at epoch {best_ep + 1}; {len(hist)} epochs in {cfg['train_seconds']:.0f}s")
    for sp, r in metrics.items():
        s = f"  {sp:13s} acc {r['full']['accuracy']:.4f}  macroF1 {r['full']['macro_f1']:.4f}  ECE {r['full']['ece']:.4f}"
        if "dedup" in r:
            s += f"  | dedup acc {r['dedup']['accuracy']:.4f}"
        print(s)
    return run


def selftest():
    """Plan check: the code can learn. Overfit 128 un-augmented training images; accuracy must reach >95%."""
    set_seed(0)
    L = make_loaders(128, 0, 1)
    tr = L["train"]
    x = _finish(tr.X[:128].float().div(255).unsqueeze(1), 1); y = tr.y[:128]
    model = build_model("mini_xception").cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(300):
        model.train()
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            print(f"  step {step:3d} loss {loss.item():.4f}")
    model.eval()
    with torch.no_grad():
        acc = (model(x).argmax(1) == y).float().mean().item()
    print(f"overfit-128 accuracy {acc:.3f} (need > 0.95) -> {'PASS' if acc > 0.95 else 'FAIL'}")
    assert acc > 0.95


def kd_tests():
    """Unit tests for kd_loss (plan S3.2) plus a check that the real teacher is frozen and agrees with its saved metrics."""
    torch.manual_seed(0)
    s = torch.randn(32, 7); t = torch.randn(32, 7); y = torch.randint(0, 7, (32,))
    # 1. alpha = 0 -> plain cross-entropy
    for T in (1.0, 4.0):
        assert torch.allclose(kd_loss(s, t, y, T, 0.0), F.cross_entropy(s, y)), "alpha=0 must equal CE"
    print("test 1 PASS: alpha=0 equals cross-entropy")
    # 2. student == teacher -> soft term is zero, so loss = (1 - alpha) * CE
    for T in (1.0, 2.0, 8.0):
        got = kd_loss(s, s.clone(), y, T, 0.7)
        assert torch.allclose(got, 0.3 * F.cross_entropy(s, y), atol=1e-6), "soft term must vanish when student == teacher"
    print("test 2 PASS: student = teacher gives ~0 soft loss")
    # 3. alpha = 1 with a different teacher is positive; T^2 keeps gradient scale similar across T
    g = []
    for T in (1.0, 4.0):
        sv = s.clone().requires_grad_(True)
        kd_loss(sv, t, y, T, 1.0).backward(); g.append(sv.grad.norm().item())
    assert min(g) > 0 and 0.2 < g[1] / g[0] < 5, f"T^2 scaling off: {g}"
    print(f"test 3 PASS: soft-term gradient norm T=1 {g[0]:.3f}, T=4 {g[1]:.3f} (same order, thanks to T^2)")
    # 4. real teacher: frozen, in eval mode, no grad to it, student receives gradient
    teacher, t_name, t_ch = load_teacher("auto")
    student = build_model("mini_xception").cuda()
    x = torch.randn(16, 1, 64, 64, device="cuda"); yy = torch.randint(0, 7, (16,), device="cuda")
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())
    before = [p.clone() for p in teacher.parameters()]
    tl = teacher_forward(teacher, t_ch, x)
    assert tl.shape == (16, 7) and not tl.requires_grad
    kd_loss(student(x), tl, yy, 4.0, 0.5).backward()
    assert all(p.grad is None for p in teacher.parameters()), "teacher must receive no gradients"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parameters()), "student must receive gradients"
    assert all(torch.equal(a, b) for a, b in zip(before, teacher.parameters()))
    print(f"test 4 PASS: teacher {t_name} frozen (eval, no grads), student gets gradients")
    # 5. teacher reproduces its saved validation accuracy through the training-time path (1-channel loader -> expanded)
    L = make_loaders(128, 0, 1)
    correct = n = 0
    for xb, yb, _ in L["val"]:
        correct += (teacher_forward(teacher, t_ch, xb).argmax(1) == yb).sum().item(); n += len(yb)
    saved = json.loads((ROOT / "runs" / t_name / "metrics.json").read_text())["val"]["full"]["accuracy"]
    print(f"test 5: teacher val acc via expand path {correct / n:.4f} vs saved {saved:.4f}")
    assert abs(correct / n - saved) < 1e-3
    print("ALL KD TESTS PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mini_xception")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--name", default=None)
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--method", choices=["ce", "kd"], default="ce")
    p.add_argument("--teacher", default="auto", help="run name under runs/, or 'auto' = results/teacher.txt")
    p.add_argument("--T", type=float, default=4.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--prune-ratio", type=float, default=0.0, help="fraction of conv1 filters removed per block (resnet18 only)")
    p.add_argument("--prune-rule", choices=["uniform", "skip"], default="uniform")
    p.add_argument("--prune-mode", choices=["l1", "random"], default="l1")
    p.add_argument("--scratch", action="store_true", help="control: train the pruned architecture from random init")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--kdtest", action="store_true")
    a = p.parse_args()
    if a.kdtest:
        kd_tests()
    else:
        selftest() if a.selftest else train(a)
