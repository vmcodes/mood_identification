# Extra 7 (method): range-balanced, contrast-robust training for per-tensor INT8 — PRE-REGISTRATION

Written and committed BEFORE any code for this experiment was run (the git commit time of this file is the evidence).

## Question
Can the two causes we found for the MobileNetV2 per-tensor INT8 loss (Section 4.12) be fixed by training, so that plain per-tensor INT8 post-training quantization
(ONNX Runtime, MinMax, 300 training images) loses (almost) nothing, on FER+ and on the unseen RAF-DB?

## Method (two parts, then both)
- **Part A, range-balanced weights.** Take the trained FP32 MobileNetV2 (BN folded, ReLU6 -> ReLU), apply cross-layer equalisation, then fine-tune briefly with the
  weights rounded to int8 with ONE scale per tensor inside the forward pass (straight-through gradient; weights only, no activation rounding).
- **Part B, contrast-robust training.** Train MobileNetV2 with a much wider contrast / brightness / blur augmentation than the standard +-20% (see below).
- **A+B.** Part A applied to the Part B model, with the wide augmentation also used during the fine-tune.
- Everything else as in the main study: FER+ train, ImageNet initialisation, seeds 0-2, same optimiser and schedule for training; validation = FER+ PublicTest only.

Wide augmentation (Part B), per training image: brightness gain U(0.5, 1.3); contrast scale U(0.6, 1.4) about the image mean; with probability 0.5 a Gaussian blur with sigma
in {0.5, 0.8, 1.2}; the standard flip / rotation / shift unchanged. The stress-test darkening (x0.3) is OUTSIDE the training range on purpose.

## Choices made on FER+ validation only
- Fine-tune learning rate: chosen from {3e-5, 1e-4, 3e-4} on seed 0, variant A, by validation accuracy under the simulated per-tensor weight rounding; then fixed for all seeds and variants.
- Fine-tune length: up to 10 epochs, the checkpoint with the best validation accuracy under the simulated rounding is kept.
- No hyper-parameter is chosen on any test set.

## Compared (all MobileNetV2, 3 seeds, real ONNX Runtime INT8)
plain per-tensor PTQ (existing `mbv2_base`), equalisation only (existing `cle_mbv2_eq`), per-channel PTQ (existing, the reference to reach), Part A, Part B, A+B.

## Success criterion (fixed now)
Primary metric = loss = FP32 accuracy minus INT8 accuracy of the SAME model (ONNX Runtime FP32 vs per-tensor INT8), mean over the 3 seeds.
The method **succeeds** if A+B (or A or B) meets ALL of:
1. mean loss on FER+ test <= 0.5 points;
2. mean loss on RAF-DB test <= 1.0 point;
3. its FP32 FER+ test accuracy is within 0.5 points of the plain baseline's (82.1%), i.e. >= 81.6%.
**Partial success:** conditions 1 and 3 met but not 2 (or the reverse), or a clear improvement over equalisation-only that misses the thresholds.
**Failure:** otherwise. Results are reported whichever way it falls.

## Secondary measures (reported, not part of the criterion)
Loss on the stress-test corruptions (dark x0.3, blur, noise, JPEG, occlusion) of FER+ test; absolute INT8 accuracy on FER+ and RAF-DB against plain per-tensor and per-channel PTQ;
FP32 accuracy on RAF-DB; seed spread. Differences are described as real only if consistent across the 3 seeds.

## Not claimed in advance
No claim that the parts are new individually (quantization-aware training, range regularisation and augmentation are known); the contribution, if any, is the diagnosis-driven combination
and its ablation under dataset shift.
