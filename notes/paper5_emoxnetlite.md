# Paper 5 — Momin et al., "Recognizing Facial Expressions in the Wild using Multi-Architectural Representations based Ensemble Learning with Distillation" (EmoXNet / EmoXNetLite, IEEE Access, arXiv:2106.16126). Skimmed Day 3.

**Problem and claim.** Real-time FER needs accuracy and efficiency. They build an ensemble (EmoXNet) and distil it into a lightweight student (EmoXNetLite) and claim both "generalize well on new data".

**Models.** EmoXNet: features from VGG16, DenseNet121, SE-ResNet34, SE-ResNet50/SE-ResNeXt50 blocks, global-average-pooled and concatenated, MLP meta-classifier head. EmoXNetLite: a "lightweight neural network" trained by distillation. The text gives no architecture, parameter count, FLOPs, size or latency for the student, even though efficiency is the stated goal.

**Data.** FER2013 with FER+ labels (~35,249 images, 7 classes) and RAF-DB single-label (15,339 RGB 100x100 images) resized to 48x48. They say models were trained "on both the datasets", so RAF-DB is trained on and tested on its own split. Train/val/test splits are not described.

**Recipe.** Nesterov SGD (momentum 0.9, lr 0.01, decay 1e-4), 100 epochs, batch 128, early stopping + LR scheduler on accuracy. Heavy augmentation (flips incl. vertical, rotation, shifts, shear, zoom), 10-step test-time augmentation. Distillation: cross-entropy with label smoothing 0.1 using the ensemble's soft output; cites Hinton for temperature, but no T or alpha values are reported and no T-by-alpha study is shown.

**Key numbers.** FER+: EmoXNet 85.07%, EmoXNetLite 82.07%. RAF-DB: EmoXNet 86.25%, EmoXNetLite 81.78% (abstract and text disagree on which dataset each number belongs to; Tables 1-2 say FER+ 85.07/86.25 and RAF-DB 82.07/81.78). Per-class F1: disgust and fear are lowest (FER+ 0.58-0.67 and 0.59-0.60; RAF-DB 0.47-0.50 and 0.58-0.70); happy/surprise/neutral highest. They attribute this to low support.

**Not tested.** Cross-dataset (train on one, test on the other); effect of compression on shift; pruning; quantization (listed as future work); size/latency; seeds or variance; whether duplicates between FER splits inflate FER+ accuracy.

**What I take.** (1) Soft-label KD from a stronger teacher gives a student within ~3 points of the ensemble, which matches what to expect from our grid. (2) Disgust/fear are the hardest classes, as in our baselines. (3) Their reported numbers are in-dataset and use stronger recipes (TTA, ensemble), so they are not comparable to our zero-shot RAF-DB figures.

**Related-work sentence.** EmoXNetLite shows that distilling an ensemble into a small FER model keeps most of its in-dataset accuracy, but it evaluates only same-dataset performance and never measures size, latency, or how compression changes behaviour on an unseen dataset, which is the gap this project addresses.

**Caveat.** I read the PDF pages as images; check the number/dataset mix-up in the abstract against the published version before citing exact figures.
