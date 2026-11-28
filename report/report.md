# What Compression Costs Facial-Expression Models Under Dataset Shift: Distillation, Pruning and INT8 Quantization on FER+ and RAF-DB

**Vedang Mangrulkar, Madina Gowtham Kumar** · Supervisor: Prof. Rina Maiti · November 2026

<!-- Source of the numbers: results/*.csv via src/build_report.py (edit this file, not report.md). -->

## Abstract
Facial-expression models are compressed for edge devices and then judged on the dataset they were trained on. We ask whether distillation, ℓ1 filter pruning and INT8 quantization change accuracy on an *unseen* dataset more than on the training dataset. We train ResNet-18, MobileNetV2 and Mini-Xception on FER+ (three seeds, de-duplicated evaluation) and test them zero-shot on RAF-DB, with paired-bootstrap intervals, per-class recall and calibration. Pruning ResNet-18 by half, distilling and quantizing it shrinks it from 44.7 MB and 4.14 ms to 6.3 MB and 0.61 ms on one CPU thread, with FER+ accuracy 83.7% (baseline 83.0%) and RAF-DB accuracy 67.4% (baseline 67.2%). Across all pruned and quantized ResNet-18 models the shift gap stays within noise. The exceptions are specific: per-tensor INT8 hurts MobileNetV2 more on RAF-DB (-3.60 points) than on FER+ (-1.98), consistent with depthwise weight ranges of up to 1,640×, and distillation narrows MobileNetV2's gap (-1.43 points). Surprise, disgust and fear fail on RAF-DB for every model, and temperature scaling fitted on FER+ only partly repairs calibration under shift. Repeating the study in the reverse direction (train on RAF-DB, test on FER+) confirms that pruning, distillation and ResNet-18 quantization leave the gap unchanged, but shows that the extra INT8 damage to MobileNetV2 follows the RAF-DB images rather than the unseen role: the gap change reverses sign, and the larger loss on RAF-DB appears in both directions. Four further tests show that the MobileNetV2 loss comes mainly from rounding the weights with one scale per tensor, that equalising the weight ranges removes only part of it, that the choice of calibration images is irrelevant, and that RAF-DB's lower sharpness and contrast, rather than its being unseen, explain why it loses more there. A training recipe built on these findings (equalise the weight ranges, fine-tune with per-tensor weight rounding in the loop, and train with a wide contrast and blur range) removes the per-tensor loss: it meets a success criterion fixed in advance, with 0.0 points lost on FER+ and 0.4 on RAF-DB, as accurate as the FP32 baseline at a quarter of the size.
## 1 Introduction
Facial-expression recognition (FER) is useful on phones, robots and embedded cameras, where model size, latency and memory matter. Three compression techniques are standard: *distillation* (a small model learns from a large one), *pruning* (deleting weak filters) and *quantization* (storing numbers in 8 bits). Papers that apply them to FER typically report accuracy on the same dataset the model was trained on (Arriaga et al., 2017; Momin et al.; Paper 6). A deployed model, however, sees faces from other cameras, lighting and populations, and FER datasets differ strongly in how they were collected and labelled (Georgiou et al., 2026). What compression does to a model's behaviour on such *unseen* data is rarely measured.

We study this with a controlled, laptop-scale benchmark. Models are trained on FER+ and tested on its held-out split and, zero-shot, on RAF-DB. The **shift gap**, FER+ test accuracy minus RAF-DB accuracy, summarises how much a model loses when the data change; our research questions are (RQ1) does compression widen the shift gap, for which technique and by how much; (RQ2) which emotions break first; and (RQ3) how do size, latency, accuracy and calibration trade off, and which combination is best for a given need.

**Contributions.** (1) A benchmark of distillation, ℓ1 pruning, INT8 quantization and their combinations on three model families, with three seeds, a de-duplicated FER+ evaluation, saved logits, and an idle-machine CPU latency protocol. (2) A shift-gap analysis with paired-bootstrap confidence intervals, per-class recall and confusions, and calibration with temperature scaling; including two controls (random filters, training the pruned architecture from scratch). (3) An explanation of the one clear quantization failure (per-tensor INT8 on MobileNetV2) from measured channel weight ranges, tested with simulated quantization, weight equalisation, calibration-domain and input-property experiments, (4) a training recipe, derived from that diagnosis and evaluated against a pre-registered criterion with a full ablation, that removes the per-tensor loss, and a short recipe that states only what the numbers support.
## 2 Related Work

**Accuracy-focused and lightweight FER.** Deep facial-expression recognition has moved from handcrafted features through CNNs to attention, vision-language and foundation-model approaches; Georgiou et al. (2026) organise this literature along seven axes and list annotation cost, label noise, demographic shift and long-tailed data as recurring bottlenecks. For efficient models, Arriaga et al. (2017) propose the Mini-Xception, a fully convolutional network with depthwise-separable convolutions and about 60,000 parameters, designed for real-time use; we use it as the smallest of our three models. The survey also names compact backbones and distilled students (for example EmotiEffNets and LibreFace) without compression-versus-shift results.

**Distillation.** Hinton et al. (2015) train a small model on the temperature-softened outputs of a larger one. For FER, Momin et al. (EmoXNetLite) distil a multi-architecture ensemble into a lightweight student and report FER+ and RAF-DB accuracy of about 82% for the student, but each dataset is trained and tested on its own split, no distillation temperature or weight is reported, and neither model size nor latency is measured. Lee et al. (2023) distil EmoNet into MobileNetV2 and EfficientFormer on AffectNet with a teacher-bounded loss for continuous valence and arousal (teacher weight 0.3) and report accuracy losses of about 1.4 to 1.6 points against 4 to 57 times less computation, but they use a single dataset and test neither pruning, quantization nor an unseen dataset. We do not reproduce the regression part, since FER+ and RAF-DB have no valence or arousal labels.

**Pruning and quantization.** Li et al. (2017) remove whole convolutional filters ranked by their ℓ1 norm and fine-tune, and find that some layers are far more sensitive than others; we reproduce that sensitivity analysis on ResNet-18. Jacob et al. (2018) quantize weights and activations to 8-bit integers and observe that depthwise-separable networks such as MobileNet lose accuracy under a single per-layer scale because channel weight ranges differ greatly; we test this with per-channel and per-tensor scales and measure the weight ranges directly. We found no prior FER study that combines the three techniques and measures their effect on an unseen dataset.

**The gap.** Prior FER compression work reports accuracy on the dataset the model was trained on. Whether compression changes behaviour on a *different* dataset, which classes break first, and how calibration changes, is the question this paper measures. Calibration is quantified with the expected calibration error and temperature scaling (Guo et al., 2017).

## 3 Method

### 3.1 Datasets and label mapping
**FER+** (Barsoum et al., 2016) provides crowd-sourced votes for the FER2013 images (Goodfellow et al., 2013). We take the class with the most votes among our seven classes (0 neutral, 1 happy, 2 surprise, 3 sad, 4 angry, 5 disgust, 6 fear) and drop images whose winning label is contempt, unknown or not-a-face, and images with tied votes: 33,500 of 35,887 images remain. We use the official splits: Training 26,778, PublicTest 3,372 (**validation**) and PrivateTest 3,350 (**test**). All choices (checkpoints, hyper-parameters, pruning rule, quantization setting, teacher) are made on the validation set only. Because FER2013 contains near-identical images across splits, we flag every validation/test image that also appears in Training (259 of 3,372, 7.7%, and 274 of 3,350, 8.2%; all with the same label) and report accuracy on the full set and on the **de-duplicated** subset. Always predicting *neutral* scores 36.8% on validation and 34.8% on test.

**RAF-DB** (Li et al., 2017) single-label subset, Kaggle mirror, 15,339 aligned 100×100 colour crops (12,271 train / 3,068 test). **No model is trained on RAF-DB**: its test split is a zero-shot, cross-dataset test. Folder labels map to our classes as 1 surprise→2, 2 fear→6, 3 disgust→5, 4 happy→1, 5 sad→3, 6 angry→4, 7 neutral→0, verified by viewing sample images per folder. RAF-DB is used under its non-commercial academic licence and is not redistributed.

**Shift gap.** We define it as FER+ test accuracy minus RAF-DB test accuracy. A compressed model "widens the gap" if this difference grows relative to its uncompressed counterpart.

### 3.2 Pre-processing and training
Images are grey-scale 48×48 (RAF-DB converted from colour), resized to 64×64 with antialiased bilinear interpolation and scaled to [−1, 1]. ResNet-18 and MobileNetV2 receive the grey channel repeated three times; Mini-Xception receives one channel. The pipeline is identical for every model and both datasets. Training images are augmented on the GPU (horizontal flip, rotation ±10°, shift ±4 px, brightness and contrast ±20%); evaluation images are not.

All runs use AdamW (weight decay 1e-4), cosine learning-rate decay, batch size 128, up to 40 epochs, early stopping with patience 8 on validation accuracy, and the checkpoint with the best validation accuracy. Learning rate is 3e-4 for the ImageNet-initialised ResNet-18 and MobileNetV2 and 1e-3 for Mini-Xception (random initialisation). Baselines use cross-entropy on the majority label. Every configuration is run with seeds 0, 1 and 2; we report mean ± sample standard deviation. For every run we save the raw logits on validation, FER+ test and RAF-DB test, so any metric can be recomputed.

### 3.3 Models
ResNet-18 (11.18 M parameters), MobileNetV2 (2.23 M, depthwise-separable) and Mini-Xception (56,951 learned parameters, 10.8 M FLOPs at 64×64), all with a 7-class head. The **teacher** is the ResNet-18 run with the highest validation accuracy among the three baseline seeds.

### 3.4 Knowledge distillation
The student loss is α·T²·KL(softmax(t/T) ‖ softmax(s/T)) + (1−α)·CE(s, y) (Hinton et al., 2015), where t and s are teacher and student logits on the same augmented batch and the teacher is frozen. For MobileNetV2 and Mini-Xception we ran a grid over T ∈ {1, 2, 4, 8} and α ∈ {0.3, 0.5, 0.7} with seed 0 and selected one setting per student by validation accuracy: T = 4, α = 0.7 for MobileNetV2 and T = 2, α = 0.3 for Mini-Xception. The grid is flat (about 0.8 points of validation spread from a single seed), so the selection is weak evidence; the chosen settings are then run with three seeds.

### 3.5 Structured pruning
Following Li et al. (2017), we prune convolutional filters of the *first* convolution in each of ResNet-18's eight residual blocks: filters are ranked by the sum of absolute weights (ℓ1), the weakest fraction is removed together with the matching batch-norm channels and the matching input channels of the block's second convolution. Block outputs and skip connections are left untouched. A per-block sensitivity analysis (prune one block at a time from 10% to 90%, no fine-tuning, validation accuracy) identified `layer2.0` and `layer3.0` as fragile. We compare a **uniform** rule (30%, 50% or 70% in every block) with a **skip** rule that applies 50% to all blocks except those two. Pruned models are fine-tuned for up to 15 epochs (learning rate 1e-4, patience 5) with either cross-entropy (CE) or distillation from the unpruned teacher (T = 4, α = 0.5, not tuned). Two controls isolate what matters in Li et al.'s recipe: (i) **random filters** instead of ℓ1-ranked ones, and (ii) the same 50% architecture **trained from random initialisation** with distillation (lr 1e-3, up to 40 epochs, patience 8; a longer schedule because it starts from scratch). Pruning is verified exactly: with float64 on CPU, the pruned network equals the original with the removed filters zeroed to 5e-15.

### 3.6 INT8 post-training quantization
Each FP32 model is exported to ONNX (batch 1) and quantized with ONNX Runtime static quantization in QDQ format: int8 weights, uint8 activations, MinMax calibration on 300 randomly chosen, un-augmented **training** images (the subset depends on the run's seed). We compare per-channel and per-tensor weight scales. INT8 accuracy is compared with the same model's FP32 ONNX version run in ONNX Runtime, which reproduces the PyTorch predictions (≥ 99.94% prediction agreement, accuracy within 0.03 points). We also measure each depthwise convolution's channel weight range (largest ÷ smallest per-channel max |w| of the batch-norm-folded weights).

### 3.7 Combined pipelines
**A**: ResNet-18 → prune 50% (skip rule) → KD fine-tune → INT8 (A′ uses the uniform rule). **B**: MobileNetV2 trained with KD → INT8. **C**: Mini-Xception trained with KD → INT8. **Order check**: the 50% architecture trained from scratch with KD, then INT8, against prune → fine-tune → INT8. All use seeds 0–2 end to end.

### 3.8 Metrics and latency protocol
Accuracy, macro-F1, per-class recall, expected calibration error (15 equal-width confidence bins), parameters, FLOPs (fvcore, one multiply-add counted as one FLOP, input 64×64), ONNX file size, and **CPU latency**: ONNX Runtime, batch 1, 1 thread, 50 warm-up and 500 timed runs, median of three repeats, on an otherwise idle Intel i7-11800H laptop (Windows 11; training on an RTX 3050 Laptop 4 GB GPU). To test whether a change is real we use (i) a **paired bootstrap** (1,000 resamples of the test images, FER+ and RAF-DB resampled independently, models averaged over their three seeds) giving a 95% percentile interval for the difference between a compressed model and its family's FP32 baseline, and (ii) the standard deviation across seeds of that paired difference; we call a change *real* when the interval excludes zero, and note when it also exceeds two seed standard deviations. The bootstrap covers test-set sampling; with three seeds, training randomness is only roughly captured.

## 4 Experiments and Results

### 4.1 Baselines
| Model | Params | FLOPs (M) | Size (MB) | Latency (ms) | FER+ acc | FER+ acc, de-dup. | FER+ macro-F1 | RAF-DB acc | RAF-DB macro-F1 | Shift gap | ECE FER+ / RAF-DB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-18 | 11,180,103 | 148.5 | 44.7 | 4.14 | 83.0 ± 0.1 | 81.7 ± 0.1 | 73.0 ± 0.9 | 67.2 ± 0.4 | 46.2 ± 0.8 | 15.8 ± 0.5 | 0.106 / 0.250 |
| MobileNetV2 | 2,232,839 | 25.6 | 8.9 | 0.64 | 82.0 ± 0.4 | 81.2 ± 0.4 | 70.6 ± 3.8 | 64.5 ± 0.7 | 42.6 ± 1.6 | 17.6 ± 1.1 | 0.082 / 0.241 |
| Mini-Xception | 56,951 | 10.8 | 0.23 | 0.31 | 78.5 ± 0.6 | 77.8 ± 0.4 | 64.1 ± 1.6 | 66.3 ± 0.5 | 44.4 ± 1.0 | 12.2 ± 0.4 | 0.035 / 0.152 |

*Table 1. Baselines (mean ± std over 3 seeds).* ResNet-18 reaches 83.0% on FER+ (de-duplicated: 81.7%) but only 67.2% on the unseen RAF-DB, a shift gap of 15.8 points. MobileNetV2 has a larger gap (17.6 points) and Mini-Xception, the weakest model on FER+, the smallest (12.2). De-duplication lowers FER+ accuracy by about one point for every model; the de-duplicated accuracies of all models are in `master_results.csv` (`ferplus_acc_dedup`), while the shift gap in this paper is computed on the full test set. Fig. 1 shows that on RAF-DB all models keep neutral and happy at about 0.9 recall but collapse on surprise (≈0.2), disgust (≈0.02) and fear (≈0.1), which is a dataset effect common to all models rather than something compression introduces.

![Baseline per-class recall](../results/figures/baseline_per_class_recall.png)
*Figure 1. Per-class recall of the baselines on FER+ and RAF-DB.*

### 4.2 Knowledge distillation
| Model | Validation acc | FER+ acc | FER+ acc, de-dup. | RAF-DB acc | Shift gap | ECE FER+ / RAF-DB |
|---|---|---|---|---|---|---|
| MobileNetV2 | 83.3 ± 0.1 | 82.0 ± 0.4 | 81.2 ± 0.4 | 64.5 ± 0.7 | 17.6 ± 1.1 | 0.082 / 0.241 |
| MobileNetV2 + KD (T=4, α=0.7) | 84.3 ± 0.4 | 83.2 ± 0.5 | 82.2 ± 0.4 | 67.0 ± 0.4 | 16.2 ± 0.9 | 0.101 / 0.253 |
| Mini-Xception | 80.3 ± 0.5 | 78.5 ± 0.6 | 77.8 ± 0.4 | 66.3 ± 0.5 | 12.2 ± 0.4 | 0.035 / 0.152 |
| Mini-Xception + KD (T=2, α=0.3) | 81.2 ± 0.2 | 79.6 ± 0.6 | 78.8 ± 0.8 | 66.8 ± 0.6 | 12.8 ± 1.2 | 0.068 / 0.186 |

*Table 2. Baselines and distilled students.* Distillation raises FER+ accuracy of both students by about one point (MobileNetV2 +1.15, Mini-Xception +1.02 points). On the unseen dataset the effect differs: MobileNetV2 improves by +2.58 points, so its shift gap changes by -1.43 points (95% CI [-2.42, -0.44], real), whereas Mini-Xception improves by +0.47 points and its gap change (+0.56, CI [-0.40, +1.51]) is not distinguishable from zero. Distillation increases ECE for both students on both datasets, and does not rescue surprise, disgust or fear on RAF-DB.

### 4.3 Structured pruning
![Pruning sensitivity per block](../results/figures/prune_sensitivity.png)
*Figure 2. Validation accuracy drop when one block is pruned (ℓ1 vs random filters, no fine-tuning).* `layer2.0` is by far the most fragile block (about 6.9 points lost at 30%); `layer3.1` and `layer4.0` tolerate heavy pruning. ℓ1 ranking beats random selection by about 1.4 points on average before fine-tuning.

| Model | Params (M) | FLOPs (M) | Latency (ms) | Validation acc | FER+ acc | RAF-DB acc | Shift gap |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 11.18 | 148 | 4.14 | 84.5 ± 0.3 | 83.0 ± 0.1 | 67.2 ± 0.4 | 15.8 ± 0.5 |
| prune 30%, CE | 7.88 | 108 | 3.29 | 84.0 ± 0.1 | 83.0 ± 0.4 | 67.0 ± 0.4 | 16.0 ± 0.1 |
| prune 30%, KD | 7.88 | 108 | 3.29 | 84.4 ± 0.1 | 83.7 ± 0.2 | 67.1 ± 0.4 | 16.6 ± 0.6 |
| prune 50%, CE | 5.69 | 80 | 1.76 | 83.0 ± 0.0 | 82.4 ± 0.4 | 66.8 ± 0.6 | 15.6 ± 0.6 |
| prune 50%, KD | 5.69 | 80 | 1.81 | 83.5 ± 0.1 | 83.3 ± 0.1 | 67.2 ± 0.1 | 16.2 ± 0.2 |
| prune 50% (skip), CE | 6.24 | 94 | 2.15 | 84.0 ± 0.2 | 82.8 ± 0.1 | 66.9 ± 0.2 | 15.9 ± 0.3 |
| prune 50% (skip), KD | 6.24 | 94 | 2.19 | 84.5 ± 0.2 | 83.8 ± 0.3 | 67.4 ± 0.2 | 16.4 ± 0.2 |
| prune 70%, CE | 3.49 | 52 | 1.43 | 80.9 ± 0.3 | 80.5 ± 0.4 | 65.5 ± 0.4 | 14.9 ± 0.8 |
| prune 70%, KD | 3.49 | 52 | 1.45 | 81.7 ± 0.2 | 81.2 ± 0.2 | 65.8 ± 0.4 | 15.4 ± 0.6 |
| 50% random filters, KD (control) | 5.69 | 80 | 1.80 | 83.9 ± 0.3 | 82.4 ± 0.4 | 66.5 ± 0.8 | 15.9 ± 0.6 |
| 50% architecture from scratch, KD (control) | 5.69 | 80 | 1.83 | 83.9 ± 0.0 | 83.3 ± 0.3 | 68.8 ± 0.5 | 14.5 ± 0.3 |

*Table 3. Pruned ResNet-18 after fine-tuning, and the two controls (3 seeds each).* Pruning 50% of the filters in every block leaves 80 M of the original 148 M FLOPs and cuts CPU latency from 4.14 ms to 1.81 ms, with no measurable accuracy loss on either dataset; 70% pruning costs about two points on both. KD fine-tuning beats CE fine-tuning in all four paired comparisons (by 0.7 to 0.9 points on FER+). **None of the eight pruned configurations changes the shift gap beyond noise**: all bootstrap intervals include zero (Table 6). The controls are informative: random filter selection is about one point worse on FER+ than ℓ1 selection at equal size, but the 50% architecture trained from scratch with distillation matches the fine-tuned model on FER+ and is *better* on RAF-DB (68.8% vs 67.2%; gap change -1.30, CI [-2.48, -0.17]). We therefore could not reproduce an advantage of inheriting the pruned weights; the scratch run trains longer (up to 40 vs 15 epochs), which Section 4.10 controls for.

### 4.4 INT8 quantization
| Model | Size (MB) | Latency (ms) | FER+ test acc (%) | RAF-DB acc (%) | Shift gap (pts) | ECE RAF-DB |
|---|---|---|---|---|---|---|
| ResNet-18 | 44.7 | 4.14 | 83.0 ± 0.1 | 67.2 ± 0.4 | 15.8 ± 0.5 | 0.250 |
| ResNet-18 → INT8 per-channel | 11.3 | 0.87 | 83.1 ± 0.0 | 67.1 ± 0.5 | 15.9 ± 0.5 | 0.251 |
| ResNet-18 → INT8 per-tensor | 11.2 | 0.86 | 82.9 ± 0.1 | 67.1 ± 0.3 | 15.8 ± 0.2 | 0.251 |
| prune 50% (skip), KD | 24.9 | 2.19 | 83.8 ± 0.3 | 67.4 ± 0.2 | 16.4 ± 0.2 | 0.244 |
| prune 50% (skip), KD → INT8 per-channel | 6.3 | 0.61 | 83.7 ± 0.1 | 67.4 ± 0.2 | 16.3 ± 0.2 | 0.243 |
| MobileNetV2 | 8.9 | 0.64 | 82.0 ± 0.4 | 64.5 ± 0.7 | 17.6 ± 1.1 | 0.241 |
| MobileNetV2 → INT8 per-channel | 2.6 | 0.39 | 81.9 ± 0.4 | 63.1 ± 1.4 | 18.8 ± 1.4 | 0.256 |
| MobileNetV2 → INT8 per-tensor | 2.4 | 0.36 | 80.1 ± 0.5 | 60.9 ± 2.1 | 19.2 ± 1.7 | 0.278 |
| MobileNetV2 + KD (T=4, α=0.7) | 8.9 | 0.64 | 83.2 ± 0.5 | 67.0 ± 0.4 | 16.2 ± 0.9 | 0.253 |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-channel | 2.6 | 0.38 | 82.9 ± 0.5 | 66.3 ± 0.4 | 16.6 ± 0.9 | 0.258 |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-tensor | 2.4 | 0.36 | 81.0 ± 1.7 | 62.5 ± 1.8 | 18.4 ± 0.7 | 0.296 |
| Mini-Xception | 0.23 | 0.31 | 78.5 ± 0.6 | 66.3 ± 0.5 | 12.2 ± 0.4 | 0.152 |
| Mini-Xception → INT8 per-channel | 0.12 | 0.62 | 78.9 ± 0.5 | 66.2 ± 0.8 | 12.7 ± 0.3 | 0.153 |
| Mini-Xception → INT8 per-tensor | 0.11 | 0.61 | 78.7 ± 0.4 | 66.0 ± 0.6 | 12.7 ± 0.4 | 0.153 |
| Mini-Xception + KD (T=2, α=0.3) | 0.23 | 0.32 | 79.6 ± 0.6 | 66.8 ± 0.6 | 12.8 ± 1.2 | 0.186 |
| Mini-Xception + KD (T=2, α=0.3) → INT8 per-channel | 0.12 | 0.62 | 79.4 ± 0.7 | 66.5 ± 0.5 | 12.9 ± 1.1 | 0.187 |
| Mini-Xception + KD (T=2, α=0.3) → INT8 per-tensor | 0.11 | 0.61 | 79.6 ± 0.6 | 66.6 ± 0.6 | 13.1 ± 1.2 | 0.185 |

*Table 4. FP32 and INT8 versions of four model families (INT8 vs the same model's PyTorch FP32 numbers).* INT8 with per-channel scales shrinks every model by 2–4× and leaves ResNet-18 and its pruned variants unchanged (all differences within about 0.2 points, gap change for ResNet-18 +0.16, CI [-0.15, +0.48]). CPU latency of ResNet-18 falls from 4.14 ms to 0.87 ms. MobileNetV2 is the fragile model: with per-channel scales its accuracy changes by -1.34 points on RAF-DB but only -0.15 on FER+ (gap change +1.19, CI [+0.65, +1.74]); with per-tensor scales it changes by -1.98 (FER+) and -3.60 (RAF-DB) points (gap change +1.62, CI [+0.75, +2.55]), mostly in sad, angry and happy recall. Mini-Xception shows no per-tensor penalty and INT8 is *slower* on this CPU (0.31 ms FP32 vs 0.62 ms INT8), because quantize/dequantize overhead dominates a 10 M-FLOP network.

![Weight range per channel](../results/figures/weight_range_hist.png)
*Figure 3. Ratio of the largest to the smallest per-channel max |w| per layer.* Eight of MobileNetV2's seventeen depthwise layers have ratios above 100× (up to 1,640×), against at most 3× in Mini-Xception's depthwise layers; this matches the explanation of Jacob et al. (2018) for the per-tensor failure. (ResNet-18's first convolution has near-zero filters after batch-norm folding, which makes its raw ratio meaningless and puts it off the right edge of the plot. Three of its other ordinary convolutions also exceed 100×, up to about 1,000×, yet per-tensor INT8 does not hurt ResNet-18 (Table 4). A large ratio alone therefore does not predict failure: the failure we observe is in the depthwise layers of a network that has many of them with large ratios, and we did not test layer by layer which of the eight matter.) On MobileNetV2, five random calibration subsets, 100/300/500 calibration images and the MinMax, percentile and entropy calibrators all change FER+ accuracy by no more than about 0.2 points, so calibration is not the cause of the loss.

### 4.5 Combined pipelines
| Model | Size (MB) | Latency (ms) | FER+ test acc (%) | RAF-DB acc (%) | Shift gap (pts) | ECE RAF-DB |
|---|---|---|---|---|---|---|
| A: ResNet-18 baseline | 44.7 | 4.14 | 83.0 ± 0.1 | 67.2 ± 0.4 | 15.8 ± 0.5 | 0.250 |
| A: + prune 50% (skip) + KD fine-tune | 24.9 | 2.19 | 83.8 ± 0.3 | 67.4 ± 0.2 | 16.4 ± 0.2 | 0.244 |
| A: + INT8 | 6.3 | 0.61 | 83.7 ± 0.1 | 67.4 ± 0.2 | 16.3 ± 0.2 | 0.243 |
| A′: + prune 50% (uniform) + KD fine-tune | 22.7 | 1.81 | 83.3 ± 0.1 | 67.2 ± 0.1 | 16.2 ± 0.2 | 0.247 |
| A′: + INT8 | 5.8 | 0.55 | 83.2 ± 0.2 | 67.2 ± 0.0 | 16.1 ± 0.2 | 0.247 |
| Order check: 50% architecture from scratch, KD | 22.7 | 1.83 | 83.3 ± 0.3 | 68.8 ± 0.5 | 14.5 ± 0.3 | 0.228 |
| Order check: + INT8 | 5.8 | 0.55 | 83.3 ± 0.3 | 69.0 ± 0.3 | 14.3 ± 0.1 | 0.227 |
| B: MobileNetV2 baseline | 8.9 | 0.64 | 82.0 ± 0.4 | 64.5 ± 0.7 | 17.6 ± 1.1 | 0.241 |
| B: + KD | 8.9 | 0.64 | 83.2 ± 0.5 | 67.0 ± 0.4 | 16.2 ± 0.9 | 0.253 |
| B: + INT8 per-channel | 2.6 | 0.38 | 82.9 ± 0.5 | 66.3 ± 0.4 | 16.6 ± 0.9 | 0.258 |
| C: Mini-Xception baseline | 0.23 | 0.31 | 78.5 ± 0.6 | 66.3 ± 0.5 | 12.2 ± 0.4 | 0.152 |
| C: + KD | 0.23 | 0.32 | 79.6 ± 0.6 | 66.8 ± 0.6 | 12.8 ± 1.2 | 0.186 |
| C: + INT8 per-channel | 0.12 | 0.62 | 79.4 ± 0.7 | 66.5 ± 0.5 | 12.9 ± 1.1 | 0.187 |

*Table 5. Stage-by-stage results of pipelines A, A′, B, C and the order check.* Pipeline A reduces ResNet-18 from 44.7 MB and 4.14 ms to 6.3 MB and 0.61 ms while FER+ accuracy changes from 83.0% to 83.7% and RAF-DB from 67.2% to 67.4%. Pipelines B and C keep their distillation gains through INT8 with per-channel scales. Training the 50% architecture from scratch with distillation and then quantizing gives the best RAF-DB accuracy of the ResNet family (69.0%).

### 4.6 The shift gap
| Model (vs its family's FP32 baseline) | Δ FER+ acc (pts) | Δ RAF-DB acc (pts) | Δ shift gap [95% CI] | CI excludes 0 | > 2 × seed std |
|---|---|---|---|---|---|
| MobileNetV2 → INT8 per-channel | -0.15 | -1.34 | +1.19 [+0.65, +1.74] | yes | no |
| MobileNetV2 → INT8 per-tensor | -1.98 | -3.60 | +1.62 [+0.75, +2.55] | yes | yes |
| MobileNetV2 + KD (T=4, α=0.7) | +1.15 | +2.58 | -1.43 [-2.42, -0.44] | yes | yes |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-channel | +0.90 | +1.88 | -0.98 [-1.94, +0.04] | no | yes |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-tensor | -1.05 | -1.90 | +0.85 [-0.19, +1.85] | no | no |
| Mini-Xception → INT8 per-channel | +0.32 | -0.14 | +0.46 [+0.08, +0.86] | yes | no |
| Mini-Xception → INT8 per-tensor | +0.13 | -0.30 | +0.44 [+0.03, +0.83] | yes | no |
| Mini-Xception + KD (T=2, α=0.3) | +1.02 | +0.47 | +0.56 [-0.40, +1.51] | no | no |
| Mini-Xception + KD (T=2, α=0.3) → INT8 per-channel | +0.86 | +0.20 | +0.66 [-0.22, +1.58] | no | no |
| Mini-Xception + KD (T=2, α=0.3) → INT8 per-tensor | +1.09 | +0.26 | +0.83 [-0.11, +1.81] | no | no |
| ResNet-18 → INT8 per-channel | +0.03 | -0.13 | +0.16 [-0.15, +0.48] | no | no |
| ResNet-18 → INT8 per-tensor | -0.17 | -0.18 | +0.01 [-0.37, +0.40] | no | no |
| prune 30%, CE | -0.02 | -0.26 | +0.24 [-0.75, +1.21] | no | no |
| prune 30%, CE → INT8 per-channel | -0.12 | -0.34 | +0.23 [-0.73, +1.15] | no | no |
| prune 30%, KD | +0.67 | -0.11 | +0.78 [-0.19, +1.69] | no | no |
| prune 30%, KD → INT8 per-channel | +0.60 | -0.31 | +0.92 [+0.00, +1.83] | yes | no |
| prune 50% (skip), CE | -0.18 | -0.30 | +0.12 [-0.94, +1.11] | no | no |
| prune 50% (skip), CE → INT8 per-channel | -0.15 | -0.37 | +0.22 [-0.84, +1.21] | no | no |
| prune 50% (skip), KD | +0.77 | +0.21 | +0.56 [-0.46, +1.54] | no | no |
| prune 50% (skip), KD → INT8 per-channel | +0.67 | +0.20 | +0.47 [-0.55, +1.41] | no | no |
| 50% random filters, KD (control) | -0.61 | -0.71 | +0.10 [-0.76, +0.96] | no | no |
| 50% random filters, KD (control) → INT8 per-channel | -0.80 | -0.59 | -0.21 [-1.07, +0.63] | no | no |
| prune 50%, CE | -0.61 | -0.44 | -0.17 [-1.30, +0.89] | no | no |
| prune 50%, CE → INT8 per-channel | -0.58 | -0.60 | +0.01 [-1.13, +1.13] | no | no |
| prune 50%, KD | +0.33 | -0.06 | +0.39 [-0.70, +1.46] | no | no |
| prune 50%, KD → INT8 per-channel | +0.22 | -0.08 | +0.30 [-0.87, +1.35] | no | no |
| 50% architecture from scratch, KD (control) | +0.29 | +1.60 | -1.30 [-2.48, -0.17] | yes | no |
| 50% architecture from scratch, KD (control) → INT8 per-channel | +0.30 | +1.77 | -1.47 [-2.63, -0.38] | yes | yes |
| prune 70%, CE | -2.57 | -1.70 | -0.86 [-2.26, +0.47] | no | no |
| prune 70%, CE → INT8 per-channel | -2.52 | -1.79 | -0.73 [-2.01, +0.62] | no | no |
| prune 70%, KD | -1.86 | -1.40 | -0.45 [-1.73, +0.82] | no | no |
| prune 70%, KD → INT8 per-channel | -1.83 | -1.50 | -0.32 [-1.68, +0.93] | no | no |

*Table 6. Change in accuracy and shift gap relative to the family's FP32 baseline, with paired-bootstrap 95% intervals.* Summary: (1) pruning does not change the gap for ResNet-18 (all eight intervals include zero); (2) per-channel INT8 does not change it for ResNet-18, widens it slightly for Mini-Xception (+0.46, CI [+0.08, +0.86], below half a point) and by +1.19 points for MobileNetV2; (3) per-tensor INT8 widens MobileNetV2's gap (+1.62 points); (4) distillation *narrows* MobileNetV2's gap (-1.43 points). Where the gap changes, the cause is a larger loss on RAF-DB than on FER+ (INT8 on MobileNetV2) or a larger gain on RAF-DB (distillation of MobileNetV2, training from scratch), not a systematic effect of compression itself.

![Shift gap per method](../results/figures/shift_gap_per_method.png)
*Figure 4. Shift gap per model (mean ± std over 3 seeds).*

### 4.7 Which emotions break first
![Per-class change heatmap](../results/figures/per_class_change_heatmap.png)
*Figure 5. Recall change relative to the family's FP32 baseline on FER+ and RAF-DB.*

| Model (RAF-DB recall) | neutral | happy | surprise | sad | angry | disgust | fear |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 0.87 | 0.89 | 0.21 | 0.50 | 0.59 | 0.02 | 0.13 |
| prune 50% (skip), KD → INT8 per-channel | 0.88 | 0.89 | 0.18 | 0.53 | 0.59 | 0.02 | 0.11 |
| prune 70%, KD | 0.84 | 0.88 | 0.18 | 0.53 | 0.50 | 0.02 | 0.08 |
| 50% architecture from scratch, KD (control) | 0.85 | 0.90 | 0.22 | 0.59 | 0.62 | 0.04 | 0.09 |
| MobileNetV2 | 0.89 | 0.86 | 0.17 | 0.42 | 0.54 | 0.02 | 0.09 |
| MobileNetV2 + KD (T=4, α=0.7) | 0.89 | 0.87 | 0.21 | 0.52 | 0.55 | 0.00 | 0.09 |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-channel | 0.90 | 0.86 | 0.21 | 0.50 | 0.56 | 0.00 | 0.09 |
| MobileNetV2 → INT8 per-tensor | 0.93 | 0.79 | 0.18 | 0.33 | 0.47 | 0.01 | 0.09 |
| Mini-Xception | 0.87 | 0.86 | 0.16 | 0.56 | 0.58 | 0.01 | 0.10 |
| Mini-Xception + KD (T=2, α=0.3) → INT8 per-channel | 0.86 | 0.87 | 0.16 | 0.57 | 0.55 | 0.02 | 0.08 |

*Table 7. RAF-DB recall per class for selected models.* Surprise, disgust and fear are already poor before compression and stay poor. The first classes to break under compression are the ones with borderline separations: at 70% pruning, RAF-DB recall of angry and fear falls most; MobileNetV2 with per-tensor INT8 loses recall on sad, angry and happy and pushes more sad faces to neutral (`pair_confusions.csv`). The dominant confusions in all models are disgust→angry, fear→surprise and sad→neutral on both datasets; sad↔fear, which Arriaga et al. (2017) report, is small here. Distillation raises sad recall (MobileNetV2 0.42→0.52).

### 4.8 Calibration
| Model | Fitted T (FER+ validation) | ECE FER+ before → after | ECE RAF-DB before → after |
|---|---|---|---|
| ResNet-18 | 2.15 | 0.106 → 0.016 | 0.250 → 0.151 |
| prune 50% (skip), KD → INT8 per-channel | 1.93 | 0.097 → 0.021 | 0.243 → 0.154 |
| 50% architecture from scratch, KD (control) | 1.89 | 0.096 → 0.016 | 0.228 → 0.144 |
| MobileNetV2 | 1.73 | 0.082 → 0.018 | 0.241 → 0.157 |
| MobileNetV2 + KD (T=4, α=0.7) | 1.95 | 0.101 → 0.018 | 0.253 → 0.160 |
| MobileNetV2 → INT8 per-tensor | 1.85 | 0.096 → 0.019 | 0.278 → 0.174 |
| Mini-Xception | 1.10 | 0.035 → 0.021 | 0.152 → 0.133 |
| Mini-Xception + KD (T=2, α=0.3) | 1.38 | 0.068 → 0.021 | 0.186 → 0.132 |

*Table 8. Expected calibration error before and after temperature scaling (T fitted on FER+ validation).* Models are over-confident on RAF-DB (ECE 0.15–0.26, against 0.03–0.12 on FER+). A single temperature fitted on FER+ validation data removes almost all FER+ miscalibration but only part of the RAF-DB miscalibration, so the damage comes from the dataset shift and cannot be repaired with source-domain data alone (Section 4.10 tests a few target-domain labels). Compression barely changes this, except per-tensor INT8 on MobileNetV2, and distillation raises ECE. Reliability diagrams are in `results/figures/reliability_rafdb.png`.

### 4.9 Accuracy, size and latency trade-off
![Pareto plots](../results/figures/pareto.png)
*Figure 6. Accuracy against size and CPU latency, Pareto frontier in black.* The frontier consists of Mini-Xception models at the smallest size and lowest latency (FP32 is fastest, INT8 is the smallest file), then INT8 models: MobileNetV2 with KD and per-channel INT8 at 0.38 ms and 2.6 MB, and the pruned, quantized ResNet-18 models. Only the single most accurate point on the size plot is an FP32 model (50% skip-pruned, KD). For RAF-DB accuracy against latency, the frontier is Mini-Xception, then the 50% architecture with KD and INT8, and the same architecture trained from scratch with KD and INT8, which is the best.

### 4.10 Additional experiments (run after the main results were fixed)
Four further experiments address caveats raised above. They use separate run names and change none of the tables above.

**Schedule-matched scratch control.** In Table 3 the scratch control trained for up to 40 epochs and the fine-tuned models for 15. Table 10 gives both initialisations at both lengths (KD, T = 4, α = 0.5, three seeds each; fine-tuning for 40 epochs stops early after about 28 epochs).

| 50% uniform architecture, KD | Epochs run (mean) | Validation acc | FER+ acc | RAF-DB acc | Shift gap |
|---|---|---|---|---|---|
| random init, 40 epochs (main experiment) | 40 | 83.9 ± 0.0 | 83.3 ± 0.3 | 68.8 ± 0.5 | 14.5 ± 0.3 |
| random init, 15 epochs | 15 | 82.4 ± 0.6 | 81.1 ± 0.1 | 67.9 ± 0.4 | 13.2 ± 0.4 |
| pruned weights, 15 epochs (main experiment) | 15 | 83.5 ± 0.1 | 83.3 ± 0.1 | 67.2 ± 0.1 | 16.2 ± 0.2 |
| pruned weights, 40 epochs | 28 (early stop) | 84.1 ± 0.2 | 83.5 ± 0.4 | 67.5 ± 0.5 | 16.0 ± 0.6 |

*Table 10. The 50% uniform architecture, random against pruned initialisation, at 15 and 40 epochs.* At 40 epochs random initialisation matches pruned initialisation on FER+ (83.3% against 83.5%) and is higher on RAF-DB (68.8% against 67.5%), so its shift gap is smaller (14.5 against 16.0 points). At 15 epochs it is about two points worse on FER+ (81.1% against 83.3%) but still higher on RAF-DB (67.9% against 67.2%). RAF-DB accuracy is higher with random initialisation in all six seed pairs, with a mean difference of about +0.7 (15 epochs) and +1.4 points (40 epochs; per-seed differences in `python src/analysis.py extra_scratch`), but with three seeds the spread of those differences (0.5 and 0.9 points) is large relative to the effect, so we report the direction rather than a firm effect. The earlier result is therefore not an artefact of the schedule, but random initialisation needs the longer schedule to match FER+ accuracy.

**Decision margins and the INT8 loss.** Section 5 proposed that unseen images lie closer to decision boundaries, where rounding noise flips more predictions. We measured, for each INT8 model, the margin (top-1 minus top-2 logit) of its FP32 version and how often INT8 changes the prediction.

| INT8 model | Median logit margin FER+ / RAF-DB | Predictions changed (%) FER+ / RAF-DB | RAF-DB changed (%) predicted from FER+ margin curve | Extra RAF-DB flips explained by margin | Flips that fix a mistake FER+ / RAF-DB |
|---|---|---|---|---|---|
| MobileNetV2 → INT8 per-tensor | 4.46 / 3.74 | 9.4 / 11.3 | 10.8 | 71% | 32% / 20% |
| MobileNetV2 → INT8 per-channel | 4.46 / 3.74 | 3.8 / 5.0 | 4.5 | 54% | 40% / 21% |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-tensor | 5.65 / 4.94 | 8.7 / 11.6 | 10.0 | 45% | 30% / 17% |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-channel | 5.65 / 4.94 | 2.6 / 3.9 | 3.1 | 38% | 38% / 26% |
| ResNet-18 → INT8 per-channel | 6.06 / 5.41 | 1.4 / 2.1 | 1.8 | 58% | 39% / 30% |
| prune 50% (skip), KD → INT8 per-channel | 5.63 / 5.03 | 1.3 / 1.8 | 1.7 | 80% | 35% / 32% |
| Mini-Xception → INT8 per-channel | 2.54 / 2.38 | 2.2 / 2.8 | 2.3 | 21% | 48% / 33% |
| Mini-Xception + KD (T=2, α=0.3) → INT8 per-channel | 3.31 / 3.05 | 2.4 / 3.0 | 2.7 | 41% | 39% / 28% |

*Table 11. Margins and prediction changes under INT8.* Margins are smaller on RAF-DB (for per-tensor MobileNetV2 the median is 3.74 against 4.46 on FER+), and INT8 changes more RAF-DB predictions (11.3% against 9.4%). Applying the FER+ flip rate per margin bin to RAF-DB's margin distribution predicts 10.8%, so margin explains 71% of the extra flips for this model; across the eight models the share ranges from about one fifth to four fifths. The rest has a second cause: on RAF-DB a smaller share of the flips fixes a mistake (20% against 32% on FER+ for this model), so the same number of flips costs more accuracy. A smaller margin is thus part of the explanation, not all of it.

**Calibration with a few target-domain labels.** We fitted one temperature per model on labelled images from the RAF-DB *training* split (never the test split) and measured ECE on the RAF-DB test split.

| Model | No scaling | T from FER+ val | T from 50 RAF-DB images | 200 | 1,000 | all 12,271 | T (FER+ val / RAF-DB) |
|---|---|---|---|---|---|---|---|
| ResNet-18 | 0.250 | 0.151 | 0.058 | 0.049 | 0.045 | 0.046 | 2.15 / 3.84 |
| MobileNetV2 | 0.241 | 0.157 | 0.054 | 0.041 | 0.033 | 0.032 | 1.73 / 3.35 |
| MobileNetV2 + KD (T=4, α=0.7) | 0.253 | 0.159 | 0.060 | 0.050 | 0.045 | 0.043 | 1.95 / 3.51 |
| Mini-Xception | 0.152 | 0.133 | 0.055 | 0.042 | 0.041 | 0.040 | 1.10 / 2.12 |
| Mini-Xception + KD (T=2, α=0.3) | 0.186 | 0.132 | 0.056 | 0.045 | 0.042 | 0.042 | 1.38 / 2.76 |
| prune 50% (skip), KD | 0.243 | 0.155 | 0.062 | 0.051 | 0.048 | 0.046 | 1.93 / 3.61 |
| 50% architecture from scratch, KD (control) | 0.228 | 0.144 | 0.051 | 0.049 | 0.043 | 0.042 | 1.89 / 3.35 |
| prune 70%, KD | 0.255 | 0.163 | 0.061 | 0.049 | 0.046 | 0.046 | 1.94 / 3.65 |

*Table 12. RAF-DB test ECE after temperature scaling, by where the temperature is fitted (mean over 3 seeds; 10 random draws for the subsets).* For ResNet-18 the temperature fitted on FER+ validation lowers RAF-DB ECE only from 0.250 to 0.151, whereas 50 labelled RAF-DB images bring it to 0.058, 200 to 0.049 and all 12,271 to 0.046. The fitted temperature is much larger on RAF-DB (3.84 against 2.15): the models are more over-confident under shift, and a few hundred target labels correct most of it, to within about 0.01 of the all-data value for every model. This uses target-domain labels for one number and changes no weights and no predictions, so it is no longer zero-shot, but it shows that the calibration damage from shift is cheap to repair when some target data exist.

**Degraded inputs.** RAF-DB is one kind of shift, made of many differences at once. To probe more specific ones we corrupted the FER+ PrivateTest images with five fixed, seeded changes and fed the same images to the FP32 ONNX model and its INT8 versions (batch 1, three seeds; nothing was trained or tuned on these): Gaussian blur (σ = 1.5 px), darkening (pixels × 0.3), a random 16 × 16 black square, JPEG compression at quality 10, and Gaussian noise (sd 25 grey levels).

| Model | Clean acc (%) | Blur | Darkening | Occlusion | JPEG | Noise |
|---|---|---|---|---|---|---|
| MobileNetV2 | 82.1 | -29.1 | -6.0 | -10.0 | -26.1 | -46.1 |
| MobileNetV2 → INT8 per-tensor | 80.1 | -31.1 | -19.2 | -10.8 | -23.2 | -43.9 |
| MobileNetV2 → INT8 per-channel | 81.9 | -29.1 | -9.8 | -10.4 | -25.6 | -45.9 |
| MobileNetV2 + KD (T=4, α=0.7) | 83.2 | -27.0 | -6.6 | -9.9 | -20.7 | -46.1 |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-tensor | 81.0 | -31.2 | -28.4 | -11.2 | -21.5 | -44.2 |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-channel | 82.9 | -29.0 | -9.3 | -10.2 | -20.7 | -45.8 |
| ResNet-18 | 83.0 | -23.9 | -5.2 | -10.6 | -18.3 | -43.3 |
| ResNet-18 → INT8 per-channel | 83.1 | -24.0 | -6.9 | -10.6 | -18.5 | -43.4 |
| prune 50% (skip), KD | 83.8 | -26.2 | -5.1 | -12.1 | -19.2 | -45.9 |
| prune 50% (skip), KD → INT8 per-channel | 83.7 | -26.4 | -4.9 | -11.9 | -19.1 | -45.9 |
| Mini-Xception | 78.5 | -23.2 | -9.8 | -11.4 | -20.1 | -35.0 |
| Mini-Xception → INT8 per-channel | 78.9 | -23.2 | -10.9 | -11.3 | -20.3 | -35.6 |
| Mini-Xception + KD (T=2, α=0.3) | 79.6 | -23.8 | -10.5 | -11.0 | -20.6 | -37.1 |
| Mini-Xception + KD (T=2, α=0.3) → INT8 per-channel | 79.4 | -22.9 | -11.2 | -11.0 | -20.4 | -37.2 |

*Table 13. Change in FER+ test accuracy (points) under each corruption, mean over 3 seeds; "Clean acc" is the uncorrupted accuracy of the same ONNX model.* The corruptions are severe: the FP32 models lose between about 5 points (darkening, ResNet-18) and 46 points (noise, MobileNetV2). What matters here is whether a compressed version loses *more* than its FP32 original. For per-channel INT8 of ResNet-18 and of both Mini-Xception models it does not: the changes are within about two points of the FP32 model in every column. The exception is per-tensor INT8 of MobileNetV2 under darkening: the change is -19.2 points against -6.0 for its FP32 version, and -28.4 against -6.6 for the distilled model (with a large seed spread, about 6 and 16 points of standard deviation across the three seeds). Per-channel INT8 reduces but does not remove this (-9.8 and -9.3 points). We did not test the cause; a plausible reading is that darkened inputs produce activations well below the range seen during calibration, where the coarse per-tensor grid is least adequate, but this is a hypothesis. The pruned and distilled ResNet-18 loses 1.5 to 2.6 points more than the unpruned ResNet-18 under blur, occlusion and noise (-45.9 against -43.3 points for noise), a small difference next to the size of the drops and not separated from seed variation with three seeds. Two FP32 differences between architectures also appear: Mini-Xception loses least to noise (-35.0 points against -43.3 for ResNet-18) and distilled MobileNetV2 loses less to JPEG compression than its baseline (-20.7 against -26.1 points). These corruptions are synthetic and applied after the images were reduced to 48 × 48, so they are a probe, not a model of real-world conditions.

### 4.11 Reverse direction: train on RAF-DB, test on FER+
Every result so far has one direction of shift. To test whether the findings depend on it, we reversed the roles of the datasets after the main results were fixed. Models are trained on 90% of RAF-DB's training split (11,045 images), validated on the remaining, fixed, stratified 10% (RAF-DB's test split is never used for selection) and tested on the RAF-DB test split (same dataset) and, zero-shot, on FER+ PrivateTest. The shift gap is again same-dataset minus unseen accuracy. Everything else is unchanged: the same three models, seeds 0 to 2, augmentation and training settings; distillation reuses the forward (T, α) and takes the ResNet-18 seed with the best RAF-DB validation accuracy as teacher; pruning is 50% (skip and uniform) with KD, and INT8 is applied as before. The FER+ de-duplication does not apply in this direction. Two caveats: the direction differs in input quality as well as in dataset (FER+ is natively 48×48 grey, whereas RAF-DB was downscaled from 100×100 colour), and the (T, α) values were not re-tuned.

| Model (trained on RAF-DB) | Size (MB) | RAF-DB test acc (%), same dataset | FER+ test acc (%), unseen | Shift gap (pts) | ECE same / unseen |
|---|---|---|---|---|---|
| MobileNetV2 | 8.9 | 77.4 ± 0.9 | 50.8 ± 1.6 | 26.6 ± 1.0 | 0.091 / 0.274 |
| MobileNetV2 → INT8 per-channel | 2.6 | 75.7 ± 1.8 | 50.6 ± 2.3 | 25.2 ± 1.7 | 0.099 / 0.277 |
| MobileNetV2 → INT8 per-tensor | 2.4 | 71.6 ± 0.9 | 47.8 ± 2.2 | 23.8 ± 2.6 | 0.125 / 0.292 |
| MobileNetV2 + KD (T=4, α=0.7) | 8.9 | 78.9 ± 1.3 | 53.0 ± 1.9 | 25.9 ± 1.8 | 0.154 / 0.365 |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-channel | 2.6 | 77.9 ± 0.6 | 51.5 ± 2.0 | 26.4 ± 1.4 | 0.158 / 0.377 |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-tensor | 2.4 | 74.3 ± 0.4 | 49.7 ± 1.6 | 24.7 ± 1.7 | 0.185 / 0.389 |
| Mini-Xception | 0.23 | 74.7 ± 1.1 | 45.7 ± 5.1 | 29.0 ± 4.3 | 0.019 / 0.144 |
| Mini-Xception → INT8 per-channel | 0.12 | 74.1 ± 1.8 | 45.1 ± 5.3 | 29.0 ± 4.1 | 0.020 / 0.147 |
| Mini-Xception → INT8 per-tensor | 0.11 | 74.2 ± 1.5 | 45.4 ± 5.1 | 28.8 ± 4.1 | 0.019 / 0.140 |
| Mini-Xception + KD (T=2, α=0.3) | 0.23 | 74.7 ± 0.4 | 45.7 ± 1.0 | 29.0 ± 1.2 | 0.075 / 0.235 |
| Mini-Xception + KD (T=2, α=0.3) → INT8 per-channel | 0.12 | 74.2 ± 0.7 | 45.1 ± 1.2 | 29.1 ± 0.9 | 0.075 / 0.239 |
| Mini-Xception + KD (T=2, α=0.3) → INT8 per-tensor | 0.11 | 74.0 ± 0.8 | 44.7 ± 1.2 | 29.3 ± 1.0 | 0.077 / 0.242 |
| ResNet-18 | 44.7 | 78.5 ± 1.3 | 51.1 ± 3.6 | 27.4 ± 3.3 | 0.122 / 0.321 |
| ResNet-18 → INT8 per-channel | 11.3 | 78.3 ± 1.5 | 50.9 ± 3.5 | 27.3 ± 3.1 | 0.123 / 0.323 |
| ResNet-18 → INT8 per-tensor | 11.2 | 78.0 ± 2.0 | 50.5 ± 2.6 | 27.6 ± 3.1 | 0.126 / 0.328 |
| prune 50% (skip), KD | 24.9 | 78.9 ± 0.7 | 50.8 ± 1.1 | 28.1 ± 0.5 | 0.150 / 0.375 |
| prune 50% (skip), KD → INT8 per-channel | 6.3 | 78.5 ± 0.4 | 50.7 ± 0.8 | 27.7 ± 0.5 | 0.154 / 0.375 |
| prune 50%, KD | 22.7 | 76.5 ± 0.9 | 49.8 ± 0.5 | 26.7 ± 0.6 | 0.163 / 0.374 |
| prune 50%, KD → INT8 per-channel | 5.8 | 75.9 ± 1.3 | 49.7 ± 0.5 | 26.3 ± 0.8 | 0.169 / 0.375 |

*Table 14. Models trained on RAF-DB (mean ± std over 3 seeds).* The gap is much larger in this direction: 27.4 points for ResNet-18 (78.5% on RAF-DB, 51.1% on FER+), 26.6 for MobileNetV2 and 29.0 for Mini-Xception. The ranking of the models also changes: Mini-Xception had the smallest gap going forward (12.2 points) and has the largest here, so "the smallest model has the smallest gap" (Section 4.1) is not a general property. Accuracy on the unseen set varies more between seeds than on the training dataset (standard deviation up to 5.1 points for Mini-Xception), so intervals in this direction are wider. ECE on the unseen set is again much larger than on the training dataset, and distillation raises it again.

| Model (vs its family's FP32 baseline) | Δ RAF-DB acc, forward / reverse | Δ FER+ acc, forward / reverse | Δ shift gap [95% CI], forward: FER+ → RAF-DB | Δ shift gap [95% CI], reverse: RAF-DB → FER+ |
|---|---|---|---|---|
| MobileNetV2 + KD (T=4, α=0.7) | +2.58 / +1.49 | +1.15 / +2.17 | -1.43 [-2.42, -0.44] | -0.68 [-1.84, +0.40] |
| MobileNetV2 + KD (T=4, α=0.7) → INT8 per-channel | +1.88 / +0.49 | +0.90 / +0.68 | -0.98 [-1.94, +0.04] | -0.18 [-1.42, +0.97] |
| Mini-Xception + KD (T=2, α=0.3) | +0.47 / -0.03 | +1.02 / -0.06 | +0.56 [-0.40, +1.51] | +0.04 [-1.15, +1.12] |
| Mini-Xception + KD (T=2, α=0.3) → INT8 per-channel | +0.20 / -0.47 | +0.86 / -0.61 | +0.66 [-0.22, +1.58] | +0.14 [-1.03, +1.25] |
| prune 50% (skip), KD | +0.21 / +0.35 | +0.77 / -0.31 | +0.56 [-0.46, +1.54] | +0.66 [-0.65, +1.97] |
| prune 50% (skip), KD → INT8 per-channel | +0.20 / -0.06 | +0.67 / -0.38 | +0.47 [-0.55, +1.41] | +0.32 [-1.00, +1.58] |
| prune 50%, KD | -0.06 / -2.00 | +0.33 / -1.32 | +0.39 [-0.70, +1.46] | -0.68 [-2.18, +0.82] |
| prune 50%, KD → INT8 per-channel | -0.08 / -2.57 | +0.22 / -1.44 | +0.30 [-0.87, +1.35] | -1.13 [-2.69, +0.39] |
| MobileNetV2 → INT8 per-tensor | -3.60 / -5.84 | -1.98 / -3.01 | +1.62 [+0.75, +2.55] | -2.83 [-3.94, -1.71] |
| MobileNetV2 → INT8 per-channel | -1.34 / -1.67 | -0.15 / -0.25 | +1.19 [+0.65, +1.74] | -1.42 [-2.17, -0.68] |
| ResNet-18 → INT8 per-channel | -0.13 / -0.26 | +0.03 / -0.21 | +0.16 [-0.15, +0.48] | -0.05 [-0.41, +0.32] |
| Mini-Xception → INT8 per-channel | -0.14 / -0.58 | +0.32 / -0.58 | +0.46 [+0.08, +0.86] | +0.00 [-0.47, +0.45] |

*Table 15. The same techniques in both directions: change of accuracy on each dataset and of the shift gap relative to the family's FP32 baseline.* Forward is trained on FER+, reverse on RAF-DB, so "RAF-DB" is the unseen set going forward and the training dataset in reverse. For pruning, distillation and ResNet-18 INT8 the conclusion carries over: the gap interval includes zero in both directions, with the exception of MobileNetV2 distillation, which narrows the gap forward (-1.43 points, interval excludes zero) and by a smaller, not distinguishable amount in reverse (-0.68, with accuracy gains on both datasets). Uniform 50% pruning loses about two points on the training dataset in reverse (-2.00) without a significant change of the gap, while the skip rule is neutral, as before.

The one finding that does **not** carry over is the widening of the gap by INT8 on MobileNetV2. With per-tensor scales the gap change is +1.62 points forward but -2.83 in reverse, and with per-channel scales +1.19 against -1.42; each interval excludes zero but the signs are opposite. The accuracy changes show why: INT8 hurts MobileNetV2 on the RAF-DB test split in both directions (-3.60 points when RAF-DB is unseen, -5.84 when it is the training dataset) and less on FER+ (-1.98 and -3.01). So the extra damage follows the *RAF-DB images*, not the unseen role. This agrees with Section 4.10, where RAF-DB margins were smaller, but it changes what that finding means: INT8 hurts MobileNetV2 more on RAF-DB, whichever dataset the model was trained on. Section 4.12 tests which property is responsible: RAF-DB's lower sharpness and contrast account for it. The small forward widening for Mini-Xception with per-channel scales (+0.46 points) does not replicate either (0.00).

Which emotions fail is also direction-dependent. Going forward, surprise, disgust and fear collapsed on RAF-DB while neutral and happy stayed near 0.9. In reverse, surprise is the best-recognised class on FER+ (recall 0.87 for ResNet-18), and neutral falls to 0.34 (0.25 to 0.36 across models); disgust and fear are poor in both directions. A plausible reason is the different class balance (neutral is 34.8% of the FER+ test images but 22.2% of RAF-DB's), which we did not test. Compression changes none of this. In summary, the main conclusion, that compression does not systematically widen the gap, holds in both directions for pruning, distillation and ResNet-18 quantization; the INT8 loss of MobileNetV2 is real in both directions but is tied to RAF-DB rather than to shift.

### 4.12 Why does per-tensor INT8 hurt MobileNetV2, and why more on RAF-DB?
Sections 4.4 to 4.11 leave two open questions: what exactly causes the MobileNetV2 failure, and why it is larger on RAF-DB images. Four experiments address them, all on the MobileNetV2 baseline with three seeds and run after the results were fixed. Losses are FP32 minus INT8 accuracy in points (larger is worse).

**(a) Weights or activations?** We simulated 8-bit quantization in PyTorch on the batch-norm-folded model, following ONNX Runtime's recipe (int8 symmetric weights, uint8 asymmetric activations with MinMax ranges from the same 300 calibration images), and rounded weights and activations separately. The simulation is checked against the real INT8 models: with per-tensor weights and activations together it gives losses of 2.02 (FER+), 3.44 (RAF-DB) and 15.1 (darkened FER+), against 2.01, 3.59 and 15.2 measured with ONNX Runtime.

| MobileNetV2 variant | What is rounded to 8 bits | FER+ loss (pts) | RAF-DB loss (pts) | Darkened FER+ loss (pts) |
|---|---|---|---|---|
| original (ReLU6) | weights, one scale per tensor | 1.3 ± 1.1 | 2.6 ± 1.1 | 12.8 ± 7.3 |
| original (ReLU6) | weights, one scale per channel | 0.3 ± 0.5 | 0.1 ± 0.6 | 1.5 ± 1.7 |
| original (ReLU6) | activations only | 0.2 ± 0.1 | 1.1 ± 0.4 | 2.4 ± 0.7 |
| original (ReLU6) | both (per-tensor weights) | 2.0 ± 1.0 | 3.4 ± 1.1 | 15.1 ± 7.3 |
| ReLU control | weights, one scale per tensor | 1.4 ± 1.0 | 2.6 ± 1.1 | 12.8 ± 7.3 |
| ReLU control | weights, one scale per channel | 0.3 ± 0.6 | 0.0 ± 0.5 | 1.5 ± 1.7 |
| ReLU control | activations only | 0.8 ± 0.3 | 1.2 ± 0.1 | 3.6 ± 1.0 |
| ReLU control | both (per-tensor weights) | 2.3 ± 1.0 | 3.5 ± 1.0 | 15.7 ± 5.6 |
| equalised | weights, one scale per tensor | 0.3 ± 0.5 | 1.7 ± 0.9 | 5.8 ± 5.0 |
| equalised | weights, one scale per channel | 0.4 ± 0.7 | 0.0 ± 0.3 | 1.2 ± 2.0 |
| equalised | activations only | 0.4 ± 0.2 | 1.0 ± 0.2 | 3.1 ± 0.7 |
| equalised | both (per-tensor weights) | 0.9 ± 0.8 | 2.5 ± 1.0 | 8.4 ± 5.2 |

*Table 16. Simulated 8-bit rounding of one part of MobileNetV2 at a time (mean ± std over 3 seeds; the "ReLU control" and "equalised" models are explained in (b)).* Rounding the weights with one scale per tensor accounts for most of the loss (1.32 points on FER+, 2.59 on RAF-DB, 12.8 on darkened FER+); with one scale per channel the weight rounding costs almost nothing, and rounding the activations alone costs little on FER+ (0.16) but 1.13 points on RAF-DB. So the failure is mainly per-tensor weight rounding, as Jacob et al. (2018) predict, and the same weight noise costs more on RAF-DB and on dark images than on FER+.

**(b) Equalising the weight ranges.** If wide channel ranges cause the weight-rounding loss, balancing them should reduce it. Cross-layer equalisation (Nagel et al., 2019) rescales each channel of a layer and the matching input channel of the next layer so that the network computes the same function but the per-channel weight ranges are balanced. It needs a ReLU, so we replace ReLU6 by ReLU; this changes FP32 accuracy by at most 0.1 points and we use the swapped, un-equalised model as the control. The equalised model is function-identical to the control (largest logit difference 1e-4, identical predictions). Equalisation reduces the depthwise layers beyond 100× from 8 to 2 of 17 and the largest ratio from 1,640 to 243.

| MobileNetV2 variant | INT8 weight scale | Depthwise layers > 100× / largest ratio | FER+ loss (pts) | RAF-DB loss (pts) | Darkened FER+ loss (pts) | Δ shift gap (pts) |
|---|---|---|---|---|---|---|
| original (ReLU6) | per-tensor | 8 of 17 / 1,640× | 2.0 ± 0.9 | 3.6 ± 1.4 | 15.2 ± 7.3 | +1.58 |
| original (ReLU6) | per-channel | 8 of 17 / 1,640× | 0.2 ± 0.7 | 1.3 ± 0.8 | 3.9 ± 2.2 | +1.17 |
| ReLU control | per-tensor | 8 of 17 / 1,640× | 2.4 ± 1.0 | 3.6 ± 0.8 | 16.0 ± 5.7 | +1.23 |
| ReLU control | per-channel | 8 of 17 / 1,640× | 0.6 ± 0.6 | 1.5 ± 0.2 | 5.2 ± 2.4 | +0.96 |
| equalised | per-tensor | 2 of 17 / 243× | 0.8 ± 0.8 | 2.7 ± 1.0 | 8.7 ± 4.6 | +1.98 |
| equalised | per-channel | 2 of 17 / 243× | 0.6 ± 0.5 | 1.1 ± 0.7 | 4.2 ± 1.8 | +0.45 |

*Table 17. Real ONNX Runtime INT8 of the original, the ReLU control and the equalised MobileNetV2 (loss = FP32 − INT8, points; the last column is the change of the shift gap relative to the model's own FP32 version).* With per-tensor scales, equalisation reduces the FER+ loss from 2.37 to 0.76 points (lower in all three seeds), the loss on darkened FER+ from 16.0 to 8.7, and the RAF-DB loss from 3.60 to 2.74. The wide weight ranges are therefore a cause, but equalisation removes only part of the damage and much less of the RAF-DB part (the shift gap change does not shrink: 1.98 against 1.23). With per-channel scales, equalisation changes little. The simulation in Table 16 agrees: after equalisation, per-tensor weight rounding still costs 1.67 points on RAF-DB against 0.30 on FER+.

**(c) Is it the calibration images?** We calibrated the INT8 models on 300 training images of the *other* dataset (RAF-DB images for models trained on FER+, and the reverse) and compared with the standard calibration on the model's own training data (baseline and distilled MobileNetV2, three seeds each, so n = 6 per row).

| Model direction | Weight scale | 300 calibration images from | RAF-DB test loss (pts) | FER+ test loss (pts) |
|---|---|---|---|---|
| forward | per-tensor | own training data | 4.0 ± 1.6 | 2.1 ± 1.0 |
| forward | per-tensor | other dataset's training data | 4.0 ± 1.7 | 2.3 ± 1.1 |
| forward | per-channel | own training data | 1.0 ± 0.6 | 0.2 ± 0.5 |
| forward | per-channel | other dataset's training data | 0.9 ± 0.3 | 0.3 ± 0.4 |
| reverse | per-tensor | own training data | 5.2 ± 0.9 | 3.2 ± 1.4 |
| reverse | per-tensor | other dataset's training data | 4.8 ± 1.1 | 2.1 ± 1.6 |
| reverse | per-channel | own training data | 1.3 ± 0.9 | 0.9 ± 0.8 |
| reverse | per-channel | other dataset's training data | 1.2 ± 0.9 | 0.3 ± 0.4 |

*Table 18. INT8 loss with calibration images from the model's own training dataset and from the other dataset.* The calibration data make no material difference: for example the forward per-tensor loss on RAF-DB is 4.03 against 3.99 points, and the differences in the other rows are smaller than the standard deviations. This agrees with the earlier finding that the calibration subset, size and method change FER+ accuracy by 0.2 points or less.

**(d) Is it the image properties?** RAF-DB test images are softer and lower in contrast than FER+ test images once both are 48×48 grey (mean absolute gradient 10.9 against 13.1; mean per-image standard deviation 48.1 against 54.3). We intervened in both directions on the test images of the forward models: RAF-DB images were sharpened (unsharp mask) and their contrast raised until both statistics reached FER+'s ("both"), and FER+ images were blurred and their contrast lowered until both reached RAF-DB's.

| Test images | Sharpness | Contrast | FP32 acc (%) | Per-tensor INT8 loss (pts) | Per-channel INT8 loss (pts) |
|---|---|---|---|---|---|
| RAF-DB box | 10.9 | 48.1 | 64.5 | 3.59 ± 1.41 | 1.34 ± 0.79 |
| RAF-DB lanczos | 11.4 | 48.4 | 64.7 | 3.49 ± 1.18 | 1.26 ± 0.65 |
| RAF-DB bilinear | 9.8 | 47.3 | 65.2 | 3.87 ± 1.08 | 1.28 ± 0.70 |
| RAF-DB sharpen | 13.6 | 50.7 | 63.0 | 2.54 ± 0.57 | 0.38 ± 0.37 |
| RAF-DB contrast | 12.2 | 53.8 | 64.5 | 2.98 ± 0.84 | 1.05 ± 0.61 |
| RAF-DB both | 15.1 | 56.4 | 63.0 | 2.36 ± 0.89 | 0.63 ± 0.42 |
| FER+ native | 13.1 | 54.3 | 82.1 | 2.01 ± 0.91 | 0.17 ± 0.71 |
| FER+ soft | 10.8 | 52.6 | 82.3 | 2.37 ± 0.85 | 0.16 ± 0.15 |
| FER+ lowcontrast | 11.6 | 48.1 | 82.1 | 2.31 ± 1.09 | 0.46 ± 0.53 |
| FER+ both | 9.6 | 46.6 | 82.6 | 3.30 ± 1.04 | 0.52 ± 0.32 |

*Table 19. INT8 loss of the forward MobileNetV2 on test images modified to look like the other dataset (sharpness = mean absolute gradient, contrast = mean per-image standard deviation of the 48×48 grey values; 3 seeds).* Making RAF-DB images look like FER+ lowers the per-tensor loss from 3.6 to 2.4 points (paired difference 1.23 points, positive in all three seeds), and making FER+ images look like RAF-DB raises it from 2.0 to 3.3 (paired difference 1.29, in all three seeds). The difference between the datasets, RAF-DB minus FER+, changes from +1.58 points to −0.95 (per-channel: from +1.17 to +0.11). Sharpening or raising the contrast alone has a smaller and less consistent effect, and changing the downscale filter (3.5 and 3.9 points) has none. FP32 accuracy changes little on FER+ and falls by about 1.5 points on RAF-DB when it is modified, because the models were trained on unmodified images.

**Summary.** Per-tensor INT8 of MobileNetV2 fails mainly because weights are rounded with one scale per tensor while depthwise channels differ greatly in range; balancing the ranges recovers part of the loss and per-channel scales recover most of it. How much accuracy the weight noise costs depends on the input: soft, low-contrast images (RAF-DB, darkened FER+) lose more, and giving FER+ images the sharpness and contrast of RAF-DB reproduces the dataset difference, while the choice of calibration images is irrelevant. This also explains the reverse-direction result of Section 4.11: the loss follows the images, not the shift. We interpret this as weaker image signal relative to a fixed amount of rounding noise, consistent with the smaller RAF-DB margins of Section 4.10, but we did not test that mechanism directly. The interventions are crude (global unsharp masking and contrast scaling), only MobileNetV2 and three seeds were used, and colour-to-grey conversion and face cropping were not varied.

### 4.13 A training recipe that removes the per-tensor INT8 loss
Section 4.12 found two causes of the MobileNetV2 loss: per-tensor weight rounding on channels of very different range, and a larger effect on soft, low-contrast images. We tested a training recipe that addresses both. Its success criterion was written and committed before any of it was run (`notes/m6_preregistration.md`, commit `391e442`); all choices were made on FER+ validation data only.

**Part A, range-balanced weights.** Take the trained FP32 MobileNetV2 (batch-norm folded, ReLU instead of ReLU6), equalise the channel ranges (Section 4.12), then fine-tune for up to 10 epochs with the weights rounded to int8 with one scale per tensor inside the forward pass (straight-through gradient; weights only). The fine-tune learning rate (3e-5) was chosen from {3e-5, 1e-4, 3e-4} on seed 0 by validation accuracy under the simulated rounding; the checkpoint with the best such validation accuracy is kept. **Part B, contrast-robust training.** Train the network with a much wider augmentation than the standard ±20%: brightness gain U(0.5, 1.3), contrast scale U(0.6, 1.4), and a Gaussian blur (σ ∈ {0.5, 0.8, 1.2}) with probability 0.5; the stress-test darkening (× 0.3) lies outside this range. **Parts A + B** applies Part A to the Part B model, with the wide augmentation also in the fine-tune. The result is exported and quantized with the same plain recipe as every other model (ONNX Runtime, per-tensor int8 weights, MinMax, 300 training images). **Pre-registered criterion:** a mean per-tensor INT8 loss (FP32 minus INT8 accuracy of the same model) of at most 0.5 points on FER+ and at most 1.0 on RAF-DB, with FP32 FER+ accuracy within 0.5 points of the plain baseline.

| MobileNetV2 variant | INT8 weight scale | FP32 FER+ (%) | FP32 RAF-DB (%) | INT8 FER+ (%) | INT8 RAF-DB (%) | Loss FER+ (pts) | Loss RAF-DB (pts) | Pre-registered criterion |
|---|---|---|---|---|---|---|---|---|
| plain post-training INT8 | per-tensor | 82.1 | 64.5 | 80.1 | 60.9 | 2.01 ± 0.91 | 3.59 ± 1.41 |  |
| plain post-training INT8 | per-channel | 82.1 | 64.5 | 81.9 | 63.1 | 0.17 ± 0.71 | 1.34 ± 0.79 |  |
| equalisation only | per-tensor | 82.1 | 64.4 | 81.3 | 61.6 | 0.76 ± 0.84 | 2.74 ± 1.00 |  |
| equalise + fine-tune without rounding (post-hoc control) | per-tensor | 82.5 | 64.9 | 81.9 | 63.0 | 0.55 ± 0.67 | 1.97 ± 0.31 |  |
| Part A: equalise + fine-tune with weight rounding | per-tensor | 82.2 | 65.5 | 82.6 | 64.7 | -0.32 ± 0.30 | 0.84 ± 1.33 | success |
| Part B: wide-augmentation training | per-tensor | 82.2 | 65.3 | 80.8 | 63.2 | 1.37 ± 0.57 | 2.10 ± 0.33 | failure |
| Parts A + B | per-tensor | 82.6 | 65.8 | 82.6 | 65.3 | -0.02 ± 0.38 | 0.45 ± 0.47 | success |

*Table 21. Ablation of the recipe on MobileNetV2 (mean over 3 seeds; loss ± std; the last column is the verdict of the pre-registered criterion).* **Parts A + B and Part A alone meet the criterion; Part B alone does not.** With Parts A + B the per-tensor loss is -0.02 points on FER+ and 0.45 on RAF-DB, against 2.01 and 3.59 for plain per-tensor INT8, and better than plain per-channel INT8 (0.17 and 1.34); the 2.4 MB per-tensor INT8 model reaches 82.6% on FER+ and 65.3% on RAF-DB, which is as accurate as the plain 8.9 MB FP32 baseline (82.1% and 64.5%). Which part matters: Part A is the active ingredient. A post-hoc control, added after seeing these results and therefore not pre-registered, equalises and fine-tunes for the same time without rounding the weights; it recovers only part of the loss (0.55 and 1.97 points), so training with the rounding in the loop, not just the extra epochs, removes the rest. Part B alone helps (1.37 and 2.10) but is not enough. Adding Part B to Part A mainly makes the result steadier: the RAF-DB loss of Part A alone varies across the three seeds (2.09, −0.55 and 0.98 points; the mean meets the criterion but one seed does not), whereas with Parts A + B it is 0.65, 0.78 and −0.10. Parts A + B also raise FP32 accuracy slightly (82.6% on FER+ and 65.8% on RAF-DB against 82.1% and 64.5%), but the control shows part of that comes from the extra training alone, so we do not credit it to the recipe.

| MobileNetV2 variant (per-tensor INT8) | Darkened × 0.3: INT8 (FP32) | Blurred σ 1.5: INT8 (FP32) | Noise | JPEG q10 | Occlusion |
|---|---|---|---|---|---|
| plain post-training INT8 | 60.8 (76.0) | 49.0 (53.0) | 36.1 | 56.9 | 69.2 |
| equalisation only | 67.3 (76.0) | 49.3 (52.1) | 36.0 | 57.0 | 70.4 |
| equalise + fine-tune without rounding (post-hoc control) | 70.4 (77.0) | 51.3 (53.3) | 36.0 | 56.3 | 71.1 |
| Part A: equalise + fine-tune with weight rounding | 74.3 (72.4) | 54.2 (53.2) | 36.6 | 56.7 | 72.1 |
| Part B: wide-augmentation training | 72.9 (81.8) | 63.9 (75.5) | 36.1 | 56.4 | 68.8 |
| Parts A + B | 80.5 (82.5) | 72.4 (76.1) | 37.4 | 60.6 | 71.2 |

*Table 22. Accuracy of the per-tensor INT8 models on the corrupted FER+ test images of Section 4.10 (INT8 accuracy in %, with the same model's FP32 accuracy in brackets for the two corruptions where it differs most).* In absolute terms Parts A + B give the best INT8 accuracy under darkening (80.5% against 60.8% for plain INT8) and blur (72.4% against 49.0%). Part B is responsible for most of this: its FP32 model is far more accurate on blurred images (75.5% against 53.0%), which is also why its INT8 *loss* under blur looks large in `m6_table.csv` (the loss is relative to a much better FP32 model). Part A alone makes INT8 slightly more accurate than its own FP32 model on darkened images (74.3% against 72.4%), because its FP32 accuracy there falls, so we do not read this as a robustness gain.

**What this does and does not show.** The recipe makes plain per-tensor INT8 of MobileNetV2 practically lossless on FER+ and on the unseen RAF-DB in this setting, so hardware that supports only per-tensor scales need not pay the penalty of Section 4.4. The individual ingredients are known (cross-layer equalisation, quantization-aware training, augmentation), and we did not compare with other quantization-aware methods; the contribution is the diagnosis-driven combination and its ablation under dataset shift. The evidence is limited to MobileNetV2, three seeds and the forward direction, the learning rate was tuned on one seed, the post-hoc control was added after the main results, and Part B's training range overlaps the contrast and blur corruptions used for evaluation (darkening × 0.3 does not), so its absolute gains there are partly in-distribution.

## 5 Discussion
**Why compression mostly leaves the gap alone.** The gap is large (15.8 points for ResNet-18) and is shared by every model: neutral and happy transfer to RAF-DB at about 0.9 recall, whereas surprise, disgust and fear collapse (≈0.2, ≈0.02, ≈0.1). These classes are rare in the training data (disgust 175 and fear 648 of 26,778 FER+ training images), and the faces differ in appearance between datasets. Compression changes the weights a little, but not what the model has seen, so it removes accuracy about equally on both datasets and the *difference* stays put. This is why the headline answer to RQ1 is "mostly no": pruning to 50% and per-channel INT8 on ResNet-18 are free on both datasets, and 70% pruning costs about two points on both.

**Where it does matter, and why.** Quantization of MobileNetV2 is the clear exception, and the weight-range diagnosis supports the explanation of Jacob et al. (2018): eight of seventeen depthwise layers have per-channel weight ranges that differ by more than 100×, so one scale per tensor leaves the small channels with a coarse grid; per-channel scales remove most of the loss and Mini-Xception, whose depthwise layers differ by at most 3×, shows no per-tensor penalty. That the loss is larger on RAF-DB than on FER+ is partly explained by decision margins (Section 4.10): RAF-DB images have smaller margins, where rounding noise flips predictions more easily (the reverse-direction experiment, Section 4.11, shows that the larger INT8 loss on RAF-DB also appears when RAF-DB is the training dataset, so this is a property of these images and not of being unseen), and for per-tensor MobileNetV2 this accounts for 71% of the extra prediction changes on RAF-DB (from about one fifth to four fifths across models). The rest comes from the flips being less often corrections on RAF-DB. Section 4.12 refines the diagnosis: rounding the weights alone with one scale per tensor reproduces most of the loss, cross-layer equalisation of the ranges recovers only part of it, calibration images do not matter, and the extra loss on RAF-DB follows its lower sharpness and contrast. Section 4.13 turns the diagnosis into a fix: fine-tuning the equalised model with the weight rounding in the loop removes the loss, and adding a wide contrast and blur augmentation makes the result steadier across seeds. The pruning sensitivity analysis agrees with Li et al. (2017), who note that layers around the places where the number of feature maps changes are fragile: the two most fragile blocks, `layer2.0` and `layer3.0`, are exactly the first blocks of the second and third stage, and skipping them gives the best pruned model on validation (FER+ 83.8% against 83.3% for uniform pruning), at the price of a larger model.

**Surprises.** (i) Training the 50% architecture from scratch with distillation matched the fine-tuned pruned model on FER+ and beat it on RAF-DB, whereas Li et al. report that training a pruned architecture from scratch is worse. A schedule-matched repeat (Section 4.10) shows this is not an artefact of the longer schedule: random initialisation has the higher RAF-DB accuracy in all six seed pairs, although with three seeds the effect is small relative to the spread, and at 15 epochs it gives up about two points of FER+ accuracy. We did not test why. It suggests that for this task the benefit of pruning is the *architecture* it finds, not the inherited weights. (ii) INT8 made Mini-Xception slower on the CPU. At 10.8 M FLOPs the quantize and dequantize operations around each layer cost more than the integer arithmetic saves; INT8 is worth it for ResNet-18 (4.14 ms to 0.87 ms) and MobileNetV2 (0.64 ms to 0.39 ms), not for the tiniest model. (iii) Distillation raised ECE on both datasets: distilled students are less well calibrated than their baselines. (iv) A temperature fitted on FER+ validation data gives FER+ ECE of about 0.02 yet RAF-DB ECE of 0.13–0.19, so calibration under shift cannot be fixed with source-domain data; this is the same effect as the accuracy gap, in confidence form. It is, however, cheap to repair when a few target labels exist: a temperature fitted on 200 labelled RAF-DB images removes most of the miscalibration (Section 4.10).

**What distillation does.** It raises FER+ accuracy by about one point for both students and helps MobileNetV2 on the unseen dataset most (RAF-DB +2.58 points), mainly through sad recall (0.42 → 0.52); it does not rescue surprise, disgust or fear because the teacher itself fails on them.

## 6 Limitations
- **One teacher family, one pruned architecture.** All students distil from the same ResNet-18 teacher (the best baseline seed on validation), and every pruned model starts from that teacher. The seeds of the pruned models therefore share their starting point, so their seed variance understates the true variability.
- **Three seeds.** The bootstrap covers test-set sampling; training randomness is captured only by the seed standard deviation with n = 3. Differences under about half a point should not be over-read.
- **Weak distillation tuning.** The (T, α) grid is flat and single-seed; the pruned models use an untuned T = 4, α = 0.5. The scratch control was first run with a longer schedule than fine-tuning; Section 4.10 repeats it schedule-matched, but with three seeds its RAF-DB advantage is small relative to the seed spread.
- **Two datasets.** RAF-DB comes from a Kaggle mirror with a label mapping verified by viewing sample images; only its single-label basic subset is used. Section 4.11 reverses the direction but uses the same two datasets, and differs in input quality as well as in dataset (native 48×48 grey against downscaled colour), so results may differ for other target datasets. The reverse direction used forward-tuned (T, α) and has larger seed spread on the unseen set.
- **One machine and runtime.** Latency was measured on one laptop CPU with one thread and ONNX Runtime; INT8 speed-ups (and the Mini-Xception slow-down) depend on the CPU instructions and runtime. No GPU, mobile or embedded measurements, and no real-device tests.
- **Synthetic degradations.** The input-corruption test (Section 4.10) uses five fixed corruptions at one severity each, applied to FER+ only and to 48 × 48 images; it does not cover RAF-DB or real capture conditions.
- **Crude mechanism tests.** The input interventions of Section 4.12 are global unsharp masking, blurring and contrast scaling; they used MobileNetV2 and the forward direction with three seeds, and did not vary colour-to-grey conversion or face cropping. The weight-versus-activation split rests on a simulated quantizer (validated against the real one), and equalisation needs a ReLU in place of ReLU6.
- **The training recipe is tested narrowly.** Section 4.13 uses MobileNetV2, three seeds and the forward direction only; the fine-tune learning rate was tuned on one seed; the control was added after the main results; ingredients are known techniques and were not compared with other quantization-aware methods; Part B's augmentation range overlaps the blur and contrast corruptions used to evaluate it.
- **No quantization-aware training in the main study**; only post-training quantization with 300 calibration images.
- **Literature coverage.** The survey (Paper 7) was read only in part, and for Paper 6 only the article text was read, not its result tables.

## 7 Conclusion
Compressing a facial-expression model by distillation, 50% filter pruning or per-channel INT8 quantization costs little on the training dataset and, for ResNet-18, nothing measurable on an unseen dataset: the shift gap does not change beyond noise. Compression is not free in two cases we can explain: per-tensor INT8 on a depthwise network (MobileNetV2) and pruning the fragile stage-transition blocks. It also does not help where the problem is the data: surprise, disgust and fear collapse on RAF-DB for every model, and calibration under shift stays poor. The reverse-direction repeat (Section 4.11) supports this for pruning, distillation and ResNet-18 quantization, and shows that the MobileNetV2 INT8 loss is tied to RAF-DB images rather than to the unseen role, and Section 4.12 traces it to per-tensor weight rounding and to the low sharpness and contrast of RAF-DB images. Section 4.13 shows that a training recipe built on this diagnosis removes the per-tensor loss of MobileNetV2 within the tested setting. Table 23 gives what to use for each need.

| If you need | Use | FER+ acc (%) | RAF-DB acc (%) | Size (MB) | Latency (ms) | Caveat |
|---|---|---|---|---|---|---|
| Highest FER+ accuracy at low cost | prune 50% (skip), KD → INT8 per-channel | 83.7 ± 0.1 | 67.4 ± 0.2 | 6.3 | 0.61 | gap not distinguishable from the ResNet-18 baseline |
| Best accuracy on the unseen dataset | 50% architecture from scratch, KD (control) → INT8 per-channel | 83.3 ± 0.3 | 69.0 ± 0.3 | 5.8 | 0.55 | needs 40 epochs: at 15 it loses about 2 points of FER+; RAF-DB advantage small vs seed spread |
| Fastest accurate model | MobileNetV2 + KD (T=4, α=0.7) → INT8 per-channel | 82.9 ± 0.5 | 66.3 ± 0.4 | 2.6 | 0.38 | per-tensor scales only after the range-balanced training of Section 4.13 |
| Smallest file | Mini-Xception + KD (T=2, α=0.3) → INT8 per-channel | 79.4 ± 0.7 | 66.5 ± 0.5 | 0.12 | 0.62 | about 4 points lower FER+ than the larger models |
| Fastest of all on this CPU | Mini-Xception + KD (T=2, α=0.3) | 79.6 ± 0.6 | 66.8 ± 0.6 | 0.23 | 0.32 | INT8 is slower here |

*Table 23. Recipe, each row from the results above.* If the target data differ from the training data, evaluate on that data before deployment: neither accuracy nor confidence transfers; a few hundred labelled target images are enough to repair the confidence, but not the accuracy.
## References
- Arriaga, O., Valdenegro-Toro, M., Plöger, P. (2017). Real-time Convolutional Neural Networks for Emotion and Gender Classification. arXiv:1710.07557.
- Barsoum, E., Zhang, C., Canton Ferrer, C., Zhang, Z. (2016). Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution. ACM ICMI (arXiv:1608.01041).
- Georgiou, S., et al. (2026). Facial Expression Recognition in the Deep Learning Era: A Systematic Multi-Criteria Review. arXiv:2606.08612.
- Goodfellow, I., et al. (2013). Challenges in Representation Learning: A report on three machine learning contests (FER2013). arXiv:1307.0414.
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. (2017). On Calibration of Modern Neural Networks. ICML (arXiv:1706.04599).
- Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Jacob, B., et al. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR (arXiv:1712.05877).
- Lee, K., Kim, S., Lee, E. C. (2023). Fast and Accurate Facial Expression Image Classification and Regression Method Based on Knowledge Distillation. Applied Sciences 13(11), 6409. https://doi.org/10.3390/app13116409
- Li, H., Kadav, A., Durdanovic, I., Samet, H., Graf, H. P. (2017). Pruning Filters for Efficient ConvNets. ICLR (arXiv:1608.08710).
- Li, S., Deng, W., Du, J. (2017). Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild (RAF-DB). CVPR, pp. 2852-2861.
- Momin, et al. Recognizing Facial Expressions in the Wild using Multi-Architectural Representations based Ensemble Learning with Distillation (EmoXNet / EmoXNetLite). IEEE Access; arXiv:2106.16126.

## Appendix
### A. Settings
| Item | Setting |
|---|---|
| Optimizer / schedule | AdamW, weight decay 1e-4, cosine decay, batch 128 |
| Baselines and KD students | up to 40 epochs, patience 8; lr 3e-4 (ResNet-18, MobileNetV2), 1e-3 (Mini-Xception) |
| KD grid (seed 0) | T ∈ {1, 2, 4, 8} × α ∈ {0.3, 0.5, 0.7}, 12 runs per student; chosen: MobileNetV2 T=4 α=0.7, Mini-Xception T=2 α=0.3 |
| Pruned fine-tuning | up to 15 epochs, patience 5, lr 1e-4; KD with T=4, α=0.5 from the unpruned teacher |
| Scratch control | lr 1e-3, up to 40 epochs, patience 8, KD T=4, α=0.5 |
| Augmentation (train only) | flip, rotation ±10°, shift ±4 px, brightness and contrast ±20% |
| INT8 | ONNX Runtime static QDQ, int8 weights, uint8 activations, MinMax, 300 training images, calibration subset seed = run seed |
| Seeds | 0, 1, 2 for every reported configuration |
| Hardware | Intel i7-11800H, 15.7 GB RAM, RTX 3050 Laptop 4 GB (training); latency on the CPU, 1 thread |
| Software | Python 3.11.4, PyTorch 2.14.1 (CUDA 13.0 build), torchvision 0.29.1, ONNX Runtime 1.31.1, ONNX 1.23.2, fvcore 0.1.5 |

### B. Runs and reproduction
All 67 trained runs of the main study (plus 6 `extra_*` runs and 21 reverse-direction `rev_*` runs) are in `runs/` (baselines `<model>_base_s<seed>`, KD `<model>_kd_T<T>_a<α>_s<seed>`, pruned `resnet18_p<pct><rule>[-random][_scratch]_<ce|kd>_s<seed>`); INT8 models are in `runs/<run>/int8_<pc|pt>_minmax_n300_c<seed>/`. Each run folder holds `config.json`, `metrics.json` and the raw logits. Commands per table are in `README.md`; every table of this report is regenerated by `python src/build_report.py`.
