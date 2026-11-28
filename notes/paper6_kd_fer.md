# Paper 6 — Lee, Kim, Lee, "Fast and Accurate Facial Expression Image Classification and Regression Method Based on Knowledge Distillation" (Applied Sciences 13(11), 6409, 2023; doi 10.3390/app13116409). Read 2026-11-17 from the open-access HTML page.

**Problem and claim.** Practical FER needs both discrete classes and continuous valence/arousal, and must run cheaply. They distil EmoNet (teacher, about 17 G MACs) into small students and claim a loss of only about 1.35% (EfficientFormer, 3.9 G MACs) and 1.64% (MobileNetV2, 0.3 G MACs) classification accuracy, with 4.35x and 56.63x less compute.

**Data.** AffectNet only: 291,651 cleaned images, 8 classes (neutral, happy, sad, surprise, fear, disgust, anger, contempt) plus valence and arousal labels. Strong class imbalance (134,915 happy vs 4,250 contempt). No second dataset.

**Loss.** Total = lambda*L_b(R_s,R_t,y) + lambda*CE(P_s,P_t) + (1-lambda)*MSE(R_s,y) + (1-lambda)*CE(P_s,y), with lambda = 0.3 (teacher terms 0.3, label terms 0.7). L_b is a "teacher bound" regression loss with margin m = 1.3: the student is penalised only when its error exceeds the teacher's by the margin. Their Eq. (1) is the Hinton form with a temperature T, but no T value is reported for the experiments.

**Recipe.** ImageNet-initialised MobileNetV2 / EfficientFormer, 224x224 RGB, Adam, lr 1e-5 halved every 20 epochs, early stopping (patience 20), 180-250 epochs, about 20 h on an RTX 3080. 10 outputs: 8 class scores, valence, arousal.

**Results (text only).** Four methods: (1) plain student, (2) KD on classes only, (3) KD plus ground-truth valence/arousal, (4) full method with teacher bound. Method 4 is best for both students; Method 2 gives the largest single gain over the plain student (x1.16 MobileNetV2, x1.12 EfficientFormer). Best student: 73.62% accuracy, valence RMSE 0.31, arousal 0.28. KD lifts rare classes (contempt, disgust, fear) that the plain model handles poorly. Tables 1-3 were not in the page text, so per-method numbers are not recorded here.

**Not tested.** Cross-dataset or shift evaluation, pruning, quantization, seeds or variance, a T-by-alpha study. No limitations section.

**Comparison with this project (plan Step 2.7).**
1. Sizes: their ratio is much larger (about 17 G to 0.3 G MACs); ours is ResNet-18 to MobileNetV2 and Mini-Xception (57k parameters). Same idea, different scale.
2. Weighting: their lambda = 0.3 on the teacher terms lies inside our alpha grid {0.3, 0.5, 0.7} (same meaning: weight on the teacher term). No extra run needed.
3. Temperature: none reported, so T = 1 is the closest case, already covered by our grid.
4. Regression: not copied, because FER+ and RAF-DB have no valence/arousal labels. Stated as a limitation.
5. Tricks: the teacher-bound loss applies to regression only; the LR schedule and early stopping are already in our recipe. Nothing added.
6. Gap we fill: they report in-distribution results on one dataset only.
7. Agreement: KD helps the rare classes, as in our per-class results (our effect is smaller, about 1 point).

**Related-work sentence.** Lee et al. (2023) distil EmoNet into MobileNetV2 and EfficientFormer on AffectNet with a teacher-bounded loss for valence and arousal and report small accuracy losses at large compute savings, but evaluate on a single dataset and test neither pruning, quantization nor behaviour on an unseen dataset.

**Caveat.** Read from page text; figures and Tables 1-3 not inspected. Check them before quoting any per-method number.
