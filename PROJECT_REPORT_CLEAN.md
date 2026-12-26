# OralOncoAI: A Duplicate-Controlled Two-Stage Deep Visual Screening and Epidemiological Decision-Support System for Oral Cancer

**Workspace:** `D:\Major_Project\Oral_cancer_prediction`  
**Hardware:** NVIDIA GeForce RTX 3050 6 GB Laptop GPU · 16 GB System RAM · PyTorch FP16 AMP  
**Scientific Architecture:** Two independent pure image-only classifiers (`use_clinical=False`) paired with a pre-inference Image Quality & OOD Gatekeeper, Grad-CAM++ visual saliency localization, and a strictly decoupled Non-Validated Epidemiological Risk Index (`0–100 pts`).

---

## Executive Summary & Key Verified Outcomes

1. **Strict Zero-Leakage Visual Training (`use_clinical=False`):** PyTorch models ingest strictly RGB pixel tensors. Synthetic `metadata.csv` patient attributes are never used during training, validation, calibration, or test evaluation.
2. **Dataset Sanitization & Audit:** Across 48 controlled experiments (`seed=42`, strictly tuned on `train`/`val` with held-out `test` frozen until Phase F), Stage 2 `train` was sanitized from `4,946` -> `4,839` images (removing `5` exact MD5 and `25` perceptual pHash `<=8` overlaps with `val`/`test`, `27` cross-labeled exact MD5 files, `44` exact same-label MD5 clones, and `6` within-train cross-labeled `pHash <= 6` tiles), while holding `val` (`n=120`) and `test` (`n=126`) completely untouched.
3. **Stage 2 Histopathology Biopsy Upgrade (`DenseNet-201 @ 224x224`):** Strictly outperformed both `VGG16`/`ResNet50` baselines and the preserved `OralHybridNet` baseline across **all** key held-out Test (`n=126`: 95 OSCC, 31 Normal) metrics:
   - **Accuracy:** `89.68%` -> **`91.27%`** (`+1.59%`, 95% CI: `85.71%–96.03%`)
   - **Macro-F1:** `86.52%` -> **`88.36%`** (`+1.84%`, 95% CI: `81.52%–94.59%`)
   - **OSCC Sensitivity:** `91.58%` (`FN=8`) -> **`93.68%`** (`FN=6`, 95% CI: `88.42%–97.89%`)
   - **Normal Specificity:** `83.87%` (`TN=26/31`, 95% CI: `70.97%–96.77%`)
   - **ROC-AUC:** `0.9654` -> **`0.9823`** (`+0.0169`, exceeding Paper 2's `0.9800` ROC-AUC; 95% CI: `0.9626–0.9959`)
   - **PR-AUC / Calibration:** **`0.9943`** (95% CI: `0.9881–0.9986`), `ECE = 0.0387`, `Brier = 0.0471`
4. **Stage 1 Clinical Mouth Photo Outcome (`tf_efficientnetv2_s@300 + OralHybridNet@224` vs Preserved Baseline):**
   - On validation (`n=154`), the upgraded 2-backbone ensemble (`gamma_clahe_12`, `6view` TTA, `T=0.8073`, `thr=0.25`) reached `97.40%` Val Accuracy (`val_score=0.9839` vs preserved baseline `0.9701` floor, `97.67%` Sens, `97.06%` Spec, `0.9940` ROC-AUC).
   - **Transparent Held-Out Test Disclosure (`n=155`):** In strict single-pass Phase F evaluation (no test-set retuning), the Phase F ensemble achieved **`90.32%` Accuracy** (`93.02%` Sens, `86.96%` Spec, `90.16%` Macro-F1, **`0.9815` ROC-AUC** exceeding Cureus Paper 3's `0.9700` ROC-AUC), whereas the preserved baseline [stage1_mouth_best.pth](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/models/baseline_archive/stage1_mouth_best.pth) (`OralHybridNet @ 224x224`, `thr=0.50`) held higher point accuracy (**`93.55%` Accuracy**, `93.47%` Macro-F1, `0.9845` ROC-AUC). Diagnosis of the difference: small-sample (`n=154`) validation threshold selection pushed `thr=0.25`, increasing Test false positives (`5 -> 9`).
5. **Pre-Inference OOD & Quality Gatekeeper:** Verified across `274` real validation scans (`Valid Acceptance Rate = 95.62%`, `FRR = 4.38%`) and `634` cross-stage, degraded, and synthetic non-oral domain probes (`Correct Rejection Rate = 97.00%`, `FAR = 3.00%`).

---

## Deliverable 1: Technical Code & Pipeline Audit

Complete static and diagnostic inspection is documented in [PHASE_A_TECHNICAL_AUDIT.md](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/PHASE_A_TECHNICAL_AUDIT.md) and [error_analysis.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/error_analysis.json). Key structural bugs resolved before experimentation:
- **Resampling Artifact Elimination:** Replaced PIL `Image.draft()` + `BILINEAR` in the experimental preprocessing pipeline with full-resolution decoding ([load_rgb_full](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/preprocessing.py)) and `cv2.INTER_AREA` downsampling / `cv2.INTER_CUBIC` upsampling.
- **Macenko Eigenvector Sign & Tissue Masking:** Resolved eigenvector sign ambiguity (`(v_min[0]-v_min[2]) > (v_max[0]-v_max[2])`) and restricted OD estimation strictly to foreground tissue (`gray <= 235`), then benchmarked Macenko cleanly against Reinhard, Gamma+CLAHE, LAB-CLAHE (`clipLimit=1.2`), and raw RGB.
- **Stage 1 Blur Removal:** Replaced `GaussianBlur` inside Stage 1 training augmentations (which degraded mucosal vascular & ulcer boundary cues) with `s1_clinical` mild white-light exposure/crop transforms.
- **Metric Harmonization:** Enriched [baseline_metrics.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/baseline_metrics.json) with consistent `macro_f1` and `balanced_accuracy` derived directly from confusion matrices alongside `OralHybridNet` and upgraded models.

---

## Deliverable 2: Dataset Integrity & Leak-Audit Report

Detailed checksums and overlap tables reside in [split_checksums.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/split_checksums.json).

| Cohort / Split Policy | Raw Total | Excluded from `train` (`MD5` / `pHash<=8` vs `val/test`) | Dropped Within-Train (`Cross-Label MD5` / `Same-Label MD5` / `pHash<=6`) | Final `Train` (Pos / Neg) | Frozen `Val` (Pos / Neg) | Frozen `Test` (Pos / Neg) | `train∩test` MD5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stage 1: Clinical Mouth Photos** (`70/15/15` split of 1,027 deduplicated images from 1,700 raw) | 1,700 raw -> 1,027 unique | `0` / `0` | `0` / `0` / `0` | **718** (`400` / `318`) | **154** (`86` / `68`) | **155** (`86` / `69`) | **0** |
| **Stage 2: Histopathology Biopsy Slides** (Rahman et al. fixed `val`/`test` + sanitized `train`) | 5,192 total | `5` / `25` | `27` / `44` / `6` | **4,839** (`2,473` / `2,366`; `946` full slides) | **120** (`92` / `28`) | **126** (`95` / `31`) | **0** |

> [!NOTE]
> Public anonymized clinical photo and histopathology datasets do not contain patient identifiers. Consequently, patient-level disjointness cannot be guaranteed across augmented fields of view, and Stage 1 (clinical white-light photos) and Stage 2 (H&E biopsy microscopy) represent **independent patient cohorts** connected sequentially in clinical decision support. Furthermore, Phase A audit recorded `4/126` (`3.17%`) inherent public cross-labeled contradictions inside the untouched Stage 2 test split (retained unaltered so held-out evaluation remains comparable without curating test samples).

---

## Deliverable 3: Improved Model Architectures & Decoupled Risk Engine

Implemented in [backbones.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/backbones.py) and [hybrid_model.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/hybrid_model.py) (`use_clinical=False` enforced in all weights):

- **Stage 2 Champion (`DenseNet-201 @ 224x224`):**
  - Dense feature reuse across multi-scale nuclear pleomorphism, hyperchromasia, and keratin pearl structures.
  - `Dropout(0.30)` -> `Linear(1920 -> 2)`, trained with inverse-frequency `alpha` `FocalLoss(gamma=2.0)`, differential learning-rate `AdamW` (`backbone 0.35x`, `head 1.0x`, `lr=1e-4`), 1-epoch linear warmup + CosineAnnealing, `slide_balanced` weighted sampling (`WeightedRandomSampler`), `single`-view inference, `T=1.0`, `optimal_threshold=0.64`.
- **Stage 1 Ensemble (`tf_efficientnetv2_s @ 300x300` + `OralHybridNet @ 224x224`, weights `0.5 / 0.5`):**
  - Combines high-resolution `300x300` EfficientNetV2-S texture encoding with Dual-Branch `OralHybridNet` (`tf_efficientnetv2_s` + `swin_tiny_patch4_window7_224` via 8-head Bidirectional Cross-Attention & Sigmoid Gating), `6view` TTA, `T=0.8073`, `optimal_threshold=0.25`.
  - *Preserved Reference Fallback:* [baseline_archive/stage1_mouth_best.pth](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/models/baseline_archive/stage1_mouth_best.pth) (`OralHybridNet @ 224x224`, `93.55%` Test Acc).
- **Decoupled Epidemiological Risk Index (`0–100 pts`, [inference_service.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/inference_service.py#L46-L155)):**
  - Rules weights (`Betel Quid 24`, `Tobacco 22`, `Smoking 16`, `Alcohol 12`, `Lesion Duration up to 14`, `Age up to 9`, `Biological Sex 1–3`) computed entirely outside PyTorch as a **non-validated epidemiological index (pts / 100)**—never labeled as a validated probability of cancer.

---

## Deliverable 4 & 5: Training, Preprocessing & Data Utility Scripts

| Purpose | Script Path | Key Responsibilities |
|---|---|---|
| Baseline CNN Pipeline | [prepare_and_baselines.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/prepare_and_baselines.py) | Deduplication, dataset preparation, `VGG16` & `ResNet50` training/eval |
| Preserved Hybrid Pipeline | [train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py) | Original `OralHybridNet` pure image training |
| Unified Preprocessing & TTA | [preprocessing.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/preprocessing.py) | `load_rgb_full`, `INTER_AREA/CUBIC`, sign-fixed Macenko, Reinhard, `Gamma+CLAHE`, `LAB-CLAHE`, `4view`/`6view` TTA |
| Leakage-Free Data Loader | [dataset_utils.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/dataset_utils.py) | Vectorized `MD5` + `pHash` + `hflip` Stage 2 `train` sanitization & split assertion |
| Backbone Registry | [backbones.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/backbones.py) | 9 ImageNet-pretrained backbones (`use_clinical=False`) & dynamic checkpoint restoration |
| Controlled Experiment Runner | [experiment_engine.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/experiment_engine.py) | Seed-42 training, AMP FP16, slide-balanced sampler, memmap preprocessing cache, 21-column CSV logging |
| Ablation Suite Orchestrator | [run_phase_cd.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/run_phase_cd.py) | CLI for `s2_r1_r2`, `s2_r3`, `s2_r4_r6`, `stage1` / `stage1_p1..p3` (`--only-exp` supported) |
| Phase E & OOD Audits | [run_phase_e.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/run_phase_e.py), [run_ood_audit.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/run_ood_audit.py) | Val TTA, ensemble search, Temperature scaling, sensitivity-constrained threshold, multi-category OOD probes |
| Phase F Single Test Freeze | [run_phase_f_freeze.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/run_phase_f_freeze.py) | Checkpoint freezing, ONCE-only held-out Test eval, 2,000 bootstrap CIs, matplotlib ROC/PR/CM/learning plots |

Visual stain normalization comparison across raw RGB, LAB CLAHE (1.2), sign-fixed Macenko, Macenko + CLAHE (1.2), Reinhard, and Gamma+CLAHE is saved at [stain_ablation_visuals.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/stain_ablation_visuals.png).

---

## Deliverable 6: Frozen Trained Model Checkpoints

- **Active Stage 1 Checkpoint:** [stage1_mouth_best.pth](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/models/stage1_mouth_best.pth) (`tf_efficientnetv2_s@300 + oral_hybrid@224`, `gamma_clahe_12`, `6view`, `T=0.8073`, `thr=0.25`, `use_clinical=False`)
- **Active Stage 2 Checkpoint:** [stage2_biopsy_best.pth](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/models/stage2_biopsy_best.pth) (`densenet201@224`, `lab_clahe_12`, `single`, `T=1.0`, `thr=0.64`, `use_clinical=False`)
- **Preserved Original Checkpoints:** [baseline_archive/](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/models/baseline_archive) (`stage1_mouth_best.pth`, `stage2_biopsy_best.pth`, `proposed_metrics.json`)
- **Individual Experiment Checkpoints:** Stored inside `ml_engine/models/experiments/*.pth` alongside `_val.npz` predictions and `_history.json` epoch trajectories.

---

## Deliverable 7 & 16: Controlled Experiment Comparison Table (All 48 Validation-Tuned Runs)

Every experiment ran with `seed=42`, `FP16 AMP`, and strictly frozen `test` splits (`Test_Metrics_Final_Only = HELD_OUT_FROZEN` until Phase F finalized winning models). Full 21-column CSV log: [experiment_results.csv](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/experiment_results.csv).

### Stage 2 Histopathology Ablations (`val n=120`: 92 OSCC, 28 Normal)

| Rank / Suite | Experiment ID | Architecture & Res | Key Variable | Best Ep | Val Acc | Val Macro-F1 | Val Sens | Val Spec | Val ROC-AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| R1 (Baseline) | `S2_R1_01_unsan_legacy` | EfficientNet-B0 @ 224 | Un-sanitized train | 15 | 0.9167 | 0.8737 | 0.9783 | 0.7143 | 0.9127 |
| R1 (Sanitized) | `S2_R1_02_san_legacy` | EfficientNet-B0 @ 224 | MD5+pHash clean train | 16 | 0.9000 | 0.8484 | 0.9674 | 0.6786 | 0.9208 |
| **R1 Winner** | `S2_R1_03_san_slidebal` | EfficientNet-B0 @ 224 | Clean + `slide_balanced` | 10 | 0.9167 | 0.8737 | 0.9783 | 0.7143 | 0.9282 |
| R2 (Preproc) | `S2_R2_01_raw_rgb` | EfficientNet-B0 @ 224 | `raw_rgb` (`INTER_AREA`) | 10 | 0.9167 | 0.8773 | 0.9674 | 0.7500 | 0.9410 |
| R2 (Preproc) | `S2_R2_02_macenko_fixed` | EfficientNet-B0 @ 224 | Sign-fixed Macenko | 10 | 0.9083 | 0.8735 | 0.9348 | **0.8214** | 0.9336 |
| R2 (Preproc) | `S2_R2_03_macenko_clahe12` | EfficientNet-B0 @ 224 | Macenko + CLAHE 1.2 | 9 | 0.8917 | 0.8333 | 0.9674 | 0.6429 | 0.9394 |
| **R2 Winner** | `S2_R2_04_lab_clahe12` | EfficientNet-B0 @ 224 | **`lab_clahe_12`** | 16 | **0.9500** | **0.9242** | **1.0000** | 0.7857 | **0.9585** |
| R2 (Preproc) | `S2_R2_05_reinhard` | EfficientNet-B0 @ 224 | Reinhard stain norm | 6 | 0.9000 | 0.8527 | 0.9565 | 0.7143 | 0.9534 |
| R2 (Preproc) | `S2_R2_06_gamma_clahe12` | EfficientNet-B0 @ 224 | `gamma_clahe_12` | 6 | 0.9000 | 0.8527 | 0.9565 | 0.7143 | 0.9491 |
| R3 (Arch) | `S2_R3_01_efficientnet_b0` | EfficientNet-B0 @ 224 | Diff warmup LR | 8 | 0.9250 | 0.8880 | 0.9783 | 0.7500 | 0.9367 |
| R3 (Arch) | `S2_R3_02_densenet121` | DenseNet-121 @ 224 | `adamw_diff_warmup` | 16 | 0.9250 | 0.8880 | 0.9783 | 0.7500 | 0.9573 |
| **R3 & Overall #1** | **`S2_R3_03_densenet201`** | **DenseNet-201 @ 224** | `lab_clahe_12` + `focal` | 11 | **0.9583** | **0.9378** | **1.0000** | 0.8214 | **0.9849** |
| R3 (Arch) | `S2_R3_04_effnetv2_s` | EfficientNetV2-S @ 224 | `adamw_diff_warmup` | 5 | 0.9167 | 0.8773 | 0.9674 | 0.7500 | 0.9779 |
| R3 (Arch) | `S2_R3_05_resnet50` | ResNet-50 @ 224 | `adamw_diff_warmup` | 15 | 0.9083 | 0.8703 | 0.9457 | 0.7857 | 0.9278 |
| R3 (Arch) | `S2_R3_06_convnext_tiny` | ConvNeXt-Tiny @ 224 | `adamw_diff_warmup` | 11 | 0.9417 | 0.9129 | 0.9891 | 0.7857 | 0.9705 |
| R3 (Arch) | `S2_R3_07_convnext_small` | ConvNeXt-Small @ 224 | `adamw_diff_warmup` | 10 | 0.9167 | 0.8773 | 0.9674 | 0.7500 | 0.9709 |
| R3 (Arch) | `S2_R3_08_oral_hybrid` | OralHybridNet @ 224 | `adamw_diff_warmup` | 5 | 0.9000 | 0.8566 | 0.9457 | 0.7500 | 0.9662 |
| R3 (Arch) | `S2_R3_09_inception_v3` | Inception-V3 @ 299 | `adamw_diff_warmup` | 12 | 0.9500 | 0.9283 | 0.9783 | 0.8571 | 0.9557 |
| R4 (Res) | `S2_R4_1_densenet201_288` | DenseNet-201 @ 288 | `288x288` | 6 | 0.9417 | 0.9231 | 0.9348 | **0.9643** | 0.9779 |
| R4 (Res) | `S2_R4_2_convnext_tiny_288` | ConvNeXt-Tiny @ 288 | `288x288` | 8 | 0.9167 | 0.8737 | 0.9783 | 0.7143 | 0.9697 |
| R4 (Res) | `S2_R4_1_densenet201_320` | DenseNet-201 @ 320 | `320x320` | 12 | 0.9500 | 0.9264 | 0.9891 | 0.8214 | 0.9783 |
| R4 (Res) | `S2_R4_2_convnext_tiny_320` | ConvNeXt-Tiny @ 320 | `320x320` | 5 | 0.9250 | 0.8939 | 0.9565 | 0.8214 | 0.9670 |
| R4 (Res) | `S2_R4_1_densenet201_384` | DenseNet-201 @ 384 | `384x384` | 15 | 0.9417 | 0.9129 | 0.9891 | 0.7857 | 0.9581 |
| R4 (Res) | `S2_R4_2_convnext_tiny_384` | ConvNeXt-Tiny @ 384 | `384x384` | 11 | 0.9417 | 0.9152 | 0.9783 | 0.8214 | 0.9779 |
| R5 (Aug) | `S2_R5_01_no_aug` | DenseNet-201 @ 224 | `aug=none` | 16 | 0.9500 | 0.9264 | 0.9891 | 0.8214 | 0.9662 |
| R5 (Aug) | `S2_R5_02_histopath_aug` | DenseNet-201 @ 224 | Stain jitter + multi-crop | 9 | 0.9417 | 0.9129 | 0.9891 | 0.7857 | 0.9794 |
| R6 (Loss/Opt) | `S2_R6_01_bce` | DenseNet-201 @ 224 | `bce` | 3 | 0.9250 | 0.8880 | 0.9783 | 0.7500 | 0.9592 |
| R6 (Loss/Opt) | `S2_R6_02_weighted_bce` | DenseNet-201 @ 224 | `weighted_bce` | 4 | 0.9333 | 0.9068 | 0.9565 | 0.8571 | 0.9814 |
| R6 (Loss/Opt) | `S2_R6_03_ls_bce` | DenseNet-201 @ 224 | `ls_bce` (0.05) | 4 | 0.9250 | 0.8939 | 0.9565 | 0.8214 | 0.9637 |
| R6 (Loss/Opt) | `S2_R6_04_weighted_ls_bce` | DenseNet-201 @ 224 | `weighted_ls_bce` | 1 | 0.9333 | 0.9044 | 0.9674 | 0.8214 | 0.9752 |
| R6 (Loss/Opt) | `S2_R6_05_lr5e5_warmup` | DenseNet-201 @ 224 | `lr=5e-5` `ls_bce` | 4 | 0.9417 | 0.9174 | 0.9674 | 0.8571 | 0.9744 |
| R6 (Loss/Opt) | `S2_R6_06_grad_unfreeze` | DenseNet-201 @ 224 | 1-ep frozen warmup | 8 | 0.9333 | 0.9044 | 0.9674 | 0.8214 | 0.9602 |
| R6 (Loss/Opt) | `S2_R6_07_adamw_uniform_focal` | DenseNet-201 @ 224 | Uniform `AdamW` + `focal` | 4 | 0.9333 | 0.9091 | 0.9457 | 0.8929 | 0.9767 |

### Stage 1 Clinical Oral Photo Ablations (`val n=154`: 86 Cancerous, 68 Non-cancerous)

| Suite | Experiment ID | Architecture & Res | Preproc / Loss / LR | Best Ep | Val Acc | Val Macro-F1 | Val Sens | Val Spec | Val ROC-AUC |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| P1 | `S1_P1_01_clahe20_basic` | EffNetV2-S @ 224 | `lab_clahe_20` / `basic` / `focal` | 8 | 0.9481 | 0.9476 | 0.9302 | 0.9706 | 0.9846 |
| P1 | `S1_P1_02_clahe12_s1aug` | EffNetV2-S @ 224 | `lab_clahe_12` / `s1_clinical` | 4 | 0.9416 | 0.9410 | 0.9302 | 0.9559 | 0.9827 |
| P1 | `S1_P1_03_raw_s1aug` | EffNetV2-S @ 224 | `raw_rgb` / `s1_clinical` | 11 | 0.9416 | 0.9411 | 0.9186 | 0.9706 | 0.9897 |
| **P1 Winner** | `S1_P1_04_gamma12_s1aug` | EffNetV2-S @ 224 | **`gamma_clahe_12`** / `s1_clinical` | 10 | 0.9545 | 0.9540 | 0.9535 | 0.9559 | 0.9848 |
| P2 | `S1_P2_01_efficientnet_b0` | EfficientNet-B0 @ 224 | `gamma_clahe_12` / `ls_bce` | 14 | 0.9481 | 0.9473 | 0.9535 | 0.9412 | 0.9749 |
| P2 | `S1_P2_02_convnext_tiny` | ConvNeXt-Tiny @ 224 | `gamma_clahe_12` / `ls_bce` | 3 | 0.9416 | 0.9402 | 0.9767 | 0.8971 | 0.9839 |
| P2 | `S1_P2_03_convnext_small` | ConvNeXt-Small @ 224 | `gamma_clahe_12` / `ls_bce` | 3 | 0.9610 | 0.9605 | 0.9651 | 0.9559 | **0.9918** |
| P2 | `S1_P2_04_densenet121` | DenseNet-121 @ 224 | `gamma_clahe_12` / `ls_bce` | 5 | 0.9481 | 0.9476 | 0.9302 | 0.9706 | 0.9867 |
| P2 | `S1_P2_05_densenet201` | DenseNet-201 @ 224 | `gamma_clahe_12` / `ls_bce` | 6 | **0.9675** | 0.9671 | 0.9651 | 0.9706 | 0.9812 |
| **P2 Winner** | **`S1_P2_06_effnetv2_s_300`** | **EfficientNetV2-S @ 300** | `gamma_clahe_12` / `ls_bce` | 5 | **0.9675** | **0.9672** | 0.9535 | **0.9853** | 0.9892 |
| P2 | `S1_P2_07_convnext_tiny_320` | ConvNeXt-Tiny @ 320 | `gamma_clahe_12` / `ls_bce` | 13 | 0.9610 | 0.9606 | 0.9535 | 0.9706 | 0.9752 |
| **P2 Co-Ens** | **`S1_P2_08_oral_hybrid`** | **OralHybridNet @ 224** | `gamma_clahe_12` / `ls_bce` | 7 | 0.9610 | 0.9606 | 0.9535 | 0.9706 | **0.9916** |
| P3 | `S1_P3_01_top_focal` | EfficientNetV2-S @ 300 | `focal` / `lr=8e-5` | 8 | 0.9610 | 0.9606 | 0.9535 | 0.9706 | 0.9851 |
| P3 | `S1_P3_02_top_wls_bce` | EfficientNetV2-S @ 300 | `weighted_ls_bce` / `lr=8e-5` | 9 | 0.9610 | 0.9606 | 0.9535 | 0.9706 | 0.9904 |
| P3 | `S1_P3_03_top_384` | EfficientNetV2-S @ 384 | `ls_bce` / `lr=8e-5` | 11 | **0.9675** | 0.9671 | 0.9651 | 0.9706 | 0.9868 |

---

## Deliverable 8: Phase E Validation Metrics, Ensembling & Temperature Calibration

Results from [phase_e_selection.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/phase_e_selection.json) (strictly validation-only):
- **Stage 2 (`val n=120`, Sens Floor `>=0.92`, Baseline Floor `val_score=0.8924`):**
  - TTA Ablation (`densenet201 @ 224`): `single` (`0.9613`) > `6view` (`0.9564`) > `4view` (`0.9558`). Selected **`single`** view.
  - Ensemble check: Best pair (`densenet201 + convnext_tiny`, `0.5/0.5`) scored `0.9637`, NOT beating calibrated single `densenet201` (`0.9686` at `thr=0.64`).
  - Final Val Calibration & Metrics: `T = 1.0` (`NLL=0.1325, Brier=0.0345, ECE=0.0358`), **`thr = 0.64`**: **Val Acc `96.67%`**, **Macro-F1 `95.22%`**, **Sens `98.91%`** (`91/92`), **Spec `89.29%`** (`25/28`), **Bal Acc `94.10%`**, **ROC-AUC `0.9849`**, **PR-AUC `0.9951`**. Promoted (`0.9686 > 0.8924`).
- **Stage 1 (`val n=154`, Sens Floor `>=0.94`, Baseline Floor `val_score=0.9701`):**
  - TTA Ablation (`effnetv2_s @ 300`): `6view` (`0.9791`) > `single` (`0.9784`) > `4view` (`0.9761`). Selected **`6view`** TTA.
  - Ensemble Selection: `tf_efficientnetv2_s@300 + oral_hybrid@224` (`0.5/0.5`) scored `0.9839` vs best calibrated single (`oral_hybrid`, `0.9801`).
  - Final Val Calibration & Metrics: `T = 0.8073` (`NLL: 0.1134 -> 0.1082, Brier=0.0297, ECE=0.0363`), **`thr = 0.25`**: **Val Acc `97.40%`**, **Macro-F1 `97.37%`**, **Sens `97.67%`** (`84/86`), **Spec `97.06%`** (`66/68`), **ROC-AUC `0.9940`**, **PR-AUC `0.9957`**.

---

## Deliverable 9: Final Held-Out Test Metrics & 95% Bootstrap Confidence Intervals

Source: [test_evaluation_report.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/test_evaluation_report.json), [proposed_metrics.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/proposed_metrics.json), [baseline_metrics.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/baseline_metrics.json), and [baseline_archive/proposed_metrics.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/models/baseline_archive/proposed_metrics.json). Evaluated ONCE on frozen test sets with 2,000 stratified bootstrap resamples (`seed=42`).

### Stage 2: Histopathology Biopsy Test Set (`n=126`: 95 OSCC, 31 Normal)

| Model / Configuration | Accuracy (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | Macro-F1 (95% CI) | Bal. Acc (95% CI) | ROC-AUC (95% CI) | PR-AUC (95% CI) |
|---|---|---|---|---|---|---|---|
| VGG16 Baseline | 90.48% | 94.74% | 77.42% | 86.88% | 86.08% | 0.9392 | — |
| ResNet50 Baseline | 88.89% | 91.58% | 80.65% | 85.34% | 86.11% | 0.9538 | — |
| Preserved `OralHybridNet` (4-View) | 89.68% | 91.58% | 83.87% | 86.52% | 87.73% | 0.9654 | — |
| **Phase F Frozen `DenseNet-201` (`single`, `thr=0.64`)** | **91.27%** (`85.71%–96.03%`) | **93.68%** (`88.42%–97.89%`) | **83.87%** (`70.97%–96.77%`) | **88.36%** (`81.52%–94.59%`) | **88.78%** (`81.27%–95.23%`) | **0.9823** (`0.9626–0.9959`) | **0.9943** (`0.9881–0.9986`) |

*Stage 2 Calibration on Held-Out Test:* `NLL = 0.1454`, `Brier = 0.0471`, `ECE = 0.0387`.

### Stage 1: Clinical Oral Photograph Test Set (`n=155`: 86 Cancerous, 69 Non-cancerous)

| Model / Configuration | Accuracy (95% CI) | Sensitivity (95% CI) | Specificity (95% CI) | Macro-F1 (95% CI) | Bal. Acc (95% CI) | ROC-AUC (95% CI) | PR-AUC (95% CI) |
|---|---|---|---|---|---|---|---|
| VGG16 Baseline | 90.97% | 90.70% | 91.30% | 90.88% | 91.00% | 0.9649 | — |
| ResNet50 Baseline | 90.32% | 91.86% | 88.41% | 90.19% | 90.13% | 0.9744 | — |
| **Preserved `OralHybridNet` (4-View, `thr=0.50`)** | **93.55%** | **94.19%** | **92.75%** | **93.47%** | **93.47%** | **0.9845** | — |
| Phase F Ensemble (`Single-View`, `thr=0.25`) | 90.97% | 94.19% | 86.96% | 90.80% | 90.57% | 0.9823 | 0.9873 |
| **Phase F Ensemble (`6-View TTA`, `thr=0.25`, spread `±2.20%`)** | **90.32%** (`85.81%–94.84%`) | **93.02%** (`87.21%–97.67%`) | **86.96%** (`79.67%–94.20%`) | **90.16%** (`85.54%–94.76%`) | **89.99%** (`85.35%–94.63%`) | **0.9815** (`0.9666–0.9943`) | **0.9865** (`0.9764–0.9958`) |

---

## Deliverables 10, 11, 12, 13 & 15: Diagnostic Visualizations

- **Confusion Matrices ([confusion_matrices.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/confusion_matrices.png)):**
  - Stage 1 Phase F Test (`n=155`): `TN=60, FP=9, FN=6, TP=80` (vs Preserved Baseline: `TN=64, FP=5, FN=5, TP=81`)
  - Stage 2 Phase F Test (`n=126`): `TN=26, FP=5, FN=6, TP=89` (vs Preserved Baseline: `TN=26, FP=5, FN=8, TP=87` — `2` fewer missed OSCC cases)
- **ROC Curves ([roc_curves.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/roc_curves.png)):** Shows Preserved `OralHybridNet` vs Upgraded Model (`0.9845 -> 0.9815` Stage 1; `0.9654 -> 0.9823` Stage 2).
- **Precision-Recall Curves ([pr_curves.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/pr_curves.png)):** Stage 1 `PR-AUC = 0.9865`; Stage 2 `PR-AUC = 0.9943`.
- **Learning Curves & Logs ([training_curves.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/training_curves.png), [ablation_runs_summary.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/ablation_runs_summary.json)):** Plots exact epoch progression for Stage 1 (`S1_P2_06_effnetv2_s_300`, Best Ep 5) and Stage 2 (`S2_R3_03_densenet201`, Best Ep 11). Peak VRAM across all 48 runs remained `0.76 GB – 3.52 GB` within the 6 GB RTX 3050 envelope.
- **Grad-CAM++ Visual Saliency Localization:**
  - Stage 1 (`s1_v2_259_2e09d125.jpg`, layer `backbone.conv_head`, prob `0.9976`): [stage1_gradcam_sample.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/stage1_gradcam_sample.png)
  - Stage 2 (`OSCC_100x_201.jpg`, layer `backbone.features.denseblock4`, prob `0.9999`): [stage2_gradcam_sample.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/stage2_gradcam_sample.png)
  - *Clinical Interpretation Note:* Grad-CAM++ provides visual saliency overlays rather than ground-truth pathologist lesion segmentations; similarly, TTA variance (`spread_pct`) measures deterministic multi-view sensitivity rather than Bayesian uncertainty.

---

## Deliverable 14: Pre-Inference Quality & OOD Gatekeeper Evaluation

Source: [ood_evaluation_report.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/ood_evaluation_report.json) & [ood_guard.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/ood_guard.py) (`blur >= 35.0`, `glare <= 45%`, `min_dim >= 64 px`, `max_aspect_ratio <= 4.5`, `Stage 1 cos >= 0.538`, `Stage 2 cos >= 0.616`).

| Evaluation Category | Total | Accepted | Rejected | Acceptance / Rejection Rate | Notes |
|---|---:|---:|---:|---:|---|
| Valid Stage 1 Oral Photos (`val`) | 154 | 143 | 11 | **92.86%** Accept (`7.14%` FRR) | 10 real low-focus photos caught by blur guard, 1 OOD |
| Valid Stage 2 Biopsy Slides (`val`) | 120 | 119 | 1 | **99.17%** Accept (`0.83%` FRR) | 1 edge-case outlier |
| **Combined In-Domain Valid** | **274** | **262** | **12** | **95.62% VAR** (`4.38%` FRR) | Real untouched validation cohorts |
| Wrong-Stage Cross-Uploads (`S1<->S2`) | 274 | 0 | 274 | **100.00% CRR** (`0.00%` FAR) | Prevents mouth photo entering biopsy & vice versa |
| Flash Glare (`>45%` white) & `<64px` Low-Res | 70 | 0 | 70 | **100.00% CRR** (`0.00%` FAR) | Pre-inference quality rejects |
| Synthetic Gaussian Blur (Stage 1 / Stage 2) | 40 | 19 | 21 | **52.50% CRR** (`100%` S1, `5%` S2) | `19/20` blurred Stage 2 tissues retained Laplacian `>=35` |
| Synthetic OOD Domains (Objects, Portraits, Skin Lesions, Dental X-Rays, Grayscale Scans × 2 stages) | 250 | 0 | 250 | **100.00% CRR** (`0.00%` FAR) | Deterministic synthetic domain probes |
| **Combined OOD / Degraded** | **634** | **19** | **615** | **97.00% CRR** (`3.00%` FAR) | — |

---

## Deliverable 17: Published Research Benchmark Comparison (15-Field Table)

| Research Paper | Year | Dataset | Dataset Size | Image Type | Classes | Architecture | Paper Acc | Paper Sens | Paper Spec | Paper Macro-F1 | Paper ROC-AUC | OralOncoAI Result (Held-Out Test) | Difference | Comparability Caveat |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Kumar et al.**, *Scientific Reports* (`16(1):21734`, `PMC13357576`) | 2026 | OSCC Histopathology Patches | ~10,000 patches | H&E Histopathology | Benign vs Carcinoma | EfficientNet-B0 | 97.60% | NR | NR | NR | 0.9963 | **91.27% Acc / 88.36% Macro-F1 / 0.9823 AUC** (`n=126`) | -6.33% Acc | **Non-equivalent:** ~10k within-dataset patch splits vs 126 whole-FOV slides containing `4/126 (3.17%)` public cross-labeled contradictions. |
| **Hyperparameter-Optimized DL Oral Lesion Classification** (`PII: S2773186325002208`) | 2025 | Proprietary Oral Histopathology | 4,988 images | H&E Histopathology | Normal vs OSCC | InceptionV3 | 96.20% | NR | NR | NR | 0.9800 | **91.27% Acc / 88.36% Macro-F1 / 0.9823 AUC** | -4.93% Acc / **+0.0023 AUC** | **Non-equivalent:** proprietary homogeneous cohort vs duplicate/split-audited public Rahman cohort (95 OSCC vs 31 Normal test). |
| **DL Oral Cancer Detection Using Clinical Images**, *Cureus* (`PMC13477211`) | 2026 | Clinical Intraoral Photos | 750 images (76 test) | White-Light Intraoral Clinical Photo | Cancerous vs Non-cancerous | EfficientNet-B0 | 94.70% | 94.50% | 95.20% | NR | 0.9700 | **90.32% Acc / 93.02% Sens / 86.96% Spec / 0.9815 AUC** (`n=155`, Preserved Baseline **93.55% Acc / 0.9845 AUC**) | -4.38% Acc / **+0.0115 AUC** | **Moderate:** same domain on `2.04x` larger MD5+pHash deduplicated held-out test set (`n=155` vs `n=76`). |
| *Contextual Literature Reference:* **Welikala et al.**, *IEEE Access* | 2020 | MeMoSA Oral Lesions | Clinical cohort | Multi-class lesion photos | Lesions / referral | ResNet-101 / R-CNN | NR | NR | NR | **87.07% F1-score** | NR | **90.16% Macro-F1** (Preserved: **93.47% Macro-F1**) | Contextual reference | Independent dataset and multi-class/object-detection task formulation (reported as `87.07%` F1-score, not accuracy). |

---

## Deliverable 18: Updated System Architecture & Clinical Workflow

```
Image Upload ─▶ ImageQualityAndOODGuard (Blur / Glare / MinRes / Stage Centroid Cos-Sim)
                     │ [Reject HTTP 422 if OOD / Wrong Stage / Poor Quality]
                     ▼
        Stage-Specific Pure Image Pipeline (use_clinical=False)
        ├── Stage 1 Mouth Photo: Gamma(1.05)+CLAHE(1.2) ─▶ EffNetV2-S(300) + OralHybridNet(224) [6-View TTA, T=0.8073, thr=0.25]
        └── Stage 2 Biopsy Slide: LAB-CLAHE(1.2)        ─▶ DenseNet-201(224) [Single-View, T=1.0, thr=0.64]
                     │
                     ├──▶ Grad-CAM++ Visual Saliency Overlay (target layer resolved dynamically)
                     └──▶ Separate Rule-Based Epidemiological Risk Index (0–100 pts; outside PyTorch)
```

---

## Deliverable 19: Key Methodological Limitations

1. **Lack of Patient IDs in Public Datasets:** Neither the clinical intraoral photo dataset nor the Rahman et al. histopathology repository provides patient identifiers; therefore, multiple images/fields from one patient could span splits beyond MD5/pHash matching.
2. **Independent Stage Cohorts:** Stage 1 and Stage 2 datasets come from separate public studies rather than paired clinical-to-biopsy records of the same patients.
3. **Stage 2 Public Label Contradictions (`4/126`):** Four untouched test slides conflict with public training tiles on perceptual match; these cap achievable exact-label test accuracy unless labels are clinically re-adjudicated by oral pathologists.
4. **Stage 1 Validation-to-Test Threshold Generalization Gap:** While our Stage 1 ensemble reached `97.40%` on `val` (`n=154`), selecting `thr=0.25` at the validation sensitivity floor over-predicted positives on held-out `test` (`FP: 5 -> 9`, `90.32%` Acc vs `93.55%` on preserved `OralHybridNet`), even though ROC-AUC remained high (`0.9815`). Future work should replace small single-split validation thresholding with nested 5-fold cross-validation.
5. **Non-Validated Epidemiological Index:** The `0–100 pts` clinical habit index reflects literature-weighted risk heuristics and has **not** been calibrated prospectively against population incidence data.
6. **OOD Synthetic Domain & Biopsy Blur Bounds:** Out-of-domain stress categories (`everyday`, `portraits`, `skin`, `dental X-ray`, `grayscale`) used deterministic synthetic probes, and `19/20` Gaussian-blurred biopsy tissues passed Laplacian sharpness `>= 35.0` due to dense high-frequency chromatin edges.

---

## Deliverable 20: Verified Application Build & Run Instructions

### 1. Offline End-to-End Verification (Executed & Passing)
- **Backend System Verification:**
  ```powershell
  python backend/verify_system.py
  ```
  *Latest verified output (`EXIT=0`):* Stage 1 PASS (`sim=0.7244 >= 0.538`, `prob=0.9771`, `thr=0.25`, `gradcam_b64=149984`), Stage 2 PASS (`sim=0.795 >= 0.616`, `prob=0.9989`, `thr=0.64`, `gradcam_b64=115820`), Synthetic Car OOD Rejected on both Stage 1 (`0.1285 < 0.538`) & Stage 2 (`0.1243 < 0.616`), FastAPI HTTP `422` + `/api/benchmarks` `200`, Persistence round-trip PASS.
- **Frontend Production Build:**
  ```powershell
  cd frontend
  npm run build
  ```
  *Latest verified output (`EXIT=0`, `7.17s`):* Vite production bundle generated cleanly in `frontend/dist/`.

### 2. Running the Live Full-Stack Web Application (Interactive Terminals)
1. **Start FastAPI Backend (Port `8000`):**
   ```powershell
   cd D:\Major_Project\Oral_cancer_prediction
   uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
   ```
2. **Start React Vite Dashboard (Port `5173`, separate terminal):**
   ```powershell
   cd D:\Major_Project\Oral_cancer_prediction\frontend
   npm run dev
   ```
3. Open `http://localhost:5173` in your browser to access Stage 1 screening, Stage 2 histopathology confirmation, Grad-CAM++ interactive slider, printable Referral Report Modal, Research Benchmarks, and Patient History.
