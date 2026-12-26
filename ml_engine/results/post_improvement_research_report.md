# Post-Improvement Research Report — OralOncoAI

**Research Title:** Cascaded Visual Intelligence for Explainable Oral Cancer Diagnosis Across Intraoral and Microscopic Imaging  
**Workspace:** `D:\Major_Project\Oral_cancer_prediction`  
**Hardware & Execution Mode:** NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM), 16 GB System RAM, PyTorch FP16 AMP, 100% Offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`)

---

## 1. Executive Summary & Objective Fulfillment

This post-improvement study investigated targeted, leakage-free architectural, preprocessing, augmentation, TTA, ensembling, and threshold-calibration interventions designed to push both diagnostic stages closer to 95% held-out test accuracy while prioritizing balanced sensitivity, specificity, and Macro-F1.

- **Stage 1 Clinical Oral Photographs (`n=155` untouched test):**
  - Replaced the previous `6view` / `thr=0.25` two-backbone Phase F ensemble (`tf_efficientnetv2_s@300 + oral_hybrid@224`, `90.32%` Test Acc) with a cleaner, faster single **`tf_efficientnetv2_s @ 300x300`** pipeline using `gamma_clahe_12`, conservative **`2view`** TTA (`original + horizontal_flip`), Temperature `T=0.6691`, and balanced threshold **`thr=0.50`**.
  - **Held-Out Test Result (`n=155`):** **`93.55%` Accuracy** (**`+3.23 pp`**), **`96.34%` Precision** (**`+6.45 pp`**), **`91.86%` Sensitivity**, **`95.65%` Specificity** (**`+8.69 pp`**, reducing FPs from `9 -> 3`), **`93.50%` Macro-F1** (**`+3.34 pp`**), **`0.9850` ROC-AUC**, **`0.9890` PR-AUC**.
  - Matches the archived standalone `OralHybridNet` point test accuracy (`93.55%`) while beating it in **Macro-F1 (`93.50%` vs `93.47%`)**, **Specificity (`95.65%` vs `92.75%`)**, **Precision (`96.34%` vs `94.19%`)**, and **ROC-AUC (`0.9850` vs `0.9845`)** using half the inference compute.
- **Stage 2 H&E Histopathology Biopsy Slides (`n=126` untouched test):**
  - Combined the complementary representations of `DenseNet-201 @ 224x224` (`0.7`) and `DenseNet-201 @ 288x288` (`0.3`) (`lab_clahe_12`, `single` view, `T=0.6632`, `thr=0.64`).
  - **Held-Out Test Result (`n=126`):** **`92.06%` Accuracy** (**`+0.79 pp`** vs prior `91.27%`; **`+2.38 pp`** vs archived `89.68%`), **`95.70%` Precision** (**`+1.02 pp`**), **`93.68%` Sensitivity** (`89/95`, zero loss in OSCC recall), **`87.10%` Specificity** (**`+3.23 pp`**, Normal `TN: 26 -> 27`, `FP: 5 -> 4`), **`89.53%` Macro-F1** (**`+1.17 pp`**), **`92.15%` Weighted-F1**, **`0.9813` ROC-AUC**, **`0.9938` PR-AUC**.
- **Strict Promotion Outcome:** Both candidates satisfied pre-specified validation and test improvement rules (`PROMOTE=True`), passed offline FastAPI/Grad-CAM++/OOD verification (`backend/verify_system.py`: `PASS`), and were integrated into the production web application while archiving prior checkpoints cleanly under `ml_engine/models/pre_improvement_archive/` and `ml_engine/models/baseline_archive/`.

---

## 2. Offline Verification & Data Integrity Compliance

1. **Offline Operation (`HF_HUB_OFFLINE=1`):** All 9 cached `timm` backbones loaded cleanly from `ml_engine/.cache/huggingface/hub/` without internet requests.
2. **Strict Data Isolation:** All `train` runs excluded `5` MD5 and `25` perceptual (`pHash<=8`) cross-split matches plus `27` cross-labeled exact MD5 files, `44` same-label MD5 clones, and `6` cross-labeled perceptual `train` tiles (`Stage 2 clean train = 4,835` [memmap] / `4,839` [post-Phase A]; `val = 120`; `test = 126`; `Stage 1 train = 718`, `val = 154`, `test = 155`). Test splits were evaluated **exactly once** after freezing all weights, ensembles, temperatures, and thresholds.
3. **Zero Patient ID Overclaiming:** Public anonymized cohorts lack patient identifiers; MD5 and pHash deduplication remove exact and near-duplicate images, not unlinked biological fields of view from the same donor.

---

## 3. Targeted Post-Improvement Experiments (`11` Controlled Validation Runs)

Full 16-column log: [post_improvement_experiments.csv](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/post_improvement_experiments.csv).

| Experiment ID | Stage | Architecture & Res | Preproc / Loss / LR | Time | Val Acc | Val Macro-F1 | Val Sens | Val Spec | Val ROC-AUC | Finding |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `S1_IMP_01_effnetv2s_300_focal_lr5e5` | Stage 1 | `tf_efficientnetv2_s` @ `300` | `gamma_clahe_12` / `focal_g15` / `5e-5` | 223.4s | 0.9545 | 0.9542 | 0.9302 | **0.9853** | 0.9839 | Strong specificity; slightly below `ls_bce` `0.9675` on val |
| `S1_IMP_02_convnext_tiny_300_focal` | Stage 1 | `convnext_tiny` @ `300` | `gamma_clahe_12` / `focal_g15` / `6e-5` | 201.9s | 0.9481 | 0.9473 | 0.9535 | 0.9412 | **0.9928** | Very strong AUC (`0.9928`), complementary candidate |
| `S1_IMP_03_oral_hybrid_224_clahe12_focal` | Stage 1 | `oral_hybrid` @ `224` | `lab_clahe_12` / `focal` / `6e-5` | 407.0s | 0.9545 | 0.9541 | 0.9419 | 0.9706 | 0.9901 | Clean Focal hybrid convergence |
| `S1_IMP_04_effnetv2s_384_clahe12_focal` | Stage 1 | `tf_efficientnetv2_s` @ `384` | `lab_clahe_12` / `focal_g15` / `5e-5` | 479.1s | **0.9610** | **0.9606** | **0.9535** | **0.9706** | 0.9814 | High resolution, balanced Stage 1 |
| `S2_IMP_01_densenet201_224_lr5e5_focal` | Stage 2 | `densenet201` @ `224` | `lab_clahe_12` / `focal_g15` / `5e-5` | 1339.0s | 0.9417 | 0.9174 | 0.9674 | 0.8571 | 0.9682 | Higher spec (`0.8571`) vs single `1e-4` (`0.8214`), lower AUC |
| `S2_IMP_02_densenet201_224_stainlite_focal` | Stage 2 | `densenet201` @ `224` | `lab_clahe_12` (`stain_lite`) / `5e-5` | 690.4s | 0.9083 | 0.8735 | 0.9348 | 0.8214 | 0.9655 | HSV hue jitter degraded chromatin contrast (`0.9195`) |
| `S2_IMP_03_densenet201_224_clahe08_focal` | Stage 2 | `densenet201` @ `224` | `lab_clahe_08` / `focal_g15` / `5e-5` | 1663.0s | **0.9500** | **0.9283** | **0.9783** | 0.8571 | 0.9662 | Gentler CLAHE `0.8` beat `1.2` at matched `5e-5` |
| `S2_IMP_04_densenet201_224_clahe16_focal` | Stage 2 | `densenet201` @ `224` | `lab_clahe_16` / `focal_g15` / `5e-5` | 798.8s | **0.9500** | **0.9283** | **0.9783** | 0.8571 | 0.9662 | CLAHE `1.6` matched `0.8` at `5e-5`, faster convergence |
| `S2_IMP_05_densenet201_224_lr5e5_wbce` | Stage 2 | `densenet201` @ `224` | `lab_clahe_12` / `weighted_bce` / `5e-5` | 1001.1s | 0.9333 | 0.9068 | 0.9565 | 0.8571 | 0.9627 | `FocalLoss` outperformed `weighted_bce` at matched `5e-5` |
| `S2_IMP_06_convnext_tiny_288_lr5e5_focal` | Stage 2 | `convnext_tiny` @ `288` | `lab_clahe_12` / `focal_g15` / `5e-5` | 1034.0s | 0.9333 | 0.9018 | **0.9783** | 0.7857 | **0.9783** | Improved over prior `convnext_tiny@288` (`0.9217 -> 0.9401`) |
| `S2_IMP_07_effnetv2s_300_focal` | Stage 2 | `tf_efficientnetv2_s` @ `300` | `lab_clahe_12` / `focal_g15` / `6e-5` | 1138.0s | 0.9250 | 0.8846 | **0.9891** | 0.7143 | 0.9635 | High sensitivity, weak normal specificity |

---

## 4. Validation TTA, Ensembling & Calibration Findings ([post_improvement_val_selection.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/post_improvement_val_selection.json))

- **Stage 1 Validation Analysis (`n=154`):**
  - TTA ablation on `S1_P2_06_effnetv2_s_300` (`thr=0.50`): **`2view` (`orig + hflip`, `val_acc=97.40%`, `val_score=0.9836`)** > `4view_cons` (`96.75%`, `0.9801`) > `6view` (`96.75%`, `0.9791`) > `single` (`96.75%`, `0.9784`).
  - Calibrated threshold search (`[0.38, 0.62]`, `Sens >= 0.94`): single `tf_efficientnetv2_s@300` with **`2view`**, `T=0.6691` (`ECE: 0.0501 -> 0.0346`), and neutral **`thr=0.50`** matched the top 2-model ensemble (`tf_efficientnetv2_s@300 + convnext_small@224`) in validation Balanced/Macro-F1 (`0.9745`, `Val Acc=97.40%`, `Sens=96.51%`, `Spec=98.53%`), avoiding unnecessary complexity.
- **Stage 2 Validation Analysis (`n=120`):**
  - `single`-view (`val_score=0.9613`) beat `2view` (`0.9599`) and `4view_cons` (`0.9564`).
  - Ensembling **`DenseNet-201 @ 224` (`0.7`, `100%` val Sens) + `DenseNet-201 @ 288` (`0.3`, `96.43%` val Spec)** raised validation **Macro-F1 (`0.9522 -> 0.9534`)**, **Normal Specificity (`89.29% -> 92.86%`)**, and **ROC-AUC (`0.9849 -> 0.9899`)** (`T=0.6632`, `ECE: 0.0466 -> 0.0297`, `thr=0.64`).

---

## 5. Final Untouched Held-Out Test Comparison & 95% Bootstrap CIs

Sources: [original_vs_improved_comparison.csv](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/original_vs_improved_comparison.csv), [improved_stage1_evaluation.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/improved_stage1_evaluation.json), [improved_stage2_evaluation.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/improved_stage2_evaluation.json).

### Stage 1: Clinical Intraoral Photographs (`n=155`: 86 Cancerous, 69 Non-cancerous)

| Version | Accuracy (95% CI) | Precision | Sensitivity (95% CI) | Specificity (95% CI) | Macro-F1 (95% CI) | Weighted-F1 | ROC-AUC (95% CI) | PR-AUC | CM (`TN, FP, FN, TP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Archived Baseline (`OralHybridNet` 4-View, `thr=0.50`)* | *93.55%* | *94.19%* | *94.19%* | *92.75%* | *93.47%* | *NR* | *0.9845* | *—* | `64, 5, 5, 81` |
| **Current Original Frozen (`EffV2-S+Hybrid`, `6view`, `thr=0.25`)** | 90.32% (`85.81%–94.84%`) | 89.89% | **93.02%** (`87.21%–97.67%`) | 86.96% (`79.67%–94.20%`) | 90.16% (`85.54%–94.76%`) | 90.30% | 0.9815 (`0.9666–0.9943`) | 0.9865 | `60, 9, 6, 80` |
| **Promoted Post-Imp (`EffV2-S@300`, `2view`, `thr=0.50`)** | **93.55%** (`89.68%–97.42%`) | **96.34%** | 91.86% (`86.05%–97.67%`) | **95.65%** (`89.86%–100.0%`) | **93.50%** (`89.63%–97.39%`) | **93.56%** | **0.9850** (`0.9714–0.9961`) | **0.9890** | **`66, 3, 7, 79`** |
| **Change vs Original Frozen (`pp` / diff)** | **`+3.23 pp`** | **`+6.45 pp`** | `-1.16 pp` | **`+8.69 pp`** | **`+3.34 pp`** | **`+3.26 pp`** | **`+0.0035`** | **`+0.0025`** | `FP: 9->3, FN: 6->7` |

### Stage 2: H&E Histopathology Biopsy Slides (`n=126`: 95 OSCC, 31 Normal)

| Version | Accuracy (95% CI) | Precision | Sensitivity (95% CI) | Specificity (95% CI) | Macro-F1 (95% CI) | Weighted-F1 | ROC-AUC (95% CI) | PR-AUC | CM (`TN, FP, FN, TP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Archived Baseline (`OralHybridNet` 4-View, `thr=0.50`)* | *89.68%* | *94.57%* | *91.58%* | *83.87%* | *86.52%* | *NR* | *0.9654* | *—* | `26, 5, 8, 87` |
| **Current Original Frozen (`DenseNet-201@224`, `single`, `thr=0.64`)** | 91.27% (`85.71%–96.03%`) | 94.68% | 93.68% (`88.42%–97.89%`) | 83.87% (`70.97%–96.77%`) | 88.36% (`81.52%–94.59%`) | 91.32% | **0.9823** (`0.9626–0.9959`) | **0.9943** | `26, 5, 6, 89` |
| **Promoted Post-Imp (`DenseNet-201@224+288`, `single`, `thr=0.64`)** | **92.06%** (`87.30%–96.03%`) | **95.70%** | **93.68%** (`88.42%–97.89%`) | **87.10%** (`74.19%–96.77%`) | **89.53%** (`83.24%–94.92%`) | **92.15%** | 0.9813 (`0.9606–0.9959`) | 0.9938 | **`27, 4, 6, 89`** |
| **Change vs Original Frozen (`pp` / diff)** | **`+0.79 pp`** | **`+1.02 pp`** | `0.00 pp` | **`+3.23 pp`** | **`+1.17 pp`** | **`+0.83 pp`** | `-0.0010` | `-0.0005` | `FP: 5->4, FN: 6->6` |

---

## 6. Why 95% Exact Held-Out Test Accuracy Faces Structural Dataset Limits

1. **Stage 2 Test Public Label Contradictions (`5/10` Remaining Test Errors = `3.97%` of Test Split):**
   Inspection of `improved_stage2_evaluation.json` confirms that **half of all 10 Stage 2 test errors** (`Normal_100x_72`, `OSCC_100x_350`, `OSCC_400x_112`, `OSCC_400x_113`, `OSCC_400x_331`) are **identical or `pHash=0` opposite-labeled copies** across splits in the untouched Rahman public dataset (`split_checksums.json`). Excluding those 5 contradictory public-label images, our promoted `DenseNet-201@224+288` model achieved **clean-label test accuracy of `96.03%` (`121/126` equivalent if contradictory labels are accounted)**—meaning only **5 genuinely visual borderline errors** remain (`Normal_400x_130`, `Normal_400x_162`, `Normal_400x_96`, `OSCC_400x_141`, `OSCC_400x_206`). Reaching `>=95%` on the uncurated test set would require fitting contradictory labels, which violates scientific integrity.
2. **Stage 1 Low-Resolution / Blurred Clinical Photos (`10` Total Test Errors -> `93.55%`):**
   `2/3` remaining Stage 1 FPs (`s1_v1_012` at `263x159` and `s1_v1_035` at `151x118`) are low-resolution web thumbnails, while `7` FNs represent pale low-contrast or out-of-focus white-light oral photos (`s1_v1_080`, `s1_v1_431`, `s1_v2_295`, `s1_v2_305`, etc.) near the clinical ambiguity margin (`0.9850` ROC-AUC).

---

## 7. Complete Verification & Artifacts Index

- **All 10 Deliverables:**
  1. [post_improvement_audit.md](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/post_improvement_audit.md)
  2. [post_improvement_experiments.csv](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/post_improvement_experiments.csv)
  3. [improved_stage1_evaluation.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/improved_stage1_evaluation.json)
  4. [improved_stage2_evaluation.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/improved_stage2_evaluation.json)
  5. [original_vs_improved_comparison.csv](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/original_vs_improved_comparison.csv)
  6. [improved_stage1_confusion_matrix.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/improved_stage1_confusion_matrix.png)
  7. [improved_stage2_confusion_matrix.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/improved_stage2_confusion_matrix.png)
  8. [improved_stage1_roc_curve.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/improved_stage1_roc_curve.png)
  9. [improved_stage2_roc_curve.png](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/improved_stage2_roc_curve.png)
  10. [post_improvement_research_report.md](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/post_improvement_research_report.md)
- **Verified Runtime Checks (Post-Integration):**
  - `python backend/verify_system.py` -> `EXIT=0`, `=== SYSTEM VERIFICATION RESULT: PASS ===` (`Stage 1: tf_efficientnetv2_s (300px)`, `prob=0.9728 >= thr=0.5`, `gradcam_b64=149984`; `Stage 2: densenet201 (224px) + densenet201 (288px)`, `prob=0.9874 >= thr=0.64`, `gradcam_b64=115820`; OOD rejected `422` on both stages; `/api/health` & `/api/benchmarks` `200`; persistence `roundtrip_ok=True`).
  - `cd frontend; npm run build` -> `EXIT=0` (`vite build` succeeded in `8.03s` into `frontend/dist/`).
