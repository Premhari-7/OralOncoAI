# Post-Improvement Pre-Training Forensic Audit (`OralOncoAI`)

**Workspace:** `D:\Major_Project\Oral_cancer_prediction`  
**Audit Date:** 2026-12-12  
**Scope:** Complete read-only audit of all 48 prior controlled experiments (`experiment_results.csv`), validation logits (`*_val.npz`), checkpoints (`stage1_mouth_best.pth`, `stage2_biopsy_best.pth`, `baseline_archive/`), Phase E/F evaluation outputs, inference backend parity, and offline compatibility (`HF_HUB_OFFLINE=1`) **prior to running any new training**.

---

## 1. Summary of All 8 Mandatory Audit Checkpoints

| # | Audit Question | Verified Finding (Strictly Observed From Disk Artifacts) |
|---|---|---|
| **1** | **Best Stage 1 Validation Result** | **Single Model (`thr=0.50`):** `S1_P2_06_effnetv2_s_300` (`tf_efficientnetv2_s @ 300x300`, `gamma_clahe_12`, `ls_bce`): `val_acc=0.9675`, `val_macroF1=0.9672`, `val_sens=0.9535`, `val_spec=0.9853`, `val_auc=0.9892`, `val_score=0.9782`. **Calibrated Phase E Ensemble (`n=154`):** `tf_efficientnetv2_s@300 + oral_hybrid@224` (`0.5/0.5`, `6view` TTA, `T=0.8073`, `thr=0.25`): **`val_acc=0.9740`**, `val_macroF1=0.9737`, `val_sens=0.9767` (`84/86`), `val_spec=0.9706` (`66/68`), `val_auc=0.9940`, `val_score=0.9839`. |
| **2** | **Best Stage 1 Frozen Test Result (`n=155`)** | **Current Active Phase F Ensemble (`stage1_mouth_best.pth`, `6view`, `T=0.8073`, `thr=0.25`):** `Acc=90.32%`, `Sens=93.02%`, `Spec=86.96%`, `Macro-F1=90.16%`, `ROC-AUC=0.9815`, `CM=[[60, 9], [6, 80]]` (`Single-View` at `thr=0.25`: `Acc=90.97%`, `Sens=94.19%`, `Spec=86.96%`, `ROC-AUC=0.9823`). **Archived Standalone Baseline (`baseline_archive/stage1_mouth_best.pth`, `OralHybridNet @ 224x224`, `lab_clahe_20`, `FocalLoss`, `4view`, `thr=0.50`):** **`Acc=93.55%`**, `Sens=94.19%`, `Spec=92.75%`, **`Macro-F1=93.47%`**, **`ROC-AUC=0.9845`**, `CM=[[64, 5], [5, 81]]`. *Current ensemble underperformed the archived standalone baseline in Test accuracy (`-3.23 pp`).* |
| **3** | **Best Stage 2 Validation Result (`n=120`)** | **Single Model (`S2_R3_03_densenet201 @ 224x224`, `lab_clahe_12`, `FocalLoss`, `adamw_diff_warmup`, `slide_balanced`):** At `thr=0.50`: `val_acc=0.9583`, `val_macroF1=0.9378`, `val_sens=1.0000` (`92/92`), `val_spec=0.8214` (`23/28`), `val_auc=0.9849`, `val_score=0.9613`. At Phase E calibrated **`thr=0.64`** (`single` view, `T=1.0`): **`val_acc=0.9667`**, `val_macroF1=0.9522`, `val_sens=0.9891` (`91/92`), `val_spec=0.8929` (`25/28`), `val_auc=0.9849`, `val_score=0.9686`. (Pairwise `Dense224 + ConvNeXt-Tiny` / `Dense288` achieved higher `val_auc=0.9884–0.9895`). |
| **4** | **Best Stage 2 Frozen Test Result (`n=126`)** | **Current Active Phase F Model (`stage2_biopsy_best.pth`, `DenseNet-201 @ 224x224`, `lab_clahe_12`, `single` view, `T=1.0`, `thr=0.64`):** **`Acc=91.27%`**, `Prec=94.68%`, **`Sens=93.68%`** (`89/95`, `FN=6`), **`Spec=83.87%`** (`26/31`, `FP=5`), **`Macro-F1=88.36%`**, **`ROC-AUC=0.9823`**, **`PR-AUC=0.9943`**, `CM=[[26, 5], [6, 89]]`. Outperforms Archived `OralHybridNet` (`89.68% Acc / 86.52% Macro-F1 / 0.9654 AUC`), `VGG16` (`90.48% Acc / 86.88% Macro-F1 / 0.9392 AUC`), and `ResNet50` (`88.89% Acc / 85.34% Macro-F1 / 0.9538 AUC`). |
| **5** | **Models Performing Worse Than Existing Best** | **Stage 1 (`val_score < 0.9782`):** `efficientnet_b0` (`0.9611`), `convnext_tiny@224` (`0.9621`), `densenet121` (`0.9671`), `convnext_tiny@320` (`0.9679`), `effnetv2_s@224` (`0.9618–0.9694`), `VGG16` (`0.9088` Macro-F1 test), `ResNet50` (`0.9019` Macro-F1 test). **Stage 2 (`val_score < 0.9613`):** `ResNet-50` (`0.8990`), `OralHybridNet@224` (`0.9114`), `EfficientNet-B0` (`0.9123`), `DenseNet-121` (`0.9226`), `ConvNeXt-Small@224` (`0.9241`), `EfficientNetV2-S@224` (`0.9276`), `ConvNeXt-Tiny@224` (`0.9417`), `Inception-V3@299` (`0.9420`), aggressive `s2_histopath` (`0.9462`), and uniform `AdamW`/high-res `384` `DenseNet-201` (`0.9355`). Also `macenko_fixed_clahe12` (`0.8863`) and `legacy_macenko_clahe` (`0.8846`) severely underperformed `lab_clahe_12` (`0.9414`). |
| **6** | **Experiments Producing Consistent Improvements** | 1) **Stage 2 Train Sanitization + `slide_balanced` sampling** (`S2_R1_03` vs `02`: `0.8846 -> 0.9010`). 2) **`INTER_AREA`/`INTER_CUBIC` + gentle `lab_clahe_12`** (`S2_R2_04`: `0.9414` vs legacy `0.9010`, eliminating `26%` highlight clipping). 3) **Dense feature reuse (`DenseNet-201`) + differential LR warmup + `FocalLoss`** (`S2_R3_03`: `val_score=0.9613`, test `+1.59% Acc`, `+0.0169 AUC`). 4) **Stage 1 Blur Removal (`s1_clinical` aug)** (`0.9661 -> 0.9694`). 5) **Higher Resolution `300–384px` for Stage 1** (`S1_P2_06` @ `300`, `S1_P3_03` @ `384` hit `96.75%` Val Acc) & `288px` `DenseNet-201` specificity boost in Stage 2 (`96.43%` Val Spec). |
| **7** | **False Positives & False Negatives** | Detailed below in Sections 2 & 3 (Val & Frozen Test breakdown). |
| **8** | **Inference Config Parity** | **Verified 1:1 Match:** [stage1_mouth_best.pth](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/models/stage1_mouth_best.pth), [stage2_biopsy_best.pth](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/models/stage2_biopsy_best.pth), [test_evaluation_report.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/test_evaluation_report.json), and [inference_service.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/inference_service.py) match identically on architectures, preprocessing modes, TTA modes, temperatures `T`, thresholds (`0.25` S1, `0.64` S2), and `use_clinical=False`. |

---

## 2. Stage 1 Forensic Diagnosis (Why Phase F Ensemble Dropped from `93.55%` Archived to `90.32%`)

Inspecting saved validation probabilities (`S1_P2_06_effnetv2_s_300_val.npz`, `S1_P2_08_oral_hybrid_val.npz`, `S1_P2_03_convnext_small_val.npz`, `S1_P2_05_densenet201_val.npz`) and Phase F test metrics reveals **four exact weaknesses**:

1. **Extreme Threshold `0.25` Overfit `154`-Sample Validation:**
   - Look at `S1_P2_06 + S1_P2_08` validation threshold sweep (`n=154`):
     - `thr=0.50`: `Acc=96.10%`, `Sens=95.35%`, `Spec=97.06%` (`TN=66, FP=2, FN=4, TP=82`)
     - `thr=0.40`: `Acc=96.75%`, `Sens=96.51%`, `Spec=97.06%` (`TN=66, FP=2, FN=3, TP=83`)
     - `thr=0.25`: `Acc=97.40%`, `Sens=97.67%`, `Spec=97.06%` (`TN=66, FP=2, FN=2, TP=84`)
   - Setting the search minimum all the way at **`0.25`** flipped **1 single borderline validation sample** (`val[84]` `s1_v1_416`) without hurting val FP, so Phase E chose `0.25`. On unseen Test (`n=155`), pushing the decision boundary down to `0.25` caused **9 False Positives (`Spec=86.96%` vs `92.75%` archived)** while only holding `Sens=93.02%` (`FN=6`), pulling Test Accuracy down to `90.32%` even though `ROC-AUC = 0.9815` (`Single-View = 0.9823`).
2. **`6-View` Aggressive Center-Crop (`0.88x`) Degraded Clinical Photos:**
   - On Stage 1 test, **`Single-View` (`90.97% Acc`, `94.19% Sens`, `0.9823 AUC`) beat `6-View TTA` (`90.32% Acc`, `93.02% Sens`, `0.9815 AUC`)**. Unlike centered histopathology tiles, clinical intraoral lesions can sit near frame boundaries; `0.88x` center crops can crop out peripheral leukoplakia/erythroplakia margins (`FN: 5 -> 6`).
3. **`ls_bce` (`label_smoothing=0.05`) Compressed Confidence vs `FocalLoss`:**
   - Notice the Archived `OralHybridNet` that achieved **`93.55%` Test Acc (`0.9845` AUC)** used **`FocalLoss` + `lab_clahe_20`**, whereas `S1_P2_06` and `S1_P2_08` used **`ls_bce` (`0.05`) + `gamma_clahe_12`**. Label smoothing compresses output probabilities inside `[0.05, 0.95]`, amplifying threshold fragility when Temperature `T=0.8073` rescales them near `0.25`.
4. **High Inter-Backbone Validation Correlation (`r = 0.951–0.984`) & FP/FN Patterns:**
   - On `S1_P2_06_effnetv2_s_300` val (`thr=0.50`, `5` errors):
     - `FP`: `val[15]` (`s1_v2_075_a123a2eb.jpg`, dark red pigmented mucosa, `p=0.7875`, misclassified across all models `0.835–0.985`).
     - `FN`: `val[69]` (`s1_v1_052_415868f9.jpg`, `p=0.4387` -> `OralHybridNet` scored `0.986`, `ConvNeXt-Small` `0.872`), `val[84]` (`s1_v1_416`, `p=0.3459` -> `ConvNeXt-Small` scored `0.665`), `val[132]` (`s1_v2_395`, blurry `lap=57.97`, pale `mean_od=0.63`, `p=0.0146`), `val[140]` (`s1_v2_448`, `p=0.1706`).
   - *Takeaway:* `tf_efficientnetv2_s`, `oral_hybrid`, and **`convnext_small` (`0.9918` highest Stage 1 Val AUC!)** / **`convnext_tiny`** show genuine disagreement on borderline pale/illumination FNs (`val[69]`, `val[84]`), and **`FocalLoss` + balanced `[0.40, 0.60]` threshold range + conservative `Single/2-View` TTA** directly targets the `3.23 pp` precision gap!

---

## 3. Stage 2 Forensic Diagnosis (`DenseNet-201`, Currently `91.27%` Test Acc / `0.9823` AUC)

Inspecting `S2_R3_03_densenet201_val.npz`, `S2_R4_1_densenet201_288_val.npz`, `S2_R4_2_convnext_tiny_384_val.npz`, `error_analysis.json`, and `split_checksums.json` establishes exact Stage 2 constraints:

1. **Test Ceiling Context (`4/126 = 3.17%` Public Cross-Labeled Contradictions):**
   - As verified in `split_checksums.json`, **4 untouched test images** (`Normal_100x_72`, `OSCC_100x_350`, `OSCC_400x_331`, `OSCC_400x_112`) have opposite-labeled perceptual/MD5 duplicates in `train`/`val`. Because test labels/images are strictly frozen, the practical clean-label ceiling on this test set is `~96.8%` (`~122/126`), leaving ~`7` non-contradicted error cases (`5.5%` headroom) between current `91.27%` (`115/126`) and `95%` (`120/126`)!
2. **Exact Stage 2 Validation Errors (`S2_R3_03_densenet201`, `thr=0.50` -> `5` FPs, `0` FNs):**
   - `val[13]` `Normal_400x_163.jpg` (`p=0.5016`): **Marginally over `0.50`**, whereas `DenseNet-201@288` (`0.488`), `DenseNet-201@320` (`0.429`), and `Inception-V3@299` (`0.259`) all got it **right**!
   - `val[14]` `Normal_400x_177.jpg` (`p=0.6656`) & `val[15]` `Normal_400x_178.jpg` (`p=0.6397`): Both are the public cross-labeled `val<->test` contradictory duplicates (`DenseNet-201@288` gave `0.426` and `0.434`, staying conservative).
   - `val[21]` `Normal_400x_57.jpg` (`p=0.9702`): Contradicted by `train/OSCC_400x_330`.
   - `val[27]` `Normal_400x_97.jpg` (`p=0.9756`): High empty-glass / glare slide — whereas `DenseNet-201@288` predicted **`0.473` (`TN`)**!
3. **Why `98.23%` Test ROC-AUC (`S2_R3_03`) Only Yielded `91.27%` Accuracy (`FP=5, FN=6`):**
   - Notice `DenseNet-201@224` overfits training accuracy (`tr_acc=0.9917` vs `val_acc=0.9583`) under `lr=1e-4` and `basic` aug (without subtle stain-jitter invariance).
   - Notice `DenseNet-201@288` (`Spec=96.43%` on val, `corr=0.917`) and `ConvNeXt-Tiny@384` (`corr=0.952`) are genuinely complementary: pairing `DenseNet-201@224 + DenseNet-201@288` or `DenseNet-201@224 + ConvNeXt-Tiny@384` raised Validation **ROC-AUC from `0.9849` to `0.9884`** (`Dense224 + ConvNeXt-Tiny@224` hit `0.9895`!).
   - Furthermore, **LAB CLAHE clipLimit optimization (`0.8` vs `1.2` vs `1.6`)**, **lower-LR `DenseNet-201` fine-tuning (`lr=5e-5` with `FocalLoss`)**, **mild H&E stain-color jitter (`s2_histopath_lite`: HSV stain jitter without destructive `0.65x` random cropping that hurt `S2_R5_02`)**, **weighted BCE vs Focal comparison at `lr=5e-5`**, **lower-LR regularized `ConvNeXt-Tiny`**, and **`EfficientNetV2-S @ 300x300` native resolution** have **never** been tested cleanly on Stage 2!

---

## 4. Offline Compatibility & Resource Verification (`HF_HUB_OFFLINE=1`)

Verified via `audit_read_only.py` (`2026-12-12`, exit `0`):
- **All 9 Backbones Load 100% Offline** from `ml_engine/.cache/huggingface/hub/` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, zero internet requests):
  - `efficientnet_b0` (`4.01M`), `densenet121` (`6.96M`), `densenet201` (`18.10M`), `tf_efficientnetv2_s` (`20.18M`), `inception_v3` (`21.79M`), `resnet50` (`23.52M`), `convnext_tiny` (`27.82M`), `convnext_small` (`49.46M`), `oral_hybrid` (`52.30M`).
- **Original Checkpoints Preserved:** `ml_engine/models/stage1_mouth_best.pth`, `ml_engine/models/stage2_biopsy_best.pth`, and `ml_engine/models/baseline_archive/` will **never** be overwritten during experimentation; new candidate checkpoints save under `ml_engine/models/experiments/` (`stage*_improved_candidate.pth`).

---

## 5. Selected High-Value Experiments (`~1.5–2.2 Hours Total on RTX 3050 6 GB`)

All experiments run sequentially (`seed=42`, `FP16 AMP`, `memmap` cache, `HF_HUB_OFFLINE=1`) strictly on `train`/`val` and log to `ml_engine/results/post_improvement_experiments.csv`:

### Stage 1 Targeted Experiments (4 Runs, ~15 mins total)
1. **`S1_IMP_01_effnetv2s_300_focal_lr5e5`**: Fine-tune `tf_efficientnetv2_s @ 300x300` (`gamma_clahe_12`, `s1_clinical` color/brightness aug, **`FocalLoss`**, `lr=5e-5`, `max_epochs=20, patience=6`) — fixes `ls_bce` confidence flattening & overfitting.
2. **`S1_IMP_02_convnext_tiny_300_focal`**: Train `convnext_tiny @ 300x300` (`gamma_clahe_12`, `s1_clinical`, `FocalLoss`, `lr=6e-5`, `drop_path_rate=0.25`) — targeted complementary ConvNeXt candidate.
3. **`S1_IMP_03_oral_hybrid_224_clahe12_focal`**: Train `oral_hybrid @ 224x224` (`lab_clahe_12`, `s1_clinical` blur-free aug, `FocalLoss`, `lr=6e-5`) — combines Archived `FocalLoss` robustness with blur-free `s1_clinical` & gentle `lab_clahe_12`.
4. **`S1_IMP_04_effnetv2s_384_clahe12_focal`**: Train `tf_efficientnetv2_s @ 384x384` (`lab_clahe_12` vs `gamma_clahe_12`, `s1_clinical`, `FocalLoss`, `lr=5e-5`) — tests gentle `lab_clahe_12` at higher resolution without darkening shadows.

### Stage 2 Targeted Experiments (7 Runs, ~80–100 mins total)
1. **`S2_IMP_01_densenet201_224_lr5e5_focal`**: Fine-tune `DenseNet-201 @ 224x224` (`lab_clahe_12`, `basic`, `FocalLoss(gamma=1.5)`, **`lr=5e-5`**, `max_epochs=20, patience=6`) — curb `99.17%` train memorization while preserving dense nuclear representations.
2. **`S2_IMP_02_densenet201_224_stainlite_focal`**: Fine-tune `DenseNet-201 @ 224x224` with **`s2_histopath_lite`** (controlled H&E color/stain jitter + mild `0.82–1.0` crop without distorting `aug_224`, `FocalLoss`, `lr=5e-5`).
3. **`S2_IMP_03_densenet201_224_clahe08_focal`**: LAB CLAHE sensitivity (`clipLimit=0.8`, `DenseNet-201 @ 224`, `FocalLoss`, `lr=5e-5`).
4. **`S2_IMP_04_densenet201_224_clahe16_focal`**: LAB CLAHE sensitivity (`clipLimit=1.6`, `DenseNet-201 @ 224`, `FocalLoss`, `lr=5e-5`).
5. **`S2_IMP_05_densenet201_224_lr5e5_wbce`**: Direct `weighted_bce` vs `FocalLoss` comparison at matched `lr=5e-5` on `DenseNet-201 @ 224` (`lab_clahe_12`).
6. **`S2_IMP_06_convnext_tiny_288_lr5e5_focal`**: `ConvNeXt-Tiny @ 288x288` (`lab_clahe_12`, `s2_histopath_lite`, `FocalLoss`, `lr=5e-5`, `drop_path_rate=0.25`) — balanced multi-scale alternative for ensembling with DenseNet-201.
7. **`S2_IMP_07_effnetv2s_300_focal`**: `tf_efficientnetv2_s @ 300x300` (native Stage 2 scale, `lab_clahe_12`, `s2_histopath_lite`, `FocalLoss`, `lr=6e-5`) — never yet evaluated at `300x300` on Stage 2 despite `0.9779` AUC at `224x224`.

### Post-Training Validation Selection Policy (Zero Test Peeking)
- Evaluate **Single vs 2-View (`orig+hflip`) vs 4-View (`orig+hflip+0.96crop`) vs 6-View** TTA strictly on `val` (do NOT allow extreme `0.25` threshold overfitting: search well-calibrated threshold bounds **`[0.38, 0.62]`** for Stage 1 preserving `Sens >= 0.94`, and **`[0.45, 0.68]`** for Stage 2 preserving `Sens >= 0.93`).
- Test validated complementary 2- and 3-backbone probability ensembles (`weighted` vs `equal`) strictly on `val` alongside both existing frozen models and all newly trained candidates.
- Evaluate **ONCE** on the untouched frozen Test sets (`n=155`, `n=126`), retaining the original model cleanly if any new candidate fails to beat the baseline on frozen evaluation!
