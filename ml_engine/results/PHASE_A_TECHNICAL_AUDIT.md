# Phase A — Complete Project Technical Audit & Phase B Ranked Research Plan

> **Audit Scope & Integrity Policy:** Read-only forensic inspection of `D:\Major_Project\Oral_cancer_prediction` prior to any Phase C code or checkpoint modifications. Every metric, file path, symbol name, checksum, and error count below was directly observed from workspace source files and diagnostic outputs (`ml_engine/results/split_checksums.json`, `ml_engine/results/error_analysis.json`, `ml_engine/results/baseline_metrics.json`, `ml_engine/results/proposed_metrics.json`). **Held-out test splits were inspected strictly read-only (`error_analysis.json`) and were not used for parameter tuning.**

---

## Executive Summary of Hardware & Verified Baseline State

| Component | Verified Value |
| :--- | :--- |
| **GPU / CUDA** | `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6.0 GB` VRAM), `PyTorch 2.14.1+cu130` (`CUDA available: True`) |
| **CPU / System RAM** | `12` logical CPUs / `15.73 GB` physical RAM |
| **Stage 1 Preserved Baseline (`OralHybridNet` 4-View TTA, `n=155`)** | Acc `93.55%` \| Prec `94.19%` \| Rec `94.19%` \| F1 `94.19%` \| **Macro-F1 `93.47%`** \| Spec `92.75%` \| ROC-AUC `0.9845` (`TN=64, FP=5, FN=5, TP=81`) |
| **Stage 2 Preserved Baseline (`OralHybridNet` 4-View TTA, `n=126`)** | Acc `89.68%` \| Prec `94.57%` \| Rec `91.58%` \| F1 `93.05%` \| **Macro-F1 `86.52%`** \| Spec `83.87%` \| ROC-AUC `0.9654` (`TN=26, FP=5, FN=8, TP=87`) |
| **Backup Archive Status** | `ml_engine/models/baseline_archive/` (`False` — not yet created; must be backed up before Phase C) |
| **Experiment Tracker Status** | `ml_engine/results/experiment_results.csv` (`False` — to be initialized in Phase C) |

**Top Three Root Causes Limiting Stage 2 Performance:**
1. **Within-Train & Perceptual Cross-Split Contradictory Labels (Dataset Artifact):** [split_checksums.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/split_checksums.json) proves Stage 2 `train` contains `13` exact MD5 duplicate groups carrying **both** `cancerous` and `non_cancerous` labels (`27` files), `8` `train_vs_val` perceptual (`pHash<=8`) matches (`3` cross-labeled), `11` `train_vs_test` perceptual matches (**`5` directly cross-labeled**), plus **`2` exact MD5 `val_vs_test` cross-labeled pairs** (`Normal_400x_177/178` in `val` == `OSCC_400x_112/113` in `test`). **4 of the 13 Stage 2 test errors (`Normal_100x_72`, `OSCC_100x_350`, `OSCC_400x_331`, `OSCC_400x_112`) and 3 of the 13 val errors (`OSCC_100x_346`, `Normal_400x_57`, `Normal_400x_178`) are directly contradicted by opposite-labeled copies across splits in the public dataset.**
2. **Resolution Destruction & Stain/CLAHE Distortion (`train_proposed.py`):** `load_rgb_resized` ([train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L71-L86)) decodes `2048x1536` slides via `im.draft("RGB", (448, 448))` + `BILINEAR` to `224x224` (destroying `400x` nuclear/chromatin boundaries), then `apply_he_stain_norm_and_clahe` ([train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L99-L140)) omits eigenvector sign canonicalization/non-negative clamping and stacks aggressive `clipLimit=2.0` LAB CLAHE on top of Macenko output (`clahe_l_abs_diff` up to `48.24`, highlight clipping up to `25.99%` on `OSCC_400x_398.jpg` and `24.05%` on `Normal_400x_97.jpg`).
3. **Train/Eval Domain Mismatch & Over-Parameterized Model Capacity:** In Stage 2 `train`, `90.51%` of Normal examples (`2,204/2,435`) are `224x224` `aug_*` tiles vs only `231` full slides, whereas `100%` of `val` (`n=120`) and `test` (`n=126`) are unaugmented `2048x1536`/`1536x2048`/`1435x916` fields of view. Training a `52.30M`-parameter `OralHybridNet` without stain jitter yields `98.93%` train accuracy vs `89.17%` val accuracy (`9.76` percentage point generalization gap), actually underperforming `VGG16` on Stage 2 Test Macro-F1 (`0.8652` vs `0.8688`).

---

## PHASE A — Complete 24-Checkpoint Technical Audit

### Section 1: Repository Layout & Datasets (Checkpoints 1–3)

#### Checkpoint 1: Project Folder Structure & Module Architecture
- **Root (`D:\Major_Project\Oral_cancer_prediction`):**
  - `ml_engine/`: [prepare_and_baselines.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/prepare_and_baselines.py), [hybrid_model.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/hybrid_model.py), [gradcam_utils.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/gradcam_utils.py), [train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py), [requirements.txt](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/requirements.txt), `models/` (`8` `.pth` checkpoints), `results/` (`baseline_metrics.json`, `proposed_metrics.json`, `split_checksums.json`, `error_analysis.json`, `stage1_gradcam_sample.png`, `stage2_gradcam_sample.png`), `.cache/` (local `torch` and `huggingface` weight caches).
  - `backend/`: [main.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/main.py), [requirements.txt](file:///D:/Major_Project/Oral_cancer_prediction/backend/requirements.txt), [verify_system.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/verify_system.py), `config/` ([database.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/config/database.py), `ood_centroids.pt`, `local_history.json`), `routers/` ([prediction_router.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/routers/prediction_router.py)), `services/` ([ood_guard.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/ood_guard.py), [inference_service.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/inference_service.py)).
  - `frontend/`: React + Vite + Tailwind app (`src/App.jsx`, `src/api/client.js`, `src/pages/{ScreeningPage,BenchmarksPage,HistoryPage}.jsx`, `src/components/{Navbar,GradCamSlider,ClinicalAttributionChart,ReferralReportModal}.jsx`, built `dist/`).
  - `dataset/` & raw sources (`raw_mouth_data/`, `raw_biopsy_data/`).
  - Documentation: [PROJECT_REPORT_CLEAN.md](file:///D:/Major_Project/Oral_cancer_prediction/PROJECT_REPORT_CLEAN.md).
- **Finding:** Modular separation between ML research (`ml_engine/`), serving (`backend/`), and UI (`frontend/`) is clean; offline HuggingFace/Torch cache dirs are configured identically across scripts (`ml_engine/.cache/`). However, `backend/services/inference_service.py` imports `apply_he_stain_norm_and_clahe`, `apply_lab_clahe`, and `generate_4view_tta_images` directly from `train_proposed.py` ([inference_service.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/inference_service.py#L23-L28)), coupling serving availability to research training code changes.

#### Checkpoint 2: Dataset Directories (`dataset/stage1_clinical`, `dataset/stage2_biopsy`)
- **Stage 1 (`dataset/stage1_clinical/{train,val,test}/{cancerous,non_cancerous}`):** Built from `1,700` raw clinical mouth photos via MD5 + pHash/hflip-pHash deduplication in `prepare_stage1_clinical` ([prepare_and_baselines.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/prepare_and_baselines.py#L192-L325)), removing `673` duplicates (`1` MD5 cross-class conflict dropped) -> `1,027` unique clinical photos split stratified `70/15/15` (`random_state=42`). `_save_stage1_image` standardized non-RGB/AVIF/EXIF images to JPEG (`quality=95`).
- **Stage 2 (`dataset/stage2_biopsy/{train,val,test}/{cancerous,non_cancerous}`):** Copied verbatim from `raw_biopsy_data/{train,val,test}/{OSCC,Normal}` in `prepare_stage2_biopsy` ([prepare_and_baselines.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/prepare_and_baselines.py#L328-L367)) with **zero upfront deduplication or `aug_*` vs full-slide separation**:
  - `train` on disk (`4,946`): `3,968` `aug_224` (`224x224`), `556` `400x`, `422` `100x` (`782` at `2048x1536`, `196` at `1536x2048`).
  - `val` on disk (`120`): `0` `aug_224`, `69` `400x`, `51` `100x` (`97` at `2048x1536`, `22` at `1536x2048`, `1` at `1435x916`).
  - `test` on disk (`126`): `0` `aug_224`, `71` `400x`, `55` `100x` (`106` at `2048x1536`, `20` at `1536x2048`).
- **Critical Asymmetry Finding:** While `train` has `2,511` Cancerous vs `2,435` Non-cancerous files overall, splitting by image type reveals an extreme imbalance: **`cancerous` train has `747` full slides + `1,764` `aug_224` tiles (`29.7%` original), whereas `non_cancerous` train has only `231` full slides + `2,204` `aug_224` tiles (`9.5%` original)**! By contrast, `val` (`92 OSCC`, `28 Normal`) and `test` (`95 OSCC`, `31 Normal`) are **`100%` unaugmented high-resolution slides**.

#### Checkpoint 3: Dataset Labels, Folder-to-Class Index Mappings & Class Distributions
- **Label Mapping:** `LABEL_TO_IDX = {"non_cancerous": 0, "cancerous": 1}` in both [prepare_and_baselines.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/prepare_and_baselines.py#L54) and [train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L56). Positive class `1` (`cancerous`) maps to OSCC/Malignant consistently across training, evaluation (`pos_label=1`, `probs[:, 1]`), `gradcam_utils.py`, `inference_service.py`, and frontend badges.
- **Effective Clean Split Distributions (after MD5 train/eval overlap exclusion in `load_clean_image_splits`):**
  - **Stage 1:** `train=718` (`400` Cancerous / `318` Non-cancerous, ratio `1.26:1`), `val=154` (`86` / `68`), `test=155` (`86` / `69`). Both `metadata.csv` files hold synthetic clinical factors but are **completely ignored** by `train_proposed.py` and inference.
  - **Stage 2:** `train=4,941` (`2,508` Cancerous / `2,433` Non-cancerous, ratio `1.03:1`), `val=120` (`92` Cancerous / `28` Non-cancerous, ratio **`3.29:1` OSCC-heavy**), `test=126` (`95` Cancerous / `31` Non-cancerous, ratio **`3.06:1` OSCC-heavy**).
- **Finding:** Although Stage 2 `train` looks nearly `1:1` balanced, `val` and `test` are `~3.1:1` OSCC-heavy (`~75%`–`77%` prevalence). Furthermore, inverse-frequency `alpha` computed purely from `4,941` `train` samples (`[1.015, 0.985]`) effectively applies near-equal class weighting and leaves the model uncalibrated against `val` class prevalence and high basal-density Normal false positives.

---

### Section 2: Model Architecture (`OralHybridNet`) (Checkpoints 4–5)

#### Checkpoint 4: Dual-Branch `OralHybridNet` Forward Pass & Parameter Budget ([hybrid_model.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/hybrid_model.py#L82-L158))
- **Branches:**
  - `eff_branch`: `timm.create_model("tf_efficientnetv2_s", pretrained=pretrained, num_classes=0)` -> `20,177,488` params, `num_features=1280` (`timm` native data config size `(3, 300, 300)`, yet called at `224x224`).
  - `swin_branch`: `timm.create_model("swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=0)` -> `27,519,354` params, `num_features=768` (rigidly fixed to `224x224` patch-window geometry by default unless overridden in `timm` with `img_size`).
  - `visual_fusion` (`CrossAttentionGatedFusion`): `4,468,224` params (`eff_proj`: `1280->512`, `swin_proj`: `768->512`, `eff_to_swin_attn`, `swin_to_eff_attn`, `gate_net`: `1024->512->512`, `out_proj`: `1024->512`).
  - `classifier`: `132,866` params (`LayerNorm(512) -> Dropout(0.25) -> Linear(512, 256) -> GELU -> Dropout(0.125) -> Linear(256, 2)`).
- **Total Parameter Count:** **`52,297,932` parameters** (`52.3M`).
- **Findings / Bottlenecks:**
  1. **Sequence-Length-1 Cross-Attention Degeneracy:** In [hybrid_model.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/hybrid_model.py#L65-L70), pooled vectors `f_eff` and `f_swin` are unsqueezed to shape `(B, 1, 512)`. Performing `nn.MultiheadAttention` with sequence length `L=1` yields `softmax(Q K^T / sqrt(d_k)) = [[1.0]]` identically for every sample and head! Thus all 8 attention weights collapse trivially to `1.0`, turning both MultiheadAttention modules into expensive residual linear projections rather than genuine spatial cross-attention across patches!
  2. **Capacity vs Dataset Size Mismatch:** `52.3M` parameters for only `718` Stage 1 training images and `978` unique unaugmented Stage 2 slides induces severe overfitting (Stage 2 Train `98.93%` vs Val `89.17%`), while parameter-efficient backbones (`efficientnet_b0` at `4.01M`, `densenet121` at `6.96M`, `convnext_tiny` at `27.82M`) are well within RTX 3050 `6 GB` memory and generalize far better under scarce distinct slide counts.
  3. **Input Size Lock-in:** `swin_tiny_patch4_window7_224` restricts Stage 2 resolution exploration above `224x224` unless `img_size` is explicitly supported/adjusted or CNN/ConvNeXt backbones (`288x288`, `320x320`, `384x384`) are evaluated cleanly.

#### Checkpoint 5: Attention Gating & Strict `use_clinical=False` Enforcement ([hybrid_model.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/hybrid_model.py#L89-L158))
- `OralHybridNet.__init__` defaults to `use_clinical: bool = False`. When `False`, `self.clinical_mlp = None`, `classifier_in = embed_dim (512)`, and `forward(images)` ignores `clinical` completely (verified in weights via [train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L534) and enforced at load time by [inference_service.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/inference_service.py#L204-L207)).
- **Verdict:** Zero clinical metadata leakage into neural weights is cleanly guaranteed and enforced.

---

### Section 3: Training Pipeline, Preprocessing & Evaluation (Checkpoints 6–13)

#### Checkpoint 6: Training Scripts, Data Loaders & Deterministic Eval Transforms ([train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py))
- `load_clean_image_splits` ([train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L267-L308)) scans `train`, `val`, `test` directories deterministically (`sorted`), computes MD5 hashes, removes `train` items matching `val|test` MD5 (`5` excluded in Stage 2; `0` in Stage 1), and asserts `train_test_overlap == 0`.
- `precompute_stage_arrays` ([train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L311-L331)) caches all preprocessed `224x224` RGB uint8 numpy arrays into system RAM (`4,941` Stage 2 train arrays -> ~`0.74 GB` uncompressed) once prior to epoch 1, enabling `NUM_WORKERS = 0` (Windows-safe) without disk I/O bottlenecks.
- **Finding:** Precomputing deterministic preprocessed RGB images into RAM means training **cannot apply spatial crops from native `2048x1536` slides**, cannot vary stain augmentation on raw optical densities per epoch, and consumes proportionally higher RAM (`~2.2 GB` at `384x384`) if resolution increases unless cached efficiently or loaded lazily for full-res patches.

#### Checkpoint 7: Macenko Stain Normalization Audit (`apply_he_stain_norm_and_clahe`, [train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L99-L140))
Three mathematical/implementation issues are directly present in lines `100-140`:
1. **Eigenvector Sign Ambiguity (Color/Polarity Instability):** `cov = np.cov(od_hat.T); _, eigvecs = np.linalg.eigh(cov); top2 = eigvecs[:, 1:3]` returns eigenvectors up to arbitrary `+-1` sign. Line 123 only enforces `v_min[0] > v_max[0]` (order swap), **not** positive stain-vector orientation (`all` / sum-of-components positive in OD space), nor clipping negative least-squares concentrations (`c_norm = np.maximum(c_norm, 0)`). When one eigenvector points toward negative OD, `arctan2` angles wrap and least-squares produces unstable concentrations.
2. **All-Pixel `percentile(c, 99.0)` Instead of Tissue-Masked `od_hat`:** Line `129` computes `max_c = np.percentile(c, 99.0, axis=1)` over **all** `pixels` (`od.T`) including background white glass, whereas tissue-area-dependent empty space (`tissue_pct = 50.8%` on `OSCC_400x_398.jpg`) skews the 99th percentile denominator, over-amplifying stain concentrations on whitespace-heavy slides!
3. **White Background Compression (`io_val = 240.0`):** `reconstructed = io_val * exp(-_HE_REF @ c_norm)` compresses empty glass to intensity `240` (rather than `255`), before post-Macenko CLAHE immediately stretches `[min..240]` nonlinearly across `8x8` tiles!

#### Checkpoint 8: LAB-Space CLAHE & Image Resampling Mismatches ([train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L71-L96) & [inference_service.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/inference_service.py#L221-L227))
- **Bug 1 — Severe Post-Macenko CLAHE Highlight Clipping & Luminance Shift:** Calling `apply_lab_clahe` (`clipLimit=2.0, tileGridSize=(8,8)`) *after* Macenko normalization destroys stain/optical constancy, producing mean `clahe_l_abs_diff = 28.0`–`31.4` on misclassified Stage 2 slides (up to `48.24` on `OSCC_400x_485.jpg` with contrast gain dropping to `0.646`, and `25.99%` / `24.05%` saturated highlight clipping on `OSCC_400x_398.jpg` / `Normal_400x_97.jpg`).
- **Bug 2 — Lossy `draft` + `BILINEAR` Pre-Downsampling:** `load_rgb_resized` runs `im.draft("RGB", (448, 448))` + `Image.Resampling.BILINEAR` on `2048x1536` slides (`~9x` linear downscale) *before* optical density computation, aliasing nuclear chromatin and mitotic borders into blurry `224x224` blocks prior to Macenko SVD.
- **Bug 3 — Train/Eval vs Production Backend Mismatch:** `train_proposed.py` evaluates `val`/`test` using `PIL.draft(448)` + `BILINEAR`, whereas FastAPI [inference_service.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/inference_service.py#L222) decodes full resolution and downscales with `cv2.INTER_AREA`! Baseline CNNs (`prepare_and_baselines.py`) likewise used `draft_size=448` + `A.Resize(..., 224, 224)` without Macenko or CLAHE!

#### Checkpoint 9: Training Augmentations & Train/Val/Test Mismatches ([train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L169-L217))
- **Stage 2 (`stage2_biopsy`) `train_tf`:** Applies `HorizontalFlip`, `VerticalFlip`, `RandomRotate90`, `Affine(scale=(0.9,1.1), rotate=(-15,15))`, `RandomBrightnessContrast(0.12)` — **missing critical H&E stain-channel jitter / optical-density perturbation, missing multi-scale random cropping (`RandomResizedCrop` to mimic `aug_224` vs full-slide FOVs)**, and `Affine` zero-pads borders slightly on non-rectangular rotation without `BORDER_REFLECT_101`.
- **Stage 1 (`stage1_clinical`) `train_tf`:** Includes `GaussianBlur(blur_limit=(3, 5), p=0.2)` even though `135/718` train and `35/155` test clinical images are already `<224px` low-resolution web photos (`error_analysis.json` shows Stage 1 test FNs have mean blur Laplacian `56.06` vs `213.61` on correct predictions!).
- **Deterministic Eval Transform:** `eval_tf` cleanly applies only ImageNet `Normalize` + `ToTensorV2()` with zero random ops.

#### Checkpoint 10: Loss Function, Class Weights, Optimizer, LR Schedule & Regularization ([train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L241-L260), [L529-L588](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L529-L588))
- **Loss:** `FocalLoss(alpha=alpha_tensor, gamma=2.0)` where `alpha = N / (2 * class_counts)`. On Stage 2 (`2508 OSCC`, `2433 Normal`), `alpha = [1.0154, 0.985]` provides virtually no correction for `Normal` full-slide scarcity (`231` unaugmented Normal slides vs `747` OSCC slides) or `val`/`test` OSCC dominance (`3.1:1`), and `gamma=2.0` under-weights confident separation without label smoothing (`0.05`–`0.1`).
- **Optimizer & Schedule:** Single global `AdamW(lr=1e-4, weight_decay=1e-4)` across randomly initialized fusion/classifier heads and pretrained ImageNet CNN+Swin backbones, `CosineAnnealingLR(T_max=18, eta_min=1e-6)` (no linear warmup, no layer-wise differential learning rate), `BATCH_SIZE=16`, `GRAD_ACCUM_STEPS=2` (effective batch `32`), gradient norm clipping `2.0`, AMP FP16.

#### Checkpoint 11: Early Stopping & Checkpoint Selection Criteria
- **Proposed Models (`train_proposed.py:591, 602-627`):** `EARLY_STOP_PATIENCE = 6` over `MAX_EPOCHS = 18`, monitoring `val_score = 0.5 * macro_f1 + 0.5 * roc_auc`. Stage 1 stopped/peaked early at **Epoch 5** (`184.03s`, `val_score=0.9701`); Stage 2 peaked at **Epoch 6** (`1232.9s` [`20.5 min`], `val_score=0.8924`). Both peaked rapidly before overfitting dominated later epochs.
- **Baselines (`prepare_and_baselines.py:608, 646`):** `patience=4`, monitoring `0.5 * roc_auc + 0.5 * balanced_acc`, Stage 1 `epochs=12` (`vgg16` `lr=1e-4` best ep 7; `resnet50` `lr=2e-4` best ep 2), Stage 2 `epochs=8` (`vgg16` best ep 5; `resnet50` best ep 3). Notice **baseline scripts did NOT apply Macenko or CLAHE** and saved `f1_score` (positive class only) without logging `macro_f1`.

#### Checkpoint 12: Evaluation Protocol, Metrics & Probability/Threshold Logic ([train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L334-L428))
- Computes `accuracy`, `precision` (`pos_label=1`), `recall` (`pos_label=1`), `f1_score` (`pos_label=1`), `macro_f1`, `specificity`, `roc_auc`, `confusion_matrix`, and `roc_curve` coordinates.
- **Critical Gap #1 — Hardcoded `0.5` Threshold & Uncalibrated Probabilities:** Neither Stage 1 nor Stage 2 optimizes the decision threshold on Validation (`val`) under a clinical sensitivity floor (e.g., Stage 2 sensitivity `>= 0.92` maximizing Balanced Accuracy / Macro-F1), nor evaluates **Temperature Scaling**, **ECE (Expected Calibration Error)**, **Brier Score**, or **PR-AUC**.
- **Critical Gap #2 — 4-View TTA Unvalidated on `val`:** `evaluate_4view_tta` (`original`, `hflip`, `0.92` center crop, `convertScaleAbs(1.08, +4)`) is evaluated **only on `test`** ([train_proposed.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/train_proposed.py#L633)), never verified on `val`, and adds `alpha=1.08, beta=4` brightness shift *on top of* already highlight-clipped CLAHE output (`test` Stage 2 `Single-View Acc = 89.68%` vs `4-View TTA Acc = 89.68%`, `Macro-F1 = 0.8652` unchanged, slight `ROC-AUC` bump `0.9633 -> 0.9654`).

#### Checkpoint 13: Existing Quantitative Benchmark Results (Observed Directly)
| Stage | Model | Acc (%) | Prec (%) | Rec / Sens (%) | Spec (%) | Pos F1 (%) | **Macro-F1 (%)** | ROC-AUC | CM (`TN, FP, FN, TP`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1** (`n=155`) | `VGG16` Baseline (`prepare_and_baselines.py`) | 90.97 | 92.86 | 90.70 | 91.30 | 91.76 | **90.88*** | 0.9649 | `63, 6, 8, 78` |
| **Stage 1** (`n=155`) | `ResNet50` Baseline (`prepare_and_baselines.py`) | 90.32 | 90.80 | 91.86 | 88.41 | 91.33 | **90.19*** | 0.9744 | `61, 8, 7, 79` |
| **Stage 1** (`n=155`) | `OralHybridNet` Single-View | 93.55 | 94.19 | 94.19 | 92.75 | 94.19 | **93.47** | 0.9842 | `64, 5, 5, 81` |
| **Stage 1** (`n=155`) | `OralHybridNet` **4-View TTA** | **93.55** | **94.19** | **94.19** | **92.75** | **94.19** | **93.47** | **0.9845** | `64, 5, 5, 81` |
| **Stage 2** (`n=126`) | `VGG16` Baseline (`prepare_and_baselines.py`) | **90.48** | 92.78 | **94.74** | 77.42 | **93.75** | **86.88*** | 0.9392 | `24, 7, 5, 90` |
| **Stage 2** (`n=126`) | `ResNet50` Baseline (`prepare_and_baselines.py`) | 88.89 | 93.55 | 91.58 | 80.65 | 92.55 | **85.34*** | 0.9538 | `25, 6, 8, 87` |
| **Stage 2** (`n=126`) | `OralHybridNet` Single-View | 89.68 | **94.57** | 91.58 | **83.87** | 93.05 | 86.52 | 0.9633 | `26, 5, 8, 87` |
| **Stage 2** (`n=126`) | `OralHybridNet` **4-View TTA** | 89.68 | **94.57** | 91.58 | **83.87** | 93.05 | 86.52 | **0.9654** | `26, 5, 8, 87` |

> \*`Macro-F1` for `VGG16` and `ResNet50` computed directly from their verified confusion matrices since `baseline_metrics.json` omitted `macro_f1`. Notably, **`VGG16` (`90.48%` acc, `0.8688` Macro-F1, `FN=5`) actually outperformed the preserved `52.3M`-param `OralHybridNet` (`89.68%` acc, `0.8652` Macro-F1, `FN=8`) on Stage 2 raw test accuracy and Macro-F1**!

---

### Section 4: System Components (`ood_guard.py`, `Grad-CAM++`, `backend/`, `frontend/`) (Checkpoints 14–17)

#### Checkpoint 14: OOD & Image Quality Gatekeeper ([ood_guard.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/ood_guard.py))
- **Mechanics:** Checks Laplacian blur variance `< 35.0` and glare fraction `> 0.45` (`all RGB >= 248`) on a `224x224` `INTER_AREA` downscale ([L170-L176](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/ood_guard.py#L170-L176)), extracts ImageNet-pretrained `tf_efficientnetv2_s` embeddings at `300x300` (`INTER_CUBIC`), compares cosine similarity against cached 300-sample `train` centroids (`backend/config/ood_centroids.pt`):
  - Stage 1 centroid: `mean_sim=0.7290`, `p2_sim=0.5680`, calibrated threshold **`0.5380`** (`p2 - 0.03`).
  - Stage 2 centroid: `mean_sim=0.8035`, `p2_sim=0.6369`, calibrated threshold **`0.6069`** (`p2 - 0.03`).
  - Also detects `WRONG_STAGE_IMAGE` if `oth_sim >= oth_thresh and oth_sim > cur_sim + 0.03`.
- **Audit Gaps:**
  1. Stage 2 centroid sampling (`_sample_stage_train_paths`) mixes `70%` original slides and `30%` `aug_224` images on `train`, and thresholds (`2nd percentile - 0.03`) have **never been empirically audited** against diverse OOD categories (everyday photos, skin lesions, dental X-rays, wrong-stage, blurry/glare) to measure **FAR** and **FRR**.
  2. No minimum raw image dimension guard exists (`check_quality` accepts tiny thumbnails e.g. `32x32` and upscales them to `224x224`/`300x300`), and computing blur *after* `INTER_AREA` downscale to `224x224` can either blur genuine sharp texture on `2048x1536` slides or mask resolution artifacts.
  3. Re-evaluating centroid extraction relies on `train` (including cross-labeled images before cleanup).

#### Checkpoint 15: `Grad-CAM++` Visual Explainability ([gradcam_utils.py](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/gradcam_utils.py))
- `MultimodalCAMWrapper` exposes `forward(images)` supporting `use_clinical=False` cleanly; runs `pytorch_grad_cam.GradCAMPlusPlus` in `torch.float32` targeting **`[model.eff_branch.conv_head]`** (`7x7` spatial map at `224x224`), clamps `nan/inf`, blends with normalized RGB at `image_weight=0.55` using `COLORMAP_JET`, and returns PNG base64.
- **Limitation:** Hardcoding `model.eff_branch.conv_head` binds `gradcam_utils.py` exclusively to `OralHybridNet`. Supporting improved single-backbone architectures (e.g., `EfficientNet-B0`, `ConvNeXt-Tiny/Small`, `DenseNet121/201`) or ensembles requires an extensible `resolve_cam_target_layers(model)` helper so Grad-CAM++ targets the true final convolutional/stage block of whichever architecture is frozen!

#### Checkpoint 16: FastAPI Backend ([backend/main.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/main.py), [prediction_router.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/routers/prediction_router.py), [inference_service.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/inference_service.py), [database.py](file:///D:/Major_Project/Oral_cancer_prediction/backend/config/database.py))
- Endpoints verified: `GET /api/health`, `POST /api/predict` (HTTP 422 on OOD/quality failure), `GET /api/history`, `GET /api/patient/{patient_id}`, `GET /api/benchmarks`. Persistence (`PredictionDatabase`) cleanly falls back from MongoDB (`1500ms` timeout) to thread-safe `local_history.json`.
- **Audit Gaps:**
  1. `inference_service.py` hardcodes threshold `0.5` ([L249](file:///D:/Major_Project/Oral_cancer_prediction/backend/services/inference_service.py#L249)), `IMAGE_SIZE=224`, `VIEW_NAMES` (4 views), `cv2.INTER_AREA` pre-resize (mismatching `train_proposed.py`), and fixed `OralHybridNet` checkpoint instantiation without reading architecture, image size, temperature `T`, ensemble config, or optimal threshold from checkpoint metadata.
  2. `compute_epidemiological_risk` sums heuristic points (`betel 24`, `tobacco 22`, `smoking 16`, `alcohol 12`, `duration 14`, `age 9`, `gender 3`, max `100`), cleanly separated from PyTorch; however, `prediction_router.py:145-149` hardcodes a stale single `Welikala et al. (2020)` citation in `/api/benchmarks`.

#### Checkpoint 17: React Frontend ([App.jsx](file:///D:/Major_Project/Oral_cancer_prediction/frontend/src/App.jsx), [ScreeningPage.jsx](file:///D:/Major_Project/Oral_cancer_prediction/frontend/src/pages/ScreeningPage.jsx), [BenchmarksPage.jsx](file:///D:/Major_Project/Oral_cancer_prediction/frontend/src/pages/BenchmarksPage.jsx), [HistoryPage.jsx](file:///D:/Major_Project/Oral_cancer_prediction/frontend/src/pages/HistoryPage.jsx), Components)
- Clean React/Tailwind/Recharts interface dynamically reading `/api/benchmarks` (no hardcoded accuracy numbers in `BenchmarksPage.jsx`) and separating Card 1 (`Pure Visual AI`) from Card 2 (`Epidemiological Habit Risk`).
- **Audit Gaps Requiring Phase G Alignment:**
  1. [ScreeningPage.jsx:613](file:///D:/Major_Project/Oral_cancer_prediction/frontend/src/pages/ScreeningPage.jsx#L613) displays `{result.clinical_habit_risk_score}%` with a `%` sign—misleadingly formatting an unvalidated 0–100 heuristic habit index as a percentage/probability.
  2. UI banners in `ScreeningPage.jsx`, `BenchmarksPage.jsx`, `GradCamSlider.jsx`, and `ReferralReportModal.jsx` assume fixed text `"OralHybridNet"`, `"4-View TTA"`, and `"Macenko + LAB CLAHE"` rather than displaying dynamic model metadata/literature comparison context served from `/api/benchmarks`.

---

### Section 5: Dataset Integrity, Leakage Audit & Cohort Disclosure (Checkpoints 18–20)

*(Full manifests & hashes recorded in [split_checksums.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/split_checksums.json))*

#### Checkpoint 18: Stage 1 Dataset Quality & Leakage Audit (`1,027` images)
- **Counts:** `train=718` (`400` / `318`), `val=154` (`86` / `68`), `test=155` (`86` / `69`).
- **Duplicate Checksums:** `disk_cross_split_md5_overlaps = 0`, `disk_within_split_md5_duplicate_groups = 0`, `phash_le8_cross_split` (`dist<=8` orig or `hflip`): `train_vs_val = 0`, `train_vs_test = 0`, `val_vs_test = 0`.
- **Resolution Hazard:** `135/718` train, `30/154` val, and `35/155` test images have shortest dimension `< 224 px` (down to `120x125`).
- **Manifest SHA256:** `train=14fcb14bf570...`, `val=27bc7c3beb27...`, `test=19f8e75d1dce...`.

#### Checkpoint 19: Stage 2 Dataset Quality, Cross-Split Overlaps & Cross-Labeled Contradictions (`5,192` on disk / `4,941` clean train)
Audit of [split_checksums.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/split_checksums.json) uncovers **severe pre-existing label contradictions and perceptual duplicates inside the public Stage 2 histopathology dataset**:

| Anomaly Category | Count | Exact Details & Impact on Stage 2 Reliability |
| :--- | :---: | :--- |
| **Disk Cross-Split Exact MD5 Overlaps** | **7 pairs** | **5** (`train` vs `val/test`) were filtered by `load_clean_image_splits`, leaving **`0` exact `train`-vs-`test` MD5 overlaps**. Notably, **4 of those 5 are cross-labeled**: `train/Normal_100x_73 == val/OSCC_100x_346`, `train/Normal_400x_58 == test/OSCC_400x_331`, `train/OSCC_100x_347 == test/Normal_100x_72`, `train/OSCC_400x_330 == val/Normal_400x_57`. **2 additional exact cross-labeled pairs bridge `val` vs `test` directly**: `val/Normal_400x_177 == test/OSCC_400x_112` (`7ac893dd...`) and `val/Normal_400x_178 == test/OSCC_400x_113` (`962bed3c...`). |
| **Within-`train` Exact MD5 Duplicate Groups** | **57 groups** (`58` extra files) | **`13` exact MD5 groups (`27` files) inside `train` carry BOTH labels (`Normal` and `OSCC`)**, including full slides `Normal_100x_74 == OSCC_100x_345`, `Normal_400x_59 == OSCC_400x_332`, `Normal_400x_176..183 == OSCC_400x_111..118`, plus 5 `aug_*` pairs/triplets (`aug_137/362`, `aug_140/364`, `aug_141/365`, `aug_197/558`, `aug_57/221`). Left uncleaned in `train`, these inject direct contradictory gradients! |
| **Clean-Loader `pHash<=8` / `hflip<=8`: `train` vs `val`** | **8 pairs** | `3` cross-labeled (`aug_56_2512.jpg` [Normal] vs `OSCC_100x_346` [dist=0] & `OSCC_400x_346` [dist=8]; `OSCC_400x_200` vs `Normal_400x_177` [hflip=8]) + `5` same-label (`aug_288_3024`, `aug_336_6284`, `aug_400_6985`, `OSCC_100x_81`, `OSCC_400x_417`). |
| **Clean-Loader `pHash<=8` / `hflip<=8`: `train` vs `test`** | **11 pairs** | **5 cross-labeled** actively poisoning `train` against `test`: `aug_196_2548.jpg` [Normal] == `test/OSCC_400x_331` (dist=0!), `aug_350_1948.jpg` [Normal] == `test/OSCC_100x_256` (dist=6), `aug_52_7269.jpg` [Normal] == `test/OSCC_100x_350` (hflip=0!), `Normal_100x_69.jpg` [Normal] == `test/OSCC_100x_350` (dist=0!), `aug_222_7559.jpg` [OSCC] == `test/Normal_100x_72` (hflip=0!). Remaining `6` are same-label near-duplicates (`aug_319_5878`, `aug_588_1887`, `aug_588_5798`, `aug_621_4229`, `aug_697_4037`, `OSCC_400x_200`). |
| **Clean-Loader `pHash<=8`: `val` vs `test`** | **2 pairs** | Same 2 cross-labeled `Normal_400x_177/178` vs `OSCC_400x_112/113` pairs (`dist_orig=0`). |

- **Manifest SHA256:** `train=bfbb42dc641f...`, `val=27e55b0aad81...`, `test=b5f166667da4...`.

#### Checkpoint 20: Cohort Independence & Patient-ID Disclosure
- Public anonymized datasets (`raw_mouth_data` clinical photos and `raw_biopsy_data` Rahman et al. histopathology slides) **do not provide patient identifiers**, slide acquisition timestamps, or scanner WSI parent IDs.
- Consequently: (1) Stage 1 and Stage 2 are **independent clinical cohorts** (not paired patients), and (2) **complete patient-level isolation across splits cannot be formally guaranteed** even after MD5/pHash deduplication (nearby tissue FOVs from the same patient such as `OSCC_100x_81` vs `82` can share subtle similarity). This must remain explicitly documented in the research methodology and limitations.

---

### Section 6: Forensic Error Analysis (`error_analysis.json`) & Benchmark Reality Check (Checkpoints 21–24)

#### Checkpoint 21: Stage 1 Error Analysis (`train`, `val`, Read-Only `test`)
- **`train` (`n=718`):** `0/718` errors (`100.00%` acc) — complete memorization of training set while `val` drops to `96.10%` and `test` to `93.55%`.
- **`val` (`n=154` -> `6` wrong: `1 FP`, `5 FN`):** `1 FP` (`s1_v2_075_a123a2eb.jpg`, high dark pixel % `6.52%`, `dense_nuclear/dark_lesion_pct=16.66%`); `5 FN` (`v1_323`, `v1_416`, `v2_238`, `v2_395`, `v2_448`) show lower OD (`0.627` vs `0.818` correct), paler lesions (`hema_proxy=0.317` vs `0.424`), and focal blur (`v2_395` `blur=58.0`).
- **Read-Only `test` (`n=155` -> `10` wrong: `5 FP`, `5 FN`):**
  - **`2/5` FPs are sub-224px low-resolution thumbnails**: `s1_v1_012_466cda3c.jpg` (`263x159`, `blur=53.0`, `spread=12.74%`) and `s1_v1_035_ab7d741f.jpg` (`151x118`, `blur=85.1`, `clip_hi=8.58%`). Two others (`v2_053`, `v2_158`) suffer `7.5%–9.8%` CLAHE highlight clipping.
  - **`5/5` FNs are low-sharpness / pale-contrast or border-cropped photos**: mean `blur_laplacian = 56.06` vs `213.61` correct (e.g., `v1_080` `blur=40.2, tissue=43.7%`, `v2_305` `blur=42.5`, `v2_373` `blur=43.4`, `v2_390` `blur=66.5, spread=11.17%`), proving that **Stage 1 `GaussianBlur` training augmentation and aggressive CLAHE highlight clipping actively hurt borderline hazy lesion recall**.

#### Checkpoint 22: Stage 2 Quantitative Error Analysis (`train`, `val`, Read-Only `test`)
| Split (`n`) | Accuracy | Wrong (`FP / FN`) | `100x` Wrong (`FP/FN`) | `400x` Wrong (`FP/FN`) | Key Visual Metric Divergence (Wrong vs Correct Mean) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`train` (`4,941`)** | `98.93%` | `53` (`3 / 50`) | `5/420` (`1.2%`) | `7/553` (`1.3%`) + `41/3,968` `aug_224` | Overfit (`98.93%`); `train` FNs cluster around `dense_nuclear=44.69%` vs `25.45%` correct (including contradictory cross-labeled duplicates!). |
| **`val` (`120`)** | `89.17%` | **`13`** (`8 / 5`) | `4/51` (`7.8%`: `3/1`) | **`9/69` (`13.0%`: `5/4`)** | Wrong samples have lower sharpness (`1317.5` vs `1735.5`), higher glare (`1.48%` vs `0.82%`), & higher highlight clipping (`6.96%` vs `3.97%`; FNs `9.99%`, `clahe_diff=31.29` vs `25.74`). |
| **Read-Only `test` (`126`)** | `89.68%` | **`13`** (`5 / 8`) | `3/55` (`5.5%`: `2/1`) | **`10/71` (`14.1%`: `3/7`)** | Wrong samples have lower sharpness (`1370.3` vs `1943.7`), higher `clahe_l_abs_diff` (`31.38` vs `26.61`, FNs `32.14`), and FNs at `400x` represent **`7/10` (`70%`) of all 400x errors**! |

#### Checkpoint 23: Mechanistic Root-Cause Classification of Stage 2 Errors
Inspecting all `13` val errors and `13` read-only test errors ([error_analysis.json](file:///D:/Major_Project/Oral_cancer_prediction/ml_engine/results/error_analysis.json)) separates failures cleanly into **four mechanistic buckets**:
1. **Cross-Labeled Dataset Contradictions (Cannot be learned cleanly without `train` sanitization):**
   - *In `val` (`3/13`):* `OSCC_100x_346` (`FN, p=0.3556`, contradicted by `train/Normal_100x_73` & `aug_56_2512`), `Normal_400x_57` (`FP, p=0.9738`, contradicted by `train/OSCC_400x_330`), `Normal_400x_178` (`FP, p=0.5147`, identical bytes to `test/OSCC_400x_113`).
   - *In `test` (`4/13`):* `Normal_100x_72` (`FP, p=0.7504`, contradicted by `train/OSCC_100x_347` & `aug_222_7559`), `OSCC_100x_350` (`FN, p=0.0970`, identical/pHash=0 to `train/Normal_100x_69` & `aug_52_7269`), `OSCC_400x_331` (`FN, p=0.3692`, contradicted by `train/Normal_400x_58` & `aug_196_2548`), `OSCC_400x_112` (`FN, p=0.3727`, identical to `val/Normal_400x_177`).
2. **Dense Normal Basal Epithelium / Dark Hematoxylin Mimicry (`400x` FPs & Deep Dense OSCC FNs):**
   - Stratified squamous basal layers naturally exhibit densely packed dark nuclei. At `224x224` resolution, benign dense-nuclear slides look hyperchromatic without clear nuclear membrane/pleomorphism cues: e.g., `val` FPs `Normal_400x_10` (`nuc=27.0%`, `blur=483.5`, `p=0.8601`), `Normal_400x_196` (`1435x916`, `blur=184.4`, `clahe_d=36.55`), and `test` FPs `Normal_400x_54` (`nuc=60.07%`, `clahe_d=44.08`, `p=0.6557`), `Normal_400x_130` (`nuc=55.62%`, `clahe_d=39.12`, `p=0.6298`). Conversely, deeply stained OSCC slides `OSCC_400x_139` (`nuc=77.44%`, `clahe_d=46.09`, `p=0.3416`) and `OSCC_400x_485` (`nuc=63.51%`, `clahe_d=48.24`, `cgain=0.646`, `p=0.3917`) fail because Macenko + CLAHE flattens their extreme luminance!
3. **High-Glare / Pale Empty-Glass Slides + Post-Macenko CLAHE Clipping:**
   - Slides with large empty glass area (`tissue_pct` `50%`–`81%`) trigger massive Macenko/CLAHE distortion and highlight saturation: `val` `Normal_100x_88` (`glare=7.63%`, `clip_hi=7.94%`, `tis=76.4%`, `p=0.6929`), `Normal_400x_97` (`clip_hi=24.05%`, `tis=68.4%`, `p=0.9276`), `OSCC_400x_398` (`clip_hi=25.99%`, `tis=50.8%`, `p=0.4215`), and `test` `Normal_400x_96` (`glare=3.33%`, `clip_hi=8.54%`, `tis=76.8%`, `p=0.9557`), `OSCC_400x_420` (`glare=4.71%`, `clip_hi=14.14%`, `tis=74.9%`, `p=0.2694`).
4. **Destructive `224x224` Downsampling + Overfitting at `400x` Magnification:**
   - Notice **`10/13` Stage 2 test errors (`76.9%`) and `9/13` Stage 2 val errors (`69.2%`) occur at `400x` magnification**, where cellular pleomorphism and atypical mitoses reside in `5–15 px` structures in a `2048x1536` image—completely smeared to `~1 px` after `draft(448)` + `BILINEAR` to `224x224`. Meanwhile, `Normal` slides suffer from `90.5%` `aug_224` training prevalence (`2,204` tiles vs `231` full slides).

#### Checkpoint 24: Published Benchmark Comparability Assessment (Papers 1–3)
- **Paper 1 (Kumar et al., *Sci Rep* 2026 — `EfficientNet-B0` `97.60%` / `0.9963` AUC, `ConvNeXt-Tiny` `95.92%`):** Evaluated on `~10,000` **patch-level** histopathology crops; dataset size is `2x` larger and lacks our dataset's cross-split contradictory labels on `n=126` whole-FOV test slides (`~3.2%` of `test` (`4/126`) directly contradicted by labeled duplicates in `train`/`val` alone). Thus **patch-level `97.60%` vs `126`-slide FOV evaluation must be flagged explicitly for domain/label-noise non-equivalence**.
- **Paper 2 (*ScienceDirect* 2025 `S2773186325002208` — `InceptionV3` `96.20%`, `0.98` AUC):** Trained/tested on `4,988` proprietary histology images without the cross-labeled `aug_224`-vs-whole-slide mismatch; serves as an informative architectural target (`> 96.20%` goal on non-contradicted validation/test behavior).
- **Paper 3 (*Cureus* 2026 — `EfficientNet-B0` `94.70%` acc, `94.50%` sens, `95.20%` spec, `0.97` AUC on Stage 1):** Trained on `750` un-deduplicated clinical images (`76` test images). Our duplicate-controlled Stage 1 baseline already reaches `93.55%` acc and **`0.9845` ROC-AUC** (exceeding Paper 3's `0.97` AUC!) on `n=155` deduplicated test images—meaning controlled resolution (`300`–`384px`), removal of destructive `GaussianBlur`, stain/color normalization tuning, and `val`-calibrated thresholding have realistic potential to reach or exceed `94.7%` honestly.

---

## PHASE B — Ranked Research Plan (`RTX 3050 6 GB VRAM`, `15.73 GB RAM`)

**Candidate Execution Constraints Verified in Sandbox:** All candidate backbones are cached or supported in `timm` (`efficientnet_b0`: `4.01M`, `densenet121`: `6.96M`, `densenet201`: `18.10M`, `tf_efficientnetv2_s`: `20.18M`, `inception_v3`: `21.79M`, `resnet50`: `23.51M`, `convnext_tiny`: `27.82M`, `convnext_small`: `49.46M`, `swin_tiny_patch4_window7_224`: `27.52M`). Single-variable experiments (`seed=42`, FP16 AMP, `grad_accum`, `torch.cuda.empty_cache()`) will be tuned strictly on `train`/`val` and logged verbatim to `ml_engine/results/experiment_results.csv` after backing up originals into `ml_engine/models/baseline_archive/`.

| Rank | Experiment / Intervention | 1. Expected Usefulness | 2. Scientific Justification | 3. Compute Cost (RTX 3050 6 GB / 15.7 GB RAM) | 4. Overfitting Risk | 5. Impl. Difficulty |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Strict Stage 2 `train` Sanitization & Duplicate/Contradiction Removal** (drop within-`train` MD5 duplicates & `13` cross-labeled `train` groups + exclude `train` items matching `val`/`test` via `pHash<=8` / `hflip<=8`, keeping `val`/`test` on disk frozen; plus `Normal` slide oversampling / balanced full-slide vs `aug_224` sampling) | **Critical (Very High)** | Eliminates direct contradictory gradients (`13` cross-labeled `train` groups + `8` perceptual `train-vs-val` & `11` `train-vs-test` leaks including `5` opposite-label pairs) and corrects the `90.5% aug_224` vs `9.5%` full-slide skew in Normal `train`. | **Negligible** (`<5s` CPU cache + neutral epoch time; slightly fewer clean train samples ~`4,850`). | **Significantly Reduces Overfitting & Label Memorization** | **Low** |
| **2** | **Fix Preprocessing Pipeline: Remove `draft()` + Replace `BILINEAR` with `INTER_AREA`/High-Quality Resize + Stain/CLAHE Ablation** (compare fixed sign-canonicalized tissue-masked Macenko, `CLAHE clipLimit=1.2` before/without Macenko, no-CLAHE raw OD/RGB, and Reinhard/Macenko variants + `stain_ablation_visuals.png`) | **Very High** | Directly fixes `25.99%` highlight clipping, `48.24` luminance shifts on pale/dense slides, Macenko eigenvector sign flips, and train/inference `BILINEAR` vs `INTER_AREA` mismatch. Also fixes Stage 1 `INTER_AREA` consistency & gentler CLAHE (`1.2` vs `2.0` vs off). | **Very Low** (`~15–40s` CPU precompute per stage; zero VRAM increase). | **Low — Reduces Spurious Artefact Reliance** | **Low–Medium** |
| **3** | **Controlled Multi-Architecture Benchmark** (evaluate lightweight & modern CNN/ConvNeXt backbones alongside `OralHybridNet` on identical clean `train`/`val` splits: `EfficientNet-B0`, `ConvNeXt-Tiny`, `ConvNeXt-Small`, `DenseNet121`, `DenseNet201`, `EfficientNetV2-S`, `ResNet50`, `InceptionV3`) | **Very High** | Paper 1 & 3 show `EfficientNet-B0` (`4.01M`) & `ConvNeXt-Tiny` (`27.82M`) excel on medical tissue without `52.3M`-parameter overfitting (`OralHybridNet` L=1 attention degeneracy). Directly addresses Stage 2's `98.9%` vs `89.2%` train-val gap. | **Low–Medium** (`efficientnet_b0`/`densenet121`: `~2–4 min`/run; `convnext_tiny`: `~5–8 min`; `convnext_small`: `~10–14 min` at BS=16 FP16, well `<4 GB` VRAM). | **Strongly Lower** for `4M–28M` parameter CNNs with strong head dropout/weight decay | **Low** |
| **4** | **Input Resolution Scaling (`224 -> 288 -> 320 -> 384`)** on top CNN/ConvNeXt backbones (after inspecting `2048x1536` / `1536x2048` aspect & Stage 1 sizes; `grad_accum=4, batch_size=8` at `384x384` if VRAM > 4.5 GB) | **High** | Resolves `10/13` Stage 2 test errors (`76.9%`) occurring at `400x` magnification where nuclear chromatin/pleomorphism collapses at `224x224`, and aids Stage 1 (`tf_efficientnetv2_s` native `300x300`). | **Medium** (`320x320` / `384x384` ~`2.3–2.9x` compute & RAM; use lazy float/uint8 transform or smaller BS=8 + accum=4 to stay `<4.5 GB` VRAM & `<4 GB` RAM). | **Low–Medium** (pair with multi-scale crop augmentation) | **Low** |
| **5** | **Histopathology Stain Jitter & Multi-Scale FOV Augmentation (`train` only)** (H&E OD stain jitter, mild HSV, `RandomResizedCrop(scale=(0.55,1.0))` on full `2048x1536` slides so model bridges `aug_224` crops and full slides; **remove** `GaussianBlur` on Stage 1 photos) | **High** | Prevents memorization of scanner tint or empty-glass borders, forces both `aug_224` tiles and full-res Normal slides to share common tissue scale distributions, and preserves Stage 1 edge sharpness. | **Low** (`+0–10%` CPU transform time; zero VRAM cost). | **Directly Suppresses Overfitting** (`98.9% -> ~93–95%` train vs higher val) | **Low–Medium** |
| **6** | **Optimization, Differential LRs, Regularization & Loss Function Ablation** (`AdamW` backbone `lr=3e-5` / head `lr=3e-4`, linear warmup + cosine decay, gradual unfreezing, `BCEWithLogitsLoss`, weighted BCE, label-smoothed BCE [`0.05`], `FocalLoss`) | **Medium–High** | Fixes premature Epoch 5–6 collapse under single `lr=1e-4` & `gamma=2.0` Focal Loss; smoother gradients improve calibration and minority Normal class separation on `val`. | **Low** (`same runtime per epoch`; ~6–8 controlled runs on top Stage 2/1 setup). | **Reduces Variance & Over-Confident Logits** | **Low** |
| **7** | **Validation-Only Probability Calibration (Temperature Scaling), Sensitivity-Constrained Thresholding (`Sens >= 0.92` S2 / `>= 0.93` S1), Top-Model Val Ensemble, 6-View Multi-Scale TTA, & OOD Guard FAR/FRR Calibration** | **High** | Stage 2 `val` (`92:28`) & `test` (`95:31`) imbalance means `0.5` is suboptimal; tuning threshold + Temperature `T` + 6-view TTA & ensemble weights strictly on `val` maximizes Balanced Acc/Macro-F1 without test peeking; OOD audit establishes verifiable FAR/FRR metrics. | **Very Low** (`<30s` inference passes over `val`, plus once on OOD suites). | **Must Verify Carefully** (avoid overfitting `threshold`/`ensemble` weights on `n=120` val; prefer simple equal/coarse weights & temperature regularization) | **Medium** |

---

*End of Phase A Audit & Phase B Research Plan. Awaiting confirmation to proceed cleanly into Phase C (Baseline Backup, Clean Data Loader Verification, Stain Ablation, Experiment Tracking, and Controlled Runs).*
