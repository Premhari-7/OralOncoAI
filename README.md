<p align="center">
  <a href="https://github.com/Premhari-7/OralOncoAI">
    <kbd>
      <img src="frontend/src/assets/LOGO.png" alt="OralOncoAI Logo" width="168" />
    </kbd>
  </a>
</p>

<p align="center">
  <img src=".github/assets/hero-title.svg" width="100%" alt="OralOncoAI animated header banner" />
</p>

<p align="center">
  <a href="https://github.com/Premhari-7/OralOncoAI/releases/tag/v1.0-data-models">
    <img src="https://img.shields.io/github/v/release/Premhari-7/OralOncoAI?style=flat-square&label=Release&color=0D9488&labelColor=18181B&logo=github&logoColor=F4F4F5" alt="Latest Release" />
  </a>
  <img src="https://img.shields.io/badge/Stage%201-EfficientNetV2--S-0284C7?style=flat-square&labelColor=18181B&logo=pytorch&logoColor=F4F4F5" alt="Stage 1 EfficientNetV2-S" />
  <img src="https://img.shields.io/badge/Stage%202-DenseNet--201-0D9488?style=flat-square&labelColor=18181B&logo=pytorch&logoColor=F4F4F5" alt="Stage 2 DenseNet-201" />
  <img src="https://img.shields.io/badge/Frontend-React%20%2B%20Vite-27272A?style=flat-square&labelColor=18181B&logo=react&logoColor=61DAFB" alt="React + Vite" />
  <img src="https://img.shields.io/badge/Backend-FastAPI-27272A?style=flat-square&labelColor=18181B&logo=fastapi&logoColor=009688" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Database-MongoDB-27272A?style=flat-square&labelColor=18181B&logo=mongodb&logoColor=47A248" alt="MongoDB" />
  <img src="https://img.shields.io/badge/Container-Docker%20%26%20K8s-27272A?style=flat-square&labelColor=18181B&logo=docker&logoColor=2496ED" alt="Docker & Kubernetes" />
</p>

<p align="center">
  <a href="https://prem-hari-portfolio.vercel.app/">
    <img src="https://img.shields.io/badge/Author-Prem%20Hari%20S-27272A?style=flat-square&labelColor=18181B&logo=github&logoColor=F4F4F5" alt="Author Prem Hari S" />
  </a>
  <a href="https://github.com/Premhari-7/OralOncoAI">
    <img src="https://img.shields.io/badge/Source-GitHub%20Repository-27272A?style=flat-square&labelColor=18181B&logo=git&logoColor=F4F4F5" alt="GitHub Repository" />
  </a>
  <a href="DEPLOY_K8S.md">
    <img src="https://img.shields.io/badge/Deployment-K8s%20Guide-27272A?style=flat-square&labelColor=18181B&logo=kubernetes&logoColor=326CE5" alt="Kubernetes Deployment Guide" />
  </a>
</p>

<p align="center">
  <img src=".github/assets/divider-pulse.svg" width="100%" alt="" />
</p>

## Overview

OralOncoAI separates intraoral screening from microscopic biopsy confirmation into two independent, image-only deep-learning stages backed by a React + Vite frontend and a FastAPI inference backend:

- **Stage 1 (Clinical Mouth Photo Screening):** Evaluates clinical intraoral photographs using pure image inputs (`use_clinical=False`) backed by a local `EfficientNetV2-S` checkpoint.
- **Stage 2 (Histopathology Biopsy Confirmation):** Evaluates H&E stained microscopy slides independently using a local `DenseNet-201` checkpoint.
- **Quality & Out-of-Distribution (OOD) Gatekeeper:** Checks image quality (blur, glare, resolution, aspect ratio) and deep feature cosine similarity (`backend/services/ood_guard.py`) before running model inference.
- **Explainability & Independent Clinical Risk Engine:** Generates `Grad-CAM++` saliency overlays and computes a separate rule-based 7-factor Epidemiological Risk Index (`age`, `gender`, `tobacco_use`, `betel_quid`, `smoking`, `alcohol`, `lesion_duration_months`) outside PyTorch weights to avoid synthetic metadata leakage.
- **API & Persistence:** FastAPI (`backend/main.py`) exposes `/health`, `/api/health`, `/api/predict`, `/api/records`, `/api/patients/registry-info`, `/api/patient/{patient_id}`, and `/api/benchmarks`, storing records in MongoDB with automatic fallback to local JSON persistence.

## Inference Pipeline

<p align="center">
  <img src=".github/assets/pipeline.svg" width="100%" alt="OralOncoAI animated inference pipeline" />
</p>

## Model Evaluation & Dataset Summary

### Test-Set Benchmarks

| Stage | Backbone & Inference Config | Test Accuracy | Primary Safety Metric | Ranking / Reliability |
| :--- | :--- | :---: | :---: | :---: |
| **Stage 1 (Clinical)** | `tf_efficientnetv2_s` @ `300px` (2-view TTA, `T=0.6691`, `thr=0.5`) | **93.55%** (`+3.23 pp` vs `90.32%`, 95% CI: `89.68%–97.42%`, `n=155`) | **95.65% Specificity** (`+8.69 pp`, FP `9 -> 3`) | `0.9850` ROC-AUC · `0.9890` PR-AUC |
| **Stage 2 (Biopsy)** | `densenet201 + densenet201` `224+288` (single view, `T=0.6632`, `thr=0.64`) | **92.06%** (`+0.79 pp` vs `91.27%`, Clean-Label Acc: `96.03%`, `n=126`) | **93.68% OSCC Recall** (`89/95` detected) | `0.9938` PR-AUC · `97.00%` OOD Rejection |

### Dataset Split Breakdown

| Dataset | Train | Validation | Test | Total | Split Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 (Clinical Mouth Photos)** | `718` | `154` | `155` | **`1,027`** | `69.91% / 15.00% / 15.09%` |
| **Stage 2 (Histopathology Biopsy)** | `4,946` (`2,511` cancerous + `2,435` non-cancerous) | `120` | `126` (`95` OSCC + `31` non-OSCC) | **`5,192`** | `95.26% / 2.31% / 2.43%` |
| **Combined Total** | **`5,664`** | **`274`** | **`281`** | **`6,219`** | — |

<p align="center">
  <img src=".github/assets/divider-pulse.svg" width="100%" alt="" />
</p>

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Deep Learning** | ![PyTorch](https://img.shields.io/badge/PyTorch-18181B?style=flat-square&logo=pytorch&logoColor=EE4C2C) `EfficientNetV2-S`, `DenseNet-201`, `Grad-CAM++`, Cosine OOD Guard |
| **Backend API** | ![FastAPI](https://img.shields.io/badge/FastAPI-18181B?style=flat-square&logo=fastapi&logoColor=009688) ![Python](https://img.shields.io/badge/Python-18181B?style=flat-square&logo=python&logoColor=3776AB) Uvicorn, REST Inference & Registry Endpoints |
| **Frontend UI** | ![React](https://img.shields.io/badge/React-18181B?style=flat-square&logo=react&logoColor=61DAFB) ![Vite](https://img.shields.io/badge/Vite-18181B?style=flat-square&logo=vite&logoColor=646CFF) Recharts, `lucide-react`, `@hugeicons/react`, WebGL2 React Bits |
| **Persistence** | ![MongoDB](https://img.shields.io/badge/MongoDB-18181B?style=flat-square&logo=mongodb&logoColor=47A248) Automatic fallback to local JSON (`local_history.json`) |
| **Infrastructure** | ![Docker](https://img.shields.io/badge/Docker-18181B?style=flat-square&logo=docker&logoColor=2496ED) ![Kubernetes](https://img.shields.io/badge/Kubernetes-18181B?style=flat-square&logo=kubernetes&logoColor=326CE5) ![Nginx](https://img.shields.io/badge/Nginx-18181B?style=flat-square&logo=nginx&logoColor=009639) CPU/CUDA Multi-Stage Builds, HPA, Ingress |

## Architecture & UI Notes

- **Theme & Typography:** Neutral charcoal/black Dark Theme paired with crisp Light Mode (`Inter` for UI/metrics and `Cormorant Garamond` for display headings), toggled via a smooth slider control while locking A4 clinical referral printouts (`@media print`) to high-contrast dark ink on white paper.
- **Navbar & Interactive Glass UI:** Sticky dusty-black header bar with scroll-direction auto-hide/reveal, responsive hamburger menu below `1280px`, SVG/canvas icons via `lucide-react` and `@hugeicons/react`, and WebGL2/motion React Bits primitives (`GlassSurface`, `GlassGroup`, `GlassLens`, `MetallicPaint`, `LiquidPageSweep`, `SlideCommit`, `FoldSend`, `HoldButton`, `SwipeToast`).
- **Clinical Workflow Safeguards:** Enforces unique normalized Patient IDs with sequential ID suggestions, longitudinal Stage 1 + Stage 2 referral report views with 12-hour `AM/PM` timestamps, Recharts visual comparisons, and hidden scrollbars with full wheel, trackpad, touch, and keyboard scrolling.

<p align="center">
  <img src=".github/assets/divider-pulse.svg" width="100%" alt="" />
</p>

## Model Weights & Datasets

<p>
  <a href="https://github.com/Premhari-7/OralOncoAI/releases/tag/v1.0-data-models">
    <img src="https://img.shields.io/badge/GitHub%20Release-v1.0--data--models-0D9488?style=flat-square&labelColor=18181B&logo=github&logoColor=F4F4F5" alt="GitHub Release v1.0-data-models" />
  </a>
</p>

Large training datasets and binary model weights are intentionally excluded via `.gitignore` (`dataset/`, `raw_biopsy_data/`, `raw_mouth_data/`, `*.pth`, `*.pt`, and related formats) to keep the repository lightweight. All trained production checkpoints and segmented datasets are hosted under [Releases (`v1.0-data-models`)](https://github.com/Premhari-7/OralOncoAI/releases/tag/v1.0-data-models).

### Release Assets (`v1.0-data-models`)

| Asset | Size | Purpose | Target Path After Placement | Download |
| :--- | :---: | :--- | :--- | :---: |
| `stage1_mouth_best.pth` | 155.72 MB | Stage 1 model weights (required for inference) | `ml_engine/models/stage1_mouth_best.pth` | [![PTH](https://img.shields.io/badge/Download-PTH-0D9488?style=flat-square&labelColor=18181B&logo=pytorch&logoColor=F4F4F5)](https://github.com/Premhari-7/OralOncoAI/releases/download/v1.0-data-models/stage1_mouth_best.pth) |
| `stage2_biopsy_best.pth` | 211.17 MB | Stage 2 model weights (required for inference) | `ml_engine/models/stage2_biopsy_best.pth` | [![PTH](https://img.shields.io/badge/Download-PTH-0D9488?style=flat-square&labelColor=18181B&logo=pytorch&logoColor=F4F4F5)](https://github.com/Premhari-7/OralOncoAI/releases/download/v1.0-data-models/stage2_biopsy_best.pth) |
| `stage1_clinical.zip` | 169.99 MB | Stage 1 clinical intraoral dataset | Extract into `dataset/` | [![ZIP](https://img.shields.io/badge/Download-ZIP-27272A?style=flat-square&labelColor=18181B&logo=github&logoColor=F4F4F5)](https://github.com/Premhari-7/OralOncoAI/releases/download/v1.0-data-models/stage1_clinical.zip) |
| `stage2_metadata.csv` | 0.48 MB | Stage 2 biopsy metadata | `dataset/stage2_biopsy/metadata.csv` | [![CSV](https://img.shields.io/badge/Download-CSV-27272A?style=flat-square&labelColor=18181B&logo=files&logoColor=F4F4F5)](https://github.com/Premhari-7/OralOncoAI/releases/download/v1.0-data-models/stage2_metadata.csv) |
| `stage2_test.zip` | 306.40 MB | Stage 2 biopsy test split | Extract into `dataset/stage2_biopsy/` | [![ZIP](https://img.shields.io/badge/Download-ZIP-27272A?style=flat-square&labelColor=18181B&logo=github&logoColor=F4F4F5)](https://github.com/Premhari-7/OralOncoAI/releases/download/v1.0-data-models/stage2_test.zip) |
| `stage2_val.zip` | 284.37 MB | Stage 2 biopsy validation split | Extract into `dataset/stage2_biopsy/` | [![ZIP](https://img.shields.io/badge/Download-ZIP-27272A?style=flat-square&labelColor=18181B&logo=github&logoColor=F4F4F5)](https://github.com/Premhari-7/OralOncoAI/releases/download/v1.0-data-models/stage2_val.zip) |
| `stage2_train_cancerous.zip` | 1822.79 MB | Stage 2 biopsy train (`cancerous`) | Extract into `dataset/stage2_biopsy/train/` | [![ZIP](https://img.shields.io/badge/Download-ZIP-27272A?style=flat-square&labelColor=18181B&logo=github&logoColor=F4F4F5)](https://github.com/Premhari-7/OralOncoAI/releases/download/v1.0-data-models/stage2_train_cancerous.zip) |
| `stage2_train_non_cancerous.zip` | 590.29 MB | Stage 2 biopsy train (`non_cancerous`) | Extract into `dataset/stage2_biopsy/train/` | [![ZIP](https://img.shields.io/badge/Download-ZIP-27272A?style=flat-square&labelColor=18181B&logo=github&logoColor=F4F4F5)](https://github.com/Premhari-7/OralOncoAI/releases/download/v1.0-data-models/stage2_train_non_cancerous.zip) |

- **OOD Centroids (Local / External):** `backend/config/ood_centroids.pt` is not bundled in `v1.0-data-models`; generate it using the OOD calibration/audit scripts in `ml_engine/` or distribute it alongside checkpoints.
- To run the app UI and live inference on another machine without retraining, downloading only the two `.pth` checkpoint files is enough.

### Setup & Placement Instructions (After `git clone`)

Because `dataset/` and `ml_engine/models/` are excluded by `.gitignore`, they do not appear in the cloned repo until you create the base folders locally inside the repository root:

```powershell
# Windows PowerShell
New-Item -ItemType Directory -Force -Path "ml_engine/models", "dataset", "dataset/stage2_biopsy/train" | Out-Null
```

```bash
# Linux / macOS
mkdir -p ml_engine/models dataset dataset/stage2_biopsy/train
```

1. **Place the Model Weights** (required for running predictions):
   - Copy `stage1_mouth_best.pth` to `ml_engine/models/stage1_mouth_best.pth`
   - Copy `stage2_biopsy_best.pth` to `ml_engine/models/stage2_biopsy_best.pth`
2. **Place the Stage 1 Clinical Dataset:**
   - Extract `stage1_clinical.zip` into `dataset/` (creates `dataset/stage1_clinical/`).
3. **Place the Stage 2 Biopsy Dataset:**
   - Rename/move `stage2_metadata.csv` to `dataset/stage2_biopsy/metadata.csv`
   - Extract `stage2_test.zip` into `dataset/stage2_biopsy/` (creates `test/`)
   - Extract `stage2_val.zip` into `dataset/stage2_biopsy/` (creates `val/`)
   - Extract `stage2_train_cancerous.zip` into `dataset/stage2_biopsy/train/` (creates `cancerous/`)
   - Extract `stage2_train_non_cancerous.zip` into `dataset/stage2_biopsy/train/` (creates `non_cancerous/`)

> **Windows Extraction Tip:** When using Windows **Extract All**, remove the extra zip-name folder appended at the end of the destination path so you do not end up with double-nested folders such as `dataset/stage1_clinical/stage1_clinical/` or `dataset/stage2_biopsy/test/test/`.

### Expected Final Folder Structure

```text
OralOncoAI/
├── ml_engine/
│   └── models/
│       ├── stage1_mouth_best.pth
│       └── stage2_biopsy_best.pth
└── dataset/
    ├── stage1_clinical/
    └── stage2_biopsy/
        ├── metadata.csv
        ├── test/
        ├── val/
        └── train/
            ├── cancerous/
            └── non_cancerous/
```

Custom locations can be configured with `MODELS_DIR`, `STAGE1_MODEL_PATH`, `STAGE2_MODEL_PATH`, `OOD_CENTROIDS_PATH`, and `RESULTS_DIR` as documented in `.env.example`. Precomputed local evaluation JSON snapshots remain in `ml_engine/results/`.

<p align="center">
  <img src=".github/assets/divider-pulse.svg" width="100%" alt="" />
</p>

## Local Setup

Create a local environment file from `.env.example` before running services manually:

```bash
cp .env.example .env
```

Adjust `.env` as needed (for standalone Vite dev against port `8000`, Vite proxies `/api` to `http://127.0.0.1:8000` or you can set `VITE_API_BASE_URL=http://localhost:8000`; leave `VITE_API_BASE_URL` blank when serving behind Nginx/Ingress).

### Backend (FastAPI + PyTorch)

Run from the repository root (`OralOncoAI/` or `D:\Major_Project\Oral_cancer_prediction`):

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

If MongoDB (`MONGO_URI`) is not running locally, the database layer automatically falls back to `backend/config/local_history.json` (or `LOCAL_HISTORY_PATH`).

### Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

For production bundling:

```bash
cd frontend
npm run build
```

## Containerization & Deployment

Container and cluster definitions are organized into separate directories at the repository root:

- **`docker/` & Root Context Files:** Multi-stage `frontend.Dockerfile` (Node build -> Nginx SPA + `/api` proxy via `docker/nginx.conf`), multi-stage non-root `backend.Dockerfile` (CPU default with CUDA build-arg support), `docker/docker-compose.yml` (`mongo`, `backend`, optional `gpu` profile `backend-gpu`, and `frontend`), paired with context `.dockerignore` and `.env.example`.
- **`k8s/`:** Namespace-isolated (`oraloncoai`) Kubernetes manifests including `ConfigMap`, `secret.example.yaml` template, persistent `models-pvc` for external `.pth` weights, frontend and backend Deployments/Services with `/health` probes, NGINX Ingress (`/api` + `/`), and frontend CPU HPA.
- **Full Guide:** See [DEPLOY_K8S.md](DEPLOY_K8S.md) for `docker compose -f docker/docker-compose.yml --env-file .env.example up --build`, image registry tagging, PVC seeding, `kubectl apply -f k8s/`, and port-forward commands.

## Author & Disclaimer

**Author:** [Prem Hari S](https://prem-hari-portfolio.vercel.app/)

**Disclaimer:** OralOncoAI is an academic research and clinical decision-support prototype. Visual predictions, OOD scores, and epidemiological risk points are assistive indicators only and must not replace clinical examination, histopathological biopsy confirmation by a qualified pathologist, or certified diagnostic medical devices.

<p align="center">
  <img src=".github/assets/footer-grid.svg" width="100%" alt="OralOncoAI footer" />
</p>