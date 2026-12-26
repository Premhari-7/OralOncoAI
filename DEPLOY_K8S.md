# OralOncoAI — Docker & Kubernetes Deployment Guide

Containerization and orchestration assets are organized into dedicated directories:
- **`docker/`**: Multi-stage `frontend.Dockerfile`, `backend.Dockerfile`, `nginx.conf`, and `docker-compose.yml` (`.dockerignore` and `.env.example` sit at the build-context root).
- **`k8s/`**: Namespace-isolated Kubernetes manifests (`oraloncoai`) for backend inference, stateless Nginx frontend, model PVC, ingress routing, and HPA.

---

## 1. Local Docker Compose (CPU Default & GPU Profile)

1. Ensure Stage 1 (`stage1_mouth_best.pth`) and Stage 2 (`stage2_biopsy_best.pth`) exist inside `ml_engine/models/`.
2. Optionally create `.env` from `.env.example`:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Build and start the full stack (`mongo`, `backend` CPU, `frontend` Nginx SPA on `http://localhost:5173`):
   ```powershell
   docker compose -f docker/docker-compose.yml --env-file .env.example up --build
   ```
4. **Optional NVIDIA GPU Backend Profile** (requires NVIDIA Container Toolkit):
   ```powershell
   docker compose -f docker/docker-compose.yml --profile gpu up --build mongo backend-gpu
   ```
5. Verify container health:
   ```powershell
   curl http://localhost:8000/health
   ```
6. Stop stack (preserving MongoDB and model cache volumes):
   ```powershell
   docker compose -f docker/docker-compose.yml down
   ```

---

## 2. Build, Tag & Push Container Images for Kubernetes

Run from the project root (`D:\Major_Project\Oral_cancer_prediction`):

```bash
REGISTRY="ghcr.io/your-org"
TAG="v2.0.0"

# Backend image (CPU PyTorch default; override --build-arg PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu121 for GPU)
docker build -f docker/backend.Dockerfile -t ${REGISTRY}/oraloncoai-backend:${TAG} .
docker push ${REGISTRY}/oraloncoai-backend:${TAG}

# Frontend SPA image (empty VITE_API_BASE_URL uses same-origin `/api/...` via Ingress/Nginx)
docker build -f docker/frontend.Dockerfile --build-arg VITE_API_BASE_URL="" -t ${REGISTRY}/oraloncoai-frontend:${TAG} .
docker push ${REGISTRY}/oraloncoai-frontend:${TAG}
```

Update the `image:` references in `k8s/backend-deployment.yaml` and `k8s/frontend-deployment.yaml` to match your pushed registry and tag.

---

## 3. Deploy to Kubernetes (`k8s/`)

1. **Create Namespace, ConfigMap, and Model PVC:**
   ```bash
   kubectl apply -f k8s/namespace.yaml
   kubectl apply -f k8s/configmap.yaml
   kubectl apply -f k8s/models-pvc.yaml
   ```
2. **Create Real Database Secret (do not apply `secret.example.yaml` directly in production):**
   ```bash
   kubectl create secret generic oraloncoai-secrets \
     --namespace oraloncoai \
     --from-literal=MONGO_URI="mongodb://<your-mongo-service>:27017"
   ```
   *(If omitted, `oraloncoai-secrets` is marked `optional: true` and the backend automatically falls back to `/app/data/local_history.json`.)*
3. **Seed `oraloncoai-models-pvc` once** with `stage1_mouth_best.pth`, `stage2_biopsy_best.pth`, and `baseline_archive/proposed_metrics.json` (e.g., via a temporary helper pod mounting `oraloncoai-models-pvc` + `kubectl cp`).
4. **Apply Workloads, Services, Ingress & HPA:**
   ```bash
   kubectl apply -f k8s/
   ```
   *(Remove or skip `secret.example.yaml` when running `apply -f k8s/` if you created `oraloncoai-secrets` via step 2.)*
5. **Verify Rollout, Logs & Local Port-Forward:**
   ```bash
   kubectl get all -n oraloncoai
   kubectl rollout status deployment/oraloncoai-backend -n oraloncoai
   kubectl rollout status deployment/oraloncoai-frontend -n oraloncoai
   kubectl logs -f deployment/oraloncoai-backend -n oraloncoai

   # Test frontend via NGINX Ingress (map oraloncoai.local) or inspect services directly:
   kubectl port-forward -n oraloncoai svc/oraloncoai-backend 8000:8000
   kubectl port-forward -n oraloncoai svc/oraloncoai-frontend 5173:80
   ```

---

## 4. Architecture & Viva Talking Points

- **Separation of Weights & Compute (`oraloncoai-models-pvc`):** Keeping `stage1_mouth_best.pth` (`EfficientNetV2-S @ 300px`) and `stage2_biopsy_best.pth` (`DenseNet-201`) in a mounted PersistentVolumeClaim avoids embedding ~`400 MB+` of binary checkpoints inside container layers, keeps CI pushes fast, and lets ML checkpoints upgrade cleanly without rebuilding application images.
- **Stateless vs Stateful Scaling (`k8s/hpa.yaml`):** The React/Nginx frontend scales horizontally (`replicas: 2 → 6` via CPU HPA) with zero-downtime `RollingUpdate` (`maxUnavailable: 0`), while PyTorch inference stays pinned (`replicas: 1` by default) to respect RAM/VRAM limits and prevent duplicate model loading overhead.
- **Health Probes & Safe Cold Start:** FastAPI spawns model loading asynchronously during lifespan startup while exposing `/health` (`initialDelaySeconds: 30s` readiness / `45s` liveness), preventing Kubernetes from prematurely restarting slow-booting PyTorch containers.
- **Single-Origin Proxy Routing (`VITE_API_BASE_URL=""`):** Building with empty `VITE_API_BASE_URL` uses relative `/api/...` paths routed seamlessly by NGINX Ingress (`k8s/ingress.yaml`) or `docker/nginx.conf` without cross-origin headaches.
