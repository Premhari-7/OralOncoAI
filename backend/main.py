import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("TORCH_HOME", str(BASE_DIR / "ml_engine" / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(BASE_DIR / "ml_engine" / ".cache" / "huggingface"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from backend.config.database import db
from backend.routers.prediction_router import (
    get_warmup_status,
    router as prediction_router,
    start_background_warmup,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_background_warmup()
    yield


app = FastAPI(
    title="OralOncoAI Two-Stage Clinical Screening API",
    description=(
        "Leak-free dual-stage Oral Cancer screening (Stage 1 Clinical Mouth Photos & "
        "Stage 2 Histopathology Biopsy Slides) with OOD Gatekeeper, 4-View TTA, "
        "Grad-CAM++, and an independent Epidemiological Habit Risk Engine."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

_DEFAULT_CORS = (
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://localhost:3000,http://127.0.0.1:3000,"
    "http://localhost:8080,http://localhost"
)
_CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", _DEFAULT_CORS).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(prediction_router)


@app.get("/health")
@app.get("/api/health")
def health_check():
    warmup = get_warmup_status()
    return {
        "status": "ok",
        "storage_mode": db.storage_mode,
        "models": "pure_image_only_oral_hybrid_net",
        "models_ready": warmup["ready"],
        "model_status": warmup["status"],
    }
