import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError, field_validator

from backend.config.database import (
    db,
    extract_record_name,
    normalize_patient_id,
    normalize_patient_name,
)

STAGE_ALIASES = {
    "stage1": "stage1_clinical",
    "stage1_clinical": "stage1_clinical",
    "mouth": "stage1_clinical",
    "stage2": "stage2_biopsy",
    "stage2_biopsy": "stage2_biopsy",
    "biopsy": "stage2_biopsy",
}


def normalize_stage_name(stage: str) -> str:
    key = stage.strip().lower()
    if key not in STAGE_ALIASES:
        raise ValueError(
            f"Unsupported stage '{stage}'. Use 'stage1_clinical' or 'stage2_biopsy'."
        )
    return STAGE_ALIASES[key]

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", str(BASE_DIR / "ml_engine" / "results")))

router = APIRouter(prefix="/api", tags=["Oral Cancer Screening"])


class ClinicalInputsPayload(BaseModel):
    """Validated patient clinical/epidemiological risk inputs."""

    age: float = Field(45.0, ge=1.0, le=110.0)
    gender: str = Field("Male")
    tobacco_use: int = Field(0, ge=0, le=1)
    betel_quid: int = Field(0, ge=0, le=1)
    smoking: int = Field(0, ge=0, le=1)
    alcohol: int = Field(0, ge=0, le=1)
    lesion_duration_months: float = Field(0.0, ge=0.0, le=120.0)

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, value: str) -> str:
        norm = str(value).strip().lower()
        mapping = {
            "male": "Male",
            "m": "Male",
            "female": "Female",
            "f": "Female",
            "others": "Others",
            "other": "Others",
            "transgender": "Others",
        }
        if norm not in mapping:
            raise ValueError("Biological sex must be 'Male', 'Female', or 'Others'.")
        return mapping[norm]

_ood_guard: Optional[Any] = None
_inference_service: Optional[Any] = None
_warmup_lock = threading.Lock()
_warmup_started = False
_models_ready_event = threading.Event()
_warmup_error: Optional[str] = None


def get_ood_guard() -> Any:
    global _ood_guard
    if _ood_guard is None:
        from backend.services.ood_guard import ImageQualityAndOODGuard

        _ood_guard = ImageQualityAndOODGuard()
    return _ood_guard


def get_inference_service() -> Any:
    global _inference_service
    if _inference_service is None:
        from backend.services.inference_service import OralInferenceService

        _inference_service = OralInferenceService()
    else:
        _inference_service.ensure_loaded()
    return _inference_service


def _background_warmup_worker() -> None:
    global _warmup_error
    try:
        get_ood_guard()
        get_inference_service()
    except Exception as exc:
        _warmup_error = str(exc)
    finally:
        _models_ready_event.set()


def start_background_warmup() -> None:
    """Kick off non-blocking background ML/OOD model loading once per process."""
    global _warmup_started
    if _models_ready_event.is_set() and _warmup_error is None:
        return
    with _warmup_lock:
        if _warmup_started:
            return
        _warmup_started = True
    thread = threading.Thread(target=_background_warmup_worker, daemon=True)
    thread.start()


def get_warmup_status() -> Dict[str, Any]:
    if _warmup_error is not None:
        return {"ready": False, "status": "error", "error": _warmup_error}
    if _models_ready_event.is_set() and _ood_guard is not None and _inference_service is not None:
        return {"ready": True, "status": "ready", "error": None}
    return {"ready": False, "status": "warming_up", "error": None}


def wait_for_models_ready(timeout: float = 12.0) -> bool:
    start_background_warmup()
    return _models_ready_event.wait(timeout=timeout)


@router.post("/predict")
async def predict_oral_lesion(
    file: UploadFile = File(...),
    stage: str = Form("stage1_clinical"),
    patient_id: str = Form("PT-ANON"),
    patient_name: str = Form("Anonymous Patient"),
    age: float = Form(45.0),
    gender: str = Form("Male"),
    tobacco_use: int = Form(0),
    betel_quid: int = Form(0),
    smoking: int = Form(0),
    alcohol: int = Form(0),
    lesion_duration_months: float = Form(0.0),
):
    """Validate uploaded image via OOD gatekeeper, run pure image-only TTA inference, and store scan."""
    try:
        canonical_stage = normalize_stage_name(stage)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    normalized_patient_id = normalize_patient_id(patient_id)
    cleaned_patient_name = (
        re.sub(r"\s+", " ", (patient_name or "").strip()) or "Anonymous Patient"
    )
    normalized_name = normalize_patient_name(cleaned_patient_name)

    # Unique Patient ID guard BEFORE warmup wait, OOD check, ML inference, or saving
    existing_for_id = db.find_patient_records_by_id(normalized_patient_id)
    if existing_for_id:
        conflicting = [
            r
            for r in existing_for_id
            if normalize_patient_name(extract_record_name(r)) != normalized_name
        ]
        if conflicting:
            registered_name = (
                re.sub(r"\s+", " ", str(extract_record_name(conflicting[0]) or "").strip())
                or "another patient"
            )
            reg_info = db.get_patient_registry_info()
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "Patient ID already registered to another patient.",
                    "error_code": "DUPLICATE_PATIENT_ID",
                    "patient_id": normalized_patient_id,
                    "registered_name": registered_name,
                    "last_registered_id": reg_info.get("last_registered_id"),
                    "next_suggested_id": reg_info.get("next_suggested_id"),
                },
            )

    if not wait_for_models_ready(timeout=12.0):
        raise HTTPException(
            status_code=503,
            detail="AI models warming up, please retry in a few seconds",
        )
    if _warmup_error is not None:
        raise HTTPException(
            status_code=500,
            detail=f"AI model initialization failed: {_warmup_error}",
        )

    from backend.services.ood_guard import decode_rgb_from_bytes

    try:
        rgb_uint8 = decode_rgb_from_bytes(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to decode uploaded image: {exc}") from exc

    guard = get_ood_guard()
    ood_result = guard.validate_image(rgb_uint8, canonical_stage)
    if not ood_result["is_valid"]:
        return JSONResponse(
            status_code=422,
            content={
                "error": "OOD_OR_QUALITY_REJECTED",
                "message": ood_result["guidance"],
                "ood_diagnostics": ood_result,
            },
        )

    try:
        validated_clinical = ClinicalInputsPayload(
            age=age,
            gender=gender,
            tobacco_use=tobacco_use,
            betel_quid=betel_quid,
            smoking=smoking,
            alcohol=alcohol,
            lesion_duration_months=lesion_duration_months,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors()) from exc

    clinical_payload: Dict[str, Any] = validated_clinical.model_dump()

    service = get_inference_service()
    prediction = service.predict(rgb_uint8, canonical_stage, clinical_payload)

    record = {
        "patient_id": normalized_patient_id,
        "patient_name": cleaned_patient_name,
        "filename": file.filename or "upload.png",
        "clinical_inputs": clinical_payload,
        "ood_diagnostics": ood_result,
        **prediction,
    }
    stored = db.save_prediction(record)
    return stored


@router.get("/history")
@router.get("/records")
def list_prediction_history(
    limit: int = Query(100, ge=1, le=500),
    search: Optional[str] = Query(None),
    stage: Optional[str] = Query(None),
):
    """Retrieve stored screening and biopsy history records."""
    normalized_stage = normalize_stage_name(stage) if stage else None
    records = db.get_history(limit=limit, search=search, stage=normalized_stage)
    return {
        "storage_mode": db.storage_mode,
        "count": len(records),
        "records": records,
    }


@router.get("/patients/registry-info")
def get_patient_registry_info():
    """Return last registered Patient ID, highest PT-<num>, next sequential ID, and ID->name map."""
    return db.get_patient_registry_info()


@router.delete("/records/{scan_id}")
@router.delete("/history/{scan_id}")
def delete_scan_record(scan_id: str):
    """Delete a single scan record from MongoDB and local JSON fallback."""
    deleted = db.delete_record(scan_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found.")
    return {
        "deleted": True,
        "scan_id": scan_id,
        "registry_info": db.get_patient_registry_info(),
    }


@router.delete("/patients/{patient_id}")
def delete_patient_records(
    patient_id: str,
    patient_name: Optional[str] = Query(None),
):
    """Delete all scan records matching patient_id (and optional patient_name)."""
    deleted_count = db.delete_patient_records(patient_id, patient_name=patient_name)
    if deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No records found for patient '{patient_id}'.",
        )
    return {
        "deleted": True,
        "patient_id": normalize_patient_id(patient_id),
        "deleted_count": deleted_count,
        "registry_info": db.get_patient_registry_info(),
    }


@router.get("/patient/{patient_id}")
def get_patient_progression(patient_id: str):
    """Retrieve chronological Stage 1 -> Stage 2 records for a specific patient."""
    timeline = db.get_patient_timeline(patient_id)
    return {
        "patient_id": patient_id,
        "storage_mode": db.storage_mode,
        "count": len(timeline),
        "timeline": timeline,
    }


@router.get("/benchmarks")
def get_research_benchmarks():
    """Serve baseline, preserved OralHybridNet, upgraded Phase F, post-improvement, OOD audit, and literature comparisons."""
    baseline_path = RESULTS_DIR / "baseline_metrics.json"
    proposed_path = RESULTS_DIR / "proposed_metrics.json"
    ood_path = RESULTS_DIR / "ood_evaluation_report.json"
    archive_path = BASE_DIR / "ml_engine" / "models" / "baseline_archive" / "proposed_metrics.json"
    imp_s1_path = RESULTS_DIR / "improved_stage1_evaluation.json"
    imp_s2_path = RESULTS_DIR / "improved_stage2_evaluation.json"

    baselines = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    proposed = json.loads(proposed_path.read_text(encoding="utf-8")) if proposed_path.exists() else {}
    ood_report = json.loads(ood_path.read_text(encoding="utf-8")) if ood_path.exists() else {}
    preserved_baseline = json.loads(archive_path.read_text(encoding="utf-8")) if archive_path.exists() else {}
    improved_stage1 = json.loads(imp_s1_path.read_text(encoding="utf-8")) if imp_s1_path.exists() else {}
    improved_stage2 = json.loads(imp_s2_path.read_text(encoding="utf-8")) if imp_s2_path.exists() else {}

    return {
        "baselines": baselines,
        "preserved_baseline": preserved_baseline,
        "proposed": proposed,
        "improved_stage1": improved_stage1,
        "improved_stage2": improved_stage2,
        "ood_evaluation": ood_report,
        "published_paper_comparison": proposed.get("published_paper_comparison", []),
        "literature_reference": {
            "citation": "Kumar et al. (2026) [Scientific Reports]; ScienceDirect H&E Study (2025); Cureus Clinical Study (2026); plus Welikala et al. (2020) IEEE Access",
            "reported_metric": "97.60% (Kumar patch) / 96.20% (InceptionV3 prop.) / 94.70% (Cureus clinical) / 87.07% F1 (Welikala MeMoSA)",
            "comparison_note": "Independent cohorts, patch vs full-FOV protocols, and class definitions limit direct numerical equivalence; 5/126 public Stage 2 test images contain inherited cross-label contradictions.",
        },
    }
