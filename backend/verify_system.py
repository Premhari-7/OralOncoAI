import io
import os
import sys
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault("TORCH_HOME", str(BASE_DIR / "ml_engine" / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(BASE_DIR / "ml_engine" / ".cache" / "huggingface"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.config.database import PredictionDatabase
from backend.main import app
from backend.services.inference_service import OralInferenceService
from backend.services.ood_guard import ImageQualityAndOODGuard, decode_rgb_from_bytes


def build_synthetic_non_oral_car_scene() -> np.ndarray:
    """Create a crisp non-medical scene (blue sky, road, stylized vehicle) with high sharpness."""
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    # Sky + horizon + asphalt road
    img[:110, :] = (70, 145, 230)
    img[110:, :] = (55, 58, 62)
    # Road lane markings
    for x in range(10, 224, 42):
        cv2.rectangle(img, (x, 165), (x + 22, 173), (240, 210, 60), -1)
    # Car body & windows & wheels
    cv2.rectangle(img, (40, 105), (185, 148), (20, 90, 210), -1)
    cv2.rectangle(img, (68, 76), (156, 108), (35, 120, 230), -1)
    cv2.rectangle(img, (76, 82), (110, 103), (180, 220, 245), -1)
    cv2.rectangle(img, (116, 82), (148, 103), (180, 220, 245), -1)
    cv2.circle(img, (72, 150), 16, (15, 15, 15), -1)
    cv2.circle(img, (72, 150), 7, (170, 175, 180), -1)
    cv2.circle(img, (154, 150), 16, (15, 15, 15), -1)
    cv2.circle(img, (154, 150), 7, (170, 175, 180), -1)
    # Add fine high-frequency texture on asphalt so blur filter does not trigger prematurely
    rng = np.random.default_rng(123)
    noise = rng.integers(-18, 19, size=(114, 224, 3), dtype=np.int16)
    img[110:] = np.clip(img[110:].astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def main() -> int:
    print("[Verify] Initializing ImageQualityAndOODGuard and OralInferenceService...", flush=True)
    guard = ImageQualityAndOODGuard()
    service = OralInferenceService()

    s1_img_path = sorted((BASE_DIR / "dataset" / "stage1_clinical" / "test" / "cancerous").iterdir())[0]
    s2_img_path = sorted((BASE_DIR / "dataset" / "stage2_biopsy" / "test" / "cancerous").iterdir())[0]

    s1_rgb = decode_rgb_from_bytes(s1_img_path.read_bytes())
    s2_rgb = decode_rgb_from_bytes(s2_img_path.read_bytes())
    ood_rgb = build_synthetic_non_oral_car_scene()

    sample_clinical = {
        "age": 58,
        "gender": "Male",
        "tobacco_use": 1,
        "betel_quid": 1,
        "smoking": 1,
        "alcohol": 0,
        "lesion_duration_months": 6.5,
    }

    all_passed = True

    # 1. Stage 1 Real Test Image -> MUST PASS
    s1_ood = guard.validate_image(s1_rgb, "stage1_clinical")
    s1_ok = bool(s1_ood["is_valid"])
    print(f"[Verify Stage 1 Real] valid={s1_ok} reason={s1_ood['reason']} sim={s1_ood['cosine_similarity']} thresh={s1_ood['threshold']} blur={s1_ood['blur_score']}")
    if s1_ok:
        s1_pred = service.predict(s1_rgb, "stage1_clinical", sample_clinical)
        print(
            f"  -> pred={s1_pred['prediction_label']} prob={s1_pred['visual_malignant_probability']} "
            f"thr={s1_pred['threshold_used']} arch='{s1_pred['architecture_summary']}' "
            f"spread={s1_pred['multi_view_spread_percent']}% epi_idx={s1_pred['clinical_habit_risk_score']}/100 "
            f"triage='{s1_pred['triage_recommendation']}' gradcam_b64={len(s1_pred['gradcam_image_b64'])}"
        )
        assert s1_pred["model_mode"].startswith("pure_image_only_")
        assert len(s1_pred["gradcam_image_b64"]) > 1000
    else:
        all_passed = False

    # 2. Stage 2 Real Test Image -> MUST PASS
    s2_ood = guard.validate_image(s2_rgb, "stage2_biopsy")
    s2_ok = bool(s2_ood["is_valid"])
    print(f"[Verify Stage 2 Real] valid={s2_ok} reason={s2_ood['reason']} sim={s2_ood['cosine_similarity']} thresh={s2_ood['threshold']} blur={s2_ood['blur_score']}")
    if s2_ok:
        s2_pred = service.predict(s2_rgb, "stage2_biopsy", sample_clinical)
        print(
            f"  -> pred={s2_pred['prediction_label']} prob={s2_pred['visual_malignant_probability']} "
            f"thr={s2_pred['threshold_used']} arch='{s2_pred['architecture_summary']}' "
            f"spread={s2_pred['multi_view_spread_percent']}% epi_idx={s2_pred['clinical_habit_risk_score']}/100 "
            f"triage='{s2_pred['triage_recommendation']}' gradcam_b64={len(s2_pred['gradcam_image_b64'])}"
        )
        assert s2_pred["model_mode"].startswith("pure_image_only_")
        assert len(s2_pred["gradcam_image_b64"]) > 1000
    else:
        all_passed = False

    # 3. Synthetic Non-Oral Image -> MUST REJECT AS OOD
    ood_s1 = guard.validate_image(ood_rgb, "stage1_clinical")
    ood_s2 = guard.validate_image(ood_rgb, "stage2_biopsy")
    ood_rejected_s1 = (not ood_s1["is_valid"]) and ood_s1["reason"] == "OUT_OF_DISTRIBUTION"
    ood_rejected_s2 = (not ood_s2["is_valid"]) and ood_s2["reason"] == "OUT_OF_DISTRIBUTION"
    print(f"[Verify OOD Car vs Stage 1] valid={ood_s1['is_valid']} reason={ood_s1['reason']} sim={ood_s1['cosine_similarity']} thresh={ood_s1['threshold']} blur={ood_s1['blur_score']}")
    print(f"[Verify OOD Car vs Stage 2] valid={ood_s2['is_valid']} reason={ood_s2['reason']} sim={ood_s2['cosine_similarity']} thresh={ood_s2['threshold']} blur={ood_s2['blur_score']}")
    if not (ood_rejected_s1 and ood_rejected_s2):
        all_passed = False

    # 4. Verify FastAPI router endpoints in-process (HTTP 422 OOD rejection + benchmarks + health)
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        bench_resp = client.get("/api/benchmarks")
        buf = io.BytesIO()
        Image.fromarray(ood_rgb).save(buf, format="PNG")
        buf.seek(0)
        ood_resp = client.post(
            "/api/predict",
            files={"file": ("synthetic_car.png", buf, "image/png")},
            data={"stage": "stage1_clinical", "patient_id": "PT-OOD-CHECK"},
        )
        api_ok = (
            health_resp.status_code == 200
            and bench_resp.status_code == 200
            and ood_resp.status_code == 422
            and ood_resp.json().get("error") == "OOD_OR_QUALITY_REJECTED"
        )
        print(
            f"[Verify FastAPI Endpoints] health={health_resp.status_code} "
            f"benchmarks={bench_resp.status_code} ood_422={ood_resp.status_code} api_ok={api_ok}"
        )
        if not api_ok:
            all_passed = False

    # 5. Verify persistence fallback round-trip cleanly using a temporary file
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_db = PredictionDatabase(
            mongo_uri="mongodb://127.0.0.1:27099",
            local_path=Path(tmp_dir) / "test_history.json",
        )
        saved = test_db.save_prediction(
            {"patient_id": "PT-TEST-01", "stage": "stage1_clinical", "prediction_label": "cancerous"}
        )
        hist = test_db.get_history(search="PT-TEST-01")
        tl = test_db.get_patient_timeline("PT-TEST-01")
        db_ok = len(hist) == 1 and len(tl) == 1 and hist[0]["scan_id"] == saved["scan_id"]
        print(f"[Verify Persistence] mode={test_db.storage_mode} roundtrip_ok={db_ok}")
        if not db_ok:
            all_passed = False

    print("\n=== SYSTEM VERIFICATION RESULT:", "PASS ===" if all_passed else "FAIL ===")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
