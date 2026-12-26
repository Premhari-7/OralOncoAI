"""Phase E Step 4: Multi-category Image Quality & OOD Gatekeeper Audit (`val` & synthetic probes)."""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
ML_ENGINE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(ML_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_ENGINE_DIR))

os.environ.setdefault("TORCH_HOME", str(ML_ENGINE_DIR / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(ML_ENGINE_DIR / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import torch

from backend.services.ood_guard import ImageQualityAndOODGuard
from dataset_utils import load_stage_splits
from preprocessing import load_rgb_full


def _make_everyday_objects(n: int = 25, seed: int = 101) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    imgs = []
    for _ in range(n):
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        sky = tuple(int(x) for x in rng.integers(90, 220, size=3))
        ground = tuple(int(x) for x in rng.integers(30, 120, size=3))
        img[:128, :] = sky
        img[128:, :] = ground
        for __ in range(int(rng.integers(3, 8))):
            c = tuple(int(x) for x in rng.integers(10, 245, size=3))
            x1, y1 = int(rng.integers(10, 160)), int(rng.integers(20, 180))
            w, h = int(rng.integers(25, 90)), int(rng.integers(20, 75))
            cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), c, -1)
        noise = rng.integers(-15, 16, size=img.shape, dtype=np.int16)
        imgs.append(np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    return imgs


def _make_human_portraits(n: int = 25, seed: int = 202) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    imgs = []
    for _ in range(n):
        img = np.full((256, 256, 3), rng.integers(40, 200, size=3), dtype=np.uint8)
        skin = (int(rng.integers(175, 225)), int(rng.integers(125, 175)), int(rng.integers(95, 145)))
        hair = (int(rng.integers(20, 70)), int(rng.integers(15, 55)), int(rng.integers(10, 45)))
        cv2.ellipse(img, (128, 100), (74, 88), 0, 0, 360, hair, -1)
        cv2.ellipse(img, (128, 130), (58, 76), 0, 0, 360, skin, -1)
        cv2.circle(img, (105, 118), 7, (30, 30, 35), -1)
        cv2.circle(img, (151, 118), 7, (30, 30, 35), -1)
        cv2.ellipse(img, (128, 168), (22, 8), 0, 0, 180, (175, 90, 95), -1)
        noise = rng.integers(-8, 9, size=img.shape, dtype=np.int16)
        imgs.append(np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    return imgs


def _make_skin_lesions(n: int = 25, seed: int = 303) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    imgs = []
    for _ in range(n):
        base = np.full((256, 256, 3), (205, 158, 128), dtype=np.float32)
        bg_shift = rng.normal(0, 12, size=(256, 256, 3)).astype(np.float32)
        img = np.clip(base + bg_shift, 0, 255).astype(np.uint8)
        cx, cy = int(rng.integers(90, 166)), int(rng.integers(90, 166))
        rx, ry = int(rng.integers(25, 65)), int(rng.integers(25, 65))
        pigment = (int(rng.integers(60, 120)), int(rng.integers(38, 82)), int(rng.integers(28, 65)))
        cv2.ellipse(img, (cx, cy), (rx, ry), int(rng.integers(0, 180)), 0, 360, pigment, -1)
        img = cv2.GaussianBlur(img, (9, 9), 2.5)
        for _k in range(12):
            px, py = int(rng.integers(20, 236)), int(rng.integers(20, 236))
            cv2.line(img, (px, py), (px + int(rng.integers(-25, 25)), py + int(rng.integers(-25, 25))), (130, 95, 75), 1)
        imgs.append(img)
    return imgs


def _make_dental_xrays(n: int = 25, seed: int = 404) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    imgs = []
    for _ in range(n):
        gray = rng.integers(25, 65, size=(256, 256), dtype=np.uint8)
        cv2.rectangle(gray, (10, 145), (246, 235), 115, -1)
        for x in range(28, 228, 32):
            h_tooth = int(rng.integers(58, 82))
            cv2.rectangle(gray, (x, 145 - h_tooth // 2), (x + 22, 145 + h_tooth // 2), 205, -1)
            cv2.rectangle(gray, (x + 8, 145 - h_tooth // 3), (x + 14, 145 + h_tooth // 3), 90, -1)
        gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
        noise = rng.normal(0, 8, size=gray.shape)
        gray_u8 = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        imgs.append(np.stack([gray_u8] * 3, axis=-1))
    return imgs


def _make_other_medical_grayscale(n: int = 25, seed: int = 505) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    imgs = []
    for _ in range(n):
        gray = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(gray, (128, 128), (102, 114), 0, 0, 360, 170, 6)
        cv2.ellipse(gray, (128, 128), (92, 102), 0, 0, 360, 75, -1)
        for _k in range(6):
            cv2.ellipse(
                gray,
                (int(rng.integers(75, 180)), int(rng.integers(75, 180))),
                (int(rng.integers(12, 36)), int(rng.integers(10, 28))),
                int(rng.integers(0, 180)),
                0,
                360,
                int(rng.integers(30, 210)),
                -1,
            )
        gray = cv2.GaussianBlur(gray, (7, 7), 1.8)
        noise = rng.normal(0, 10, size=gray.shape)
        gray_u8 = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        imgs.append(np.stack([gray_u8] * 3, axis=-1))
    return imgs


def _eval_batch(guard: ImageQualityAndOODGuard, images: List[np.ndarray], stage: str, expect_valid: bool) -> Dict[str, Any]:
    reasons: Dict[str, int] = {}
    accepted = 0
    rejected = 0
    for rgb in images:
        res = guard.validate_image(rgb, stage)
        if res["is_valid"]:
            accepted += 1
        else:
            rejected += 1
        r = str(res["reason"])
        reasons[r] = reasons.get(r, 0) + 1
    total = max(len(images), 1)
    if expect_valid:
        return {
            "total": len(images),
            "accepted": accepted,
            "rejected": rejected,
            "valid_acceptance_rate": round(accepted / total, 4),
            "false_rejection_rate": round(rejected / total, 4),
            "reason_breakdown": reasons,
        }
    return {
        "total": len(images),
        "rejected": rejected,
        "accepted": accepted,
        "correct_rejection_rate": round(rejected / total, 4),
        "false_acceptance_rate": round(accepted / total, 4),
        "reason_breakdown": reasons,
    }


def main() -> None:
    centroids_path = BASE_DIR / "backend" / "config" / "ood_centroids.pt"
    if centroids_path.exists():
        centroids_path.unlink()

    guard = ImageQualityAndOODGuard(centroids_path=centroids_path)

    s1_splits, _ = load_stage_splits("stage1_clinical", BASE_DIR, sanitize_train=True)
    s2_splits, _ = load_stage_splits("stage2_biopsy", BASE_DIR, sanitize_train=True)

    s1_val_imgs = [load_rgb_full(p) for p in s1_splits["val"]["paths"]]
    s2_val_imgs = [load_rgb_full(p) for p in s2_splits["val"]["paths"]]

    blurry_imgs = [cv2.GaussianBlur(img, (25, 25), 9.0) for img in (s1_val_imgs[:20] + s2_val_imgs[:20])]
    glare_imgs = []
    for img in (s1_val_imgs[20:40] + s2_val_imgs[20:40]):
        g = img.copy()
        h, w = g.shape[:2]
        g[: int(h * 0.60), :] = 254
        glare_imgs.append(g)
    low_res_imgs = [
        cv2.resize(img, (40, 40), interpolation=cv2.INTER_AREA)
        for img in (s1_val_imgs[:15] + s2_val_imgs[:15])
    ]

    everyday = _make_everyday_objects(25)
    portraits = _make_human_portraits(25)
    skin = _make_skin_lesions(25)
    dental_xrays = _make_dental_xrays(25)
    other_med = _make_other_medical_grayscale(25)

    report: Dict[str, Any] = {
        "gatekeeper_config": {
            "blur_threshold": guard.blur_threshold,
            "glare_threshold": guard.glare_threshold,
            "min_dimension_px": guard.min_dimension,
            "stage1_threshold": guard.stage_stats["stage1_clinical"]["threshold"],
            "stage2_threshold": guard.stage_stats["stage2_biopsy"]["threshold"],
        },
        "in_domain_validation": {
            "valid_stage1_oral_photos": _eval_batch(guard, s1_val_imgs, "stage1_clinical", expect_valid=True),
            "valid_stage2_biopsy_slides": _eval_batch(guard, s2_val_imgs, "stage2_biopsy", expect_valid=True),
        },
        "cross_stage_wrong_workflow": {
            "biopsy_uploaded_to_stage1": _eval_batch(guard, s2_val_imgs, "stage1_clinical", expect_valid=False),
            "oral_photo_uploaded_to_stage2": _eval_batch(guard, s1_val_imgs, "stage2_biopsy", expect_valid=False),
        },
        "quality_degraded_probes": {
            "blurry_images_stage1_guard": _eval_batch(guard, blurry_imgs[:20], "stage1_clinical", expect_valid=False),
            "blurry_images_stage2_guard": _eval_batch(guard, blurry_imgs[20:], "stage2_biopsy", expect_valid=False),
            "flash_glare_stage1_guard": _eval_batch(guard, glare_imgs[:20], "stage1_clinical", expect_valid=False),
            "flash_glare_stage2_guard": _eval_batch(guard, glare_imgs[20:], "stage2_biopsy", expect_valid=False),
            "low_res_lt64_stage1_guard": _eval_batch(guard, low_res_imgs[:15], "stage1_clinical", expect_valid=False),
            "low_res_lt64_stage2_guard": _eval_batch(guard, low_res_imgs[15:], "stage2_biopsy", expect_valid=False),
        },
        "synthetic_ood_domains": {
            "everyday_objects_vs_stage1": _eval_batch(guard, everyday, "stage1_clinical", expect_valid=False),
            "everyday_objects_vs_stage2": _eval_batch(guard, everyday, "stage2_biopsy", expect_valid=False),
            "human_portraits_vs_stage1": _eval_batch(guard, portraits, "stage1_clinical", expect_valid=False),
            "human_portraits_vs_stage2": _eval_batch(guard, portraits, "stage2_biopsy", expect_valid=False),
            "skin_lesions_vs_stage1": _eval_batch(guard, skin, "stage1_clinical", expect_valid=False),
            "skin_lesions_vs_stage2": _eval_batch(guard, skin, "stage2_biopsy", expect_valid=False),
            "dental_xrays_vs_stage1": _eval_batch(guard, dental_xrays, "stage1_clinical", expect_valid=False),
            "dental_xrays_vs_stage2": _eval_batch(guard, dental_xrays, "stage2_biopsy", expect_valid=False),
            "other_medical_scans_vs_stage1": _eval_batch(guard, other_med, "stage1_clinical", expect_valid=False),
            "other_medical_scans_vs_stage2": _eval_batch(guard, other_med, "stage2_biopsy", expect_valid=False),
        },
    }

    # Aggregate summaries
    in_tot = (
        report["in_domain_validation"]["valid_stage1_oral_photos"]["total"]
        + report["in_domain_validation"]["valid_stage2_biopsy_slides"]["total"]
    )
    in_acc = (
        report["in_domain_validation"]["valid_stage1_oral_photos"]["accepted"]
        + report["in_domain_validation"]["valid_stage2_biopsy_slides"]["accepted"]
    )

    ood_cats = (
        list(report["cross_stage_wrong_workflow"].values())
        + list(report["quality_degraded_probes"].values())
        + list(report["synthetic_ood_domains"].values())
    )
    ood_tot = sum(c["total"] for c in ood_cats)
    ood_rej = sum(c["rejected"] for c in ood_cats)

    report["overall_summary"] = {
        "valid_total": in_tot,
        "valid_accepted": in_acc,
        "valid_acceptance_rate": round(in_acc / max(in_tot, 1), 4),
        "false_rejection_rate": round((in_tot - in_acc) / max(in_tot, 1), 4),
        "ood_quality_total": ood_tot,
        "ood_quality_rejected": ood_rej,
        "correct_rejection_rate": round(ood_rej / max(ood_tot, 1), 4),
        "false_acceptance_rate": round((ood_tot - ood_rej) / max(ood_tot, 1), 4),
        "provenance_note": "In-domain and cross-stage tests use untouched real validation images; blur/glare/low-res use real val degradations; non-oral domains use deterministic synthetic probes.",
    }

    out_path = ML_ENGINE_DIR / "results" / "ood_evaluation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["overall_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
