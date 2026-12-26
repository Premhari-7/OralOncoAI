import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent.parent
ML_ENGINE_DIR = BASE_DIR / "ml_engine"
if str(ML_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_ENGINE_DIR))

os.environ.setdefault("TORCH_HOME", str(ML_ENGINE_DIR / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(ML_ENGINE_DIR / ".cache" / "huggingface"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(ML_ENGINE_DIR / "models")))

CHECKPOINT_PATHS = {
    "stage1_clinical": Path(
        os.environ.get("STAGE1_MODEL_PATH", str(MODELS_DIR / "stage1_mouth_best.pth"))
    ),
    "stage2_biopsy": Path(
        os.environ.get("STAGE2_MODEL_PATH", str(MODELS_DIR / "stage2_biopsy_best.pth"))
    ),
}

_ML_DEPS: Optional[Dict[str, Any]] = None
_ML_DEPS_LOCK = threading.Lock()


def _get_ml_deps() -> Dict[str, Any]:
    """Lazily import heavy PyTorch/TIMM/Albumentations modules when models load."""
    global _ML_DEPS
    if _ML_DEPS is not None:
        return _ML_DEPS
    with _ML_DEPS_LOCK:
        if _ML_DEPS is not None:
            return _ML_DEPS
        import albumentations as A
        import numpy as np
        import torch
        from albumentations.pytorch import ToTensorV2
        from backbones import load_model_from_checkpoint_payload
        from gradcam_utils import (
            encode_rgb_to_base64_png,
            generate_gradcam_plusplus_overlay,
            resolve_cam_target_layers,
        )
        from preprocessing import (
            generate_tta_views,
            preprocess_rgb_array,
            resize_rgb_high_quality,
        )
        from run_phase_e import apply_temperature_to_probs
        from backend.services.ood_guard import normalize_stage_name

        _ML_DEPS = {
            "np": np,
            "torch": torch,
            "eval_transform": A.Compose(
                [
                    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                    ToTensorV2(),
                ]
            ),
            "load_model_from_checkpoint_payload": load_model_from_checkpoint_payload,
            "encode_rgb_to_base64_png": encode_rgb_to_base64_png,
            "generate_gradcam_plusplus_overlay": generate_gradcam_plusplus_overlay,
            "resolve_cam_target_layers": resolve_cam_target_layers,
            "generate_tta_views": generate_tta_views,
            "preprocess_rgb_array": preprocess_rgb_array,
            "resize_rgb_high_quality": resize_rgb_high_quality,
            "apply_temperature_to_probs": apply_temperature_to_probs,
            "normalize_stage_name": normalize_stage_name,
        }
        return _ML_DEPS


def compute_epidemiological_risk(clinical_data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a transparent, rule-based epidemiological habit risk score outside PyTorch."""
    age = min(max(float(clinical_data.get("age", 40)), 1.0), 110.0)
    gender_raw = str(clinical_data.get("gender", "Male")).strip().lower()
    if gender_raw in ("male", "m", "1", "true"):
        gender_label = "Male"
        gender_score = 3.0
        gender_active = True
    elif gender_raw in ("others", "other", "transgender"):
        gender_label = "Others"
        gender_score = 2.0
        gender_active = False
    else:
        gender_label = "Female"
        gender_score = 1.0
        gender_active = False

    tobacco_use = int(bool(int(clinical_data.get("tobacco_use", 0))))
    betel_quid = int(bool(int(clinical_data.get("betel_quid", 0))))
    smoking = int(bool(int(clinical_data.get("smoking", 0))))
    alcohol = int(bool(int(clinical_data.get("alcohol", 0))))
    lesion_months = min(max(float(clinical_data.get("lesion_duration_months", 0.0)), 0.0), 120.0)

    # Evidence-weighted oral oncology epidemiological points (sum max = 100.0)
    betel_score = 24.0 if betel_quid else 0.0
    tobacco_score = 22.0 if tobacco_use else 0.0
    smoking_score = 16.0 if smoking else 0.0
    alcohol_score = 12.0 if alcohol else 0.0
    duration_score = round(min(lesion_months / 12.0, 1.0) * 14.0, 2)
    age_score = round(min(max(age - 30.0, 0.0) / 40.0, 1.0) * 9.0, 2)

    total_score = round(
        min(
            betel_score
            + tobacco_score
            + smoking_score
            + alcohol_score
            + duration_score
            + age_score
            + gender_score,
            100.0,
        ),
        2,
    )

    if total_score >= 55.0:
        tier = "High"
    elif total_score >= 28.0:
        tier = "Moderate"
    else:
        tier = "Low"

    attribution: List[Dict[str, Any]] = [
        {
            "key": "betel_quid",
            "label": "Betel Quid",
            "score": betel_score,
            "max_score": 24.0,
            "active": bool(betel_quid),
            "detail": "Active areca/betel exposure" if betel_quid else "None reported",
        },
        {
            "key": "tobacco_use",
            "label": "Tobacco",
            "score": tobacco_score,
            "max_score": 22.0,
            "active": bool(tobacco_use),
            "detail": "Smokeless tobacco use" if tobacco_use else "None reported",
        },
        {
            "key": "smoking",
            "label": "Smoking",
            "score": smoking_score,
            "max_score": 16.0,
            "active": bool(smoking),
            "detail": "Active smoking history" if smoking else "Non-smoker",
        },
        {
            "key": "alcohol",
            "label": "Alcohol",
            "score": alcohol_score,
            "max_score": 12.0,
            "active": bool(alcohol),
            "detail": "Regular alcohol consumption" if alcohol else "None reported",
        },
        {
            "key": "lesion_duration_months",
            "label": "Lesion Duration",
            "score": duration_score,
            "max_score": 14.0,
            "active": lesion_months >= 0.75,
            "detail": f"{lesion_months:.1f} months",
        },
        {
            "key": "age",
            "label": "Age",
            "score": age_score,
            "max_score": 9.0,
            "active": age >= 45.0,
            "detail": f"{int(round(age))} yrs",
        },
        {
            "key": "gender",
            "label": "Biological Sex",
            "score": gender_score,
            "max_score": 3.0,
            "active": gender_active,
            "detail": gender_label,
        },
    ]

    return {
        "clinical_habit_risk_score": total_score,
        "clinical_habit_risk_tier": tier,
        "factor_attribution": attribution,
    }


def compute_triage_recommendation(
    visual_prob: float,
    clinical_risk_index: float,
    stage: str,
    threshold: float = 0.5,
) -> Dict[str, str]:
    """Combine independent visual AI score and non-validated epidemiological index into triage guidance."""
    clinical_norm = clinical_risk_index / 100.0
    if (
        visual_prob >= max(threshold + 0.12, 0.65)
        or (visual_prob >= threshold and stage == "stage2_biopsy")
        or (visual_prob >= threshold and clinical_norm >= 0.45)
    ):
        triage = "High Malignant Risk"
        if stage == "stage1_clinical":
            rationale = (
                "Visual lesion malignancy likelihood exceeds the calibrated screening threshold. "
                "Urgent specialist oral oncology referral and Stage 2 histopathology biopsy confirmation advised."
            )
        else:
            rationale = (
                "High cellular OSCC histopathology likelihood detected. Immediate pathologist "
                "verification and oncology staging workup recommended."
            )
    elif (
        visual_prob >= threshold
        or visual_prob >= max(threshold * 0.65, 0.25)
        or clinical_norm >= 0.65
    ):
        triage = "Moderate Dysplasia Risk"
        rationale = (
            "Borderline visual features or elevated epidemiological carcinogen exposure. "
            "Recommend close clinical re-examination, toluidine blue / biopsy evaluation, and "
            "targeted tobacco/betel cessation intervention."
        )
    else:
        triage = "Low Risk"
        rationale = (
            "Low visual malignancy probability with low-to-moderate epidemiological exposure. "
            "Continue routine dental surveillance and preventive oral hygiene counseling."
        )
    return {"triage_recommendation": triage, "triage_rationale": rationale}


class OralInferenceService:
    """Dynamic two-stage pure image-only inference engine supporting lazy/async loading, ensembles, TTA, T-calibration, and Grad-CAM++."""

    def __init__(self, lazy: bool = False) -> None:
        self.device: Any = None
        self.use_amp: bool = False
        self.stage_bundles: Dict[str, Dict[str, Any]] = {}
        self.checkpoint_meta: Dict[str, Dict[str, Any]] = {}
        self._load_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._loading_started = False
        self._load_error: Optional[str] = None
        if not lazy:
            self.ensure_loaded()

    def is_ready(self) -> bool:
        return self._ready_event.is_set() and self._load_error is None and bool(self.stage_bundles)

    def wait_until_ready(self, timeout: Optional[float] = None) -> bool:
        return self._ready_event.wait(timeout=timeout) and self._load_error is None

    def start_background_load(self) -> None:
        with self._load_lock:
            if self._loading_started or self.is_ready():
                return
            self._loading_started = True
        thread = threading.Thread(target=self._background_load_worker, daemon=True)
        thread.start()

    def _background_load_worker(self) -> None:
        try:
            self.ensure_loaded()
        except Exception as exc:
            self._load_error = str(exc)
            self._ready_event.set()

    def ensure_loaded(self) -> None:
        if self.is_ready():
            return
        with self._load_lock:
            if self.is_ready():
                return
            self._loading_started = True
            self._load_error = None
            try:
                self._load_models()
                self._ready_event.set()
            except Exception as exc:
                self._load_error = str(exc)
                self._ready_event.set()
                raise

    def _load_models(self) -> None:
        deps = _get_ml_deps()
        torch = deps["torch"]
        load_model_from_checkpoint_payload = deps["load_model_from_checkpoint_payload"]
        resolve_cam_target_layers = deps["resolve_cam_target_layers"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.device.type == "cuda"

        for stage_name, ckpt_path in CHECKPOINT_PATHS.items():
            if not ckpt_path.exists():
                raise FileNotFoundError(
                    f"Required checkpoint missing for {stage_name}: {ckpt_path}"
                )
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if ckpt.get("use_clinical", False):
                raise RuntimeError(
                    f"Checkpoint {ckpt_path} has use_clinical=True; pure image-only checkpoint required."
                )

            raw_members = ckpt.get("ensemble_members") or [
                {
                    "exp_id": ckpt.get("exp_id", ckpt_path.stem),
                    "arch": ckpt.get("arch", "oral_hybrid"),
                    "img_size": int(ckpt.get("img_size", 224)),
                    "preproc_mode": str(ckpt.get("preproc_mode", "lab_clahe_12")),
                    "reinhard_stats": ckpt.get("reinhard_stats"),
                    "dropout": float(ckpt.get("dropout", 0.30)),
                    "drop_path_rate": float(ckpt.get("drop_path_rate", 0.20)),
                    "weight": 1.0,
                    "model_state_dict": ckpt["model_state_dict"],
                }
            ]

            loaded_members = []
            for m in raw_members:
                model, arch = load_model_from_checkpoint_payload(m, device=self.device)
                loaded_members.append(
                    {
                        "exp_id": str(m.get("exp_id", arch)),
                        "arch": arch,
                        "img_size": int(m.get("img_size", 224)),
                        "preproc_mode": str(m.get("preproc_mode", "lab_clahe_12")),
                        "reinhard_stats": m.get("reinhard_stats"),
                        "weight": float(m.get("weight", 1.0)),
                        "model": model,
                    }
                )

            # Normalize ensemble weights defensively
            total_w = sum(m["weight"] for m in loaded_members) or 1.0
            for m in loaded_members:
                m["weight"] = m["weight"] / total_w

            tta_mode = str(ckpt.get("tta_mode", "single"))
            temperature = float(ckpt.get("temperature", 1.0))
            optimal_threshold = float(ckpt.get("optimal_threshold", 0.5))
            _, cam_layer_name = resolve_cam_target_layers(loaded_members[0]["model"])

            arch_summary = " + ".join(
                f"{m['arch']} ({m['img_size']}px)" for m in loaded_members
            )

            self.stage_bundles[stage_name] = {
                "is_ensemble": bool(ckpt.get("is_ensemble", len(loaded_members) > 1)),
                "members": loaded_members,
                "tta_mode": tta_mode,
                "temperature": temperature,
                "optimal_threshold": optimal_threshold,
                "cam_layer": cam_layer_name,
                "arch_summary": arch_summary,
            }
            self.checkpoint_meta[stage_name] = {
                "exp_id": ckpt.get("exp_id", loaded_members[0]["exp_id"]),
                "arch": loaded_members[0]["arch"],
                "architecture_summary": arch_summary,
                "is_ensemble": bool(ckpt.get("is_ensemble", len(loaded_members) > 1)),
                "ensemble_arches": [m["arch"] for m in loaded_members],
                "weights": [round(m["weight"], 4) for m in loaded_members],
                "img_size": loaded_members[0]["img_size"],
                "preproc_mode": loaded_members[0]["preproc_mode"],
                "tta_mode": tta_mode,
                "temperature": round(temperature, 4),
                "optimal_threshold": round(optimal_threshold, 4),
                "target_layer": cam_layer_name,
                "epoch": ckpt.get("epoch"),
                "val_score": ckpt.get("val_score"),
                "use_clinical": False,
            }

    def predict(
        self, rgb_uint8: Any, stage: str, clinical_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run frozen deterministic preprocessing, TTA/ensemble inference, Grad-CAM++, and epidemiological risk."""
        self.ensure_loaded()
        deps = _get_ml_deps()
        np = deps["np"]
        torch = deps["torch"]
        eval_transform = deps["eval_transform"]
        encode_rgb_to_base64_png = deps["encode_rgb_to_base64_png"]
        generate_gradcam_plusplus_overlay = deps["generate_gradcam_plusplus_overlay"]
        generate_tta_views = deps["generate_tta_views"]
        preprocess_rgb_array = deps["preprocess_rgb_array"]
        resize_rgb_high_quality = deps["resize_rgb_high_quality"]
        apply_temperature_to_probs = deps["apply_temperature_to_probs"]
        normalize_stage_name = deps["normalize_stage_name"]

        canonical_stage = normalize_stage_name(stage)
        bundle = self.stage_bundles[canonical_stage]
        tta_mode = bundle["tta_mode"]
        temperature = bundle["temperature"]
        threshold = bundle["optimal_threshold"]
        members = bundle["members"]

        ens_raw_prob = 0.0
        per_view_ens: Optional[Any] = None
        view_names: List[str] = ["original"]
        primary_orig_vis: Optional[Any] = None
        primary_proc_vis: Optional[Any] = None

        for idx, mem in enumerate(members):
            img_sz = mem["img_size"]
            proc_rgb = preprocess_rgb_array(
                rgb_uint8,
                preproc_mode=mem["preproc_mode"],
                target_size=img_sz,
                reinhard_stats=mem.get("reinhard_stats"),
            )
            views, v_names = generate_tta_views(proc_rgb, tta_mode=tta_mode)
            if idx == 0:
                view_names = v_names
                primary_orig_vis = resize_rgb_high_quality(rgb_uint8, img_sz)
                primary_proc_vis = proc_rgb

            batch_tensors = torch.stack(
                [eval_transform(image=v)["image"] for v in views], dim=0
            ).to(self.device)

            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = mem["model"](batch_tensors)
                v_probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()

            ens_raw_prob += mem["weight"] * float(np.mean(v_probs))
            if per_view_ens is None:
                per_view_ens = mem["weight"] * v_probs
            elif len(per_view_ens) == len(v_probs):
                per_view_ens = per_view_ens + mem["weight"] * v_probs

        visual_prob = float(
            apply_temperature_to_probs(np.array([ens_raw_prob]), temperature)[0]
        )
        cal_view_probs = (
            apply_temperature_to_probs(per_view_ens, temperature)
            if per_view_ens is not None
            else np.array([visual_prob])
        )
        spread_pct = round(float(np.std(cal_view_probs) * 100.0), 2)
        pred_label = "cancerous" if visual_prob >= threshold else "non_cancerous"

        view_probabilities = {
            name: round(float(p), 4) for name, p in zip(view_names, cal_view_probs)
        }

        primary_tensor = eval_transform(image=primary_proc_vis)["image"].unsqueeze(0)
        gradcam_b64, _, _, _ = generate_gradcam_plusplus_overlay(
            model=members[0]["model"],
            image_tensor=primary_tensor,
            rgb_image=primary_orig_vis,
            clinical_tensor=None,
            target_class=1,
        )
        original_b64 = encode_rgb_to_base64_png(primary_orig_vis)

        epi = compute_epidemiological_risk(clinical_data)
        triage = compute_triage_recommendation(
            visual_prob,
            epi["clinical_habit_risk_score"],
            canonical_stage,
            threshold=threshold,
        )

        return {
            "stage": canonical_stage,
            "model_mode": f"pure_image_only_{tta_mode}_tta",
            "architecture_summary": bundle["arch_summary"],
            "tta_mode": tta_mode,
            "temperature": round(temperature, 4),
            "threshold_used": round(threshold, 4),
            "target_layer": bundle["cam_layer"],
            "visual_malignant_probability": round(visual_prob, 4),
            "visual_malignant_percent": round(visual_prob * 100.0, 2),
            "multi_view_spread_percent": spread_pct,
            "view_probabilities": view_probabilities,
            "prediction_label": pred_label,
            "original_image_b64": original_b64,
            "gradcam_image_b64": gradcam_b64,
            "clinical_habit_risk_score": epi["clinical_habit_risk_score"],
            "clinical_habit_risk_tier": epi["clinical_habit_risk_tier"],
            "factor_attribution": epi["factor_attribution"],
            "triage_recommendation": triage["triage_recommendation"],
            "triage_rationale": triage["triage_rationale"],
            "checkpoint_info": self.checkpoint_meta[canonical_stage],
        }
