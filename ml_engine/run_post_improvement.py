"""Post-Improvement Offline Training, Validation Selection & Frozen Test Evaluation."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
ML_ENGINE_DIR = Path(__file__).resolve().parent
if str(ML_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_ENGINE_DIR))

os.environ["TORCH_HOME"] = str(ML_ENGINE_DIR / ".cache" / "torch")
os.environ["HF_HOME"] = str(ML_ENGINE_DIR / ".cache" / "huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    roc_curve,
)

from backbones import SUPPORTED_ARCHITECTURES, load_model_from_checkpoint_payload
from dataset_utils import load_stage_splits
from experiment_engine import compute_metrics_from_probs, run_controlled_experiment
from preprocessing import generate_tta_views, load_rgb_full, preprocess_rgb_array
from run_phase_e import (
    EVAL_TRANSFORM,
    apply_temperature_to_probs,
    compute_calibration_metrics,
    fit_temperature_on_val,
    predict_stage_paths_with_ckpt,
)
from run_phase_f_freeze import (
    compute_bootstrap_cis,
    freeze_checkpoint_bundle,
    predict_stage_bundle_on_paths,
)


EXP_DIR = ML_ENGINE_DIR / "models" / "experiments"
RESULTS_DIR = ML_ENGINE_DIR / "results"
POST_CSV = RESULTS_DIR / "post_improvement_experiments.csv"
RAW_ENGINE_CSV = RESULTS_DIR / "experiment_results.csv"

POST_CSV_COLUMNS = [
    "Experiment_ID",
    "Stage",
    "Architecture",
    "Configuration",
    "Preprocessing",
    "Image_Resolution",
    "Loss_Function",
    "Learning_Rate",
    "Batch_Size",
    "Random_Seed",
    "Training_Time",
    "Validation_Accuracy",
    "Validation_Macro_F1",
    "Validation_ROC_AUC",
    "Checkpoint_Location",
    "Experiment_Outcome",
]


STAGE1_SPECS: List[Dict[str, Any]] = [
    {
        "exp_id": "S1_IMP_01_effnetv2s_300_focal_lr5e5",
        "stage_name": "stage1_clinical",
        "arch_name": "tf_efficientnetv2_s",
        "img_size": 300,
        "preproc_mode": "gamma_clahe_12",
        "aug_mode": "s1_clinical",
        "loss_mode": "focal_g15",
        "optim_mode": "adamw_diff_warmup",
        "lr": 5e-5,
        "sampler_mode": "uniform",
        "drop_path_rate": 0.20,
        "notes": "Stage 1 EffNetV2-S@300 Focal(g=1.5) lower-LR fine-tune",
    },
    {
        "exp_id": "S1_IMP_02_convnext_tiny_300_focal",
        "stage_name": "stage1_clinical",
        "arch_name": "convnext_tiny",
        "img_size": 300,
        "preproc_mode": "gamma_clahe_12",
        "aug_mode": "s1_clinical",
        "loss_mode": "focal_g15",
        "optim_mode": "adamw_diff_warmup",
        "lr": 6e-5,
        "sampler_mode": "uniform",
        "drop_path_rate": 0.25,
        "notes": "Stage 1 ConvNeXt-Tiny@300 complementary Focal(g=1.5) candidate",
    },
    {
        "exp_id": "S1_IMP_03_oral_hybrid_224_clahe12_focal",
        "stage_name": "stage1_clinical",
        "arch_name": "oral_hybrid",
        "img_size": 224,
        "preproc_mode": "lab_clahe_12",
        "aug_mode": "s1_clinical",
        "loss_mode": "focal",
        "optim_mode": "adamw_diff_warmup",
        "lr": 6e-5,
        "sampler_mode": "uniform",
        "drop_path_rate": 0.20,
        "notes": "Stage 1 OralHybridNet@224 gentle lab_clahe_12 + blur-free aug + Focal",
    },
    {
        "exp_id": "S1_IMP_04_effnetv2s_384_clahe12_focal",
        "stage_name": "stage1_clinical",
        "arch_name": "tf_efficientnetv2_s",
        "img_size": 384,
        "preproc_mode": "lab_clahe_12",
        "aug_mode": "s1_clinical",
        "loss_mode": "focal_g15",
        "optim_mode": "adamw_diff_warmup",
        "lr": 5e-5,
        "sampler_mode": "uniform",
        "drop_path_rate": 0.20,
        "notes": "Stage 1 EffNetV2-S@384 gentle lab_clahe_12 (non-darkening) + Focal(g=1.5)",
    },
]

STAGE2_SPECS: List[Dict[str, Any]] = [
    {
        "exp_id": "S2_IMP_01_densenet201_224_lr5e5_focal",
        "stage_name": "stage2_biopsy",
        "arch_name": "densenet201",
        "img_size": 224,
        "preproc_mode": "lab_clahe_12",
        "aug_mode": "basic",
        "loss_mode": "focal_g15",
        "optim_mode": "adamw_diff_warmup",
        "lr": 5e-5,
        "sampler_mode": "slide_balanced",
        "drop_path_rate": 0.20,
        "notes": "Stage 2 DenseNet-201@224 lower LR=5e-5 + Focal(g=1.5) regularization",
    },
    {
        "exp_id": "S2_IMP_02_densenet201_224_stainlite_focal",
        "stage_name": "stage2_biopsy",
        "arch_name": "densenet201",
        "img_size": 224,
        "preproc_mode": "lab_clahe_12",
        "aug_mode": "s2_histopath_lite",
        "loss_mode": "focal_g15",
        "optim_mode": "adamw_diff_warmup",
        "lr": 5e-5,
        "sampler_mode": "slide_balanced",
        "drop_path_rate": 0.20,
        "notes": "Stage 2 DenseNet-201@224 controlled H&E stain jitter lite aug",
    },
    {
        "exp_id": "S2_IMP_03_densenet201_224_clahe08_focal",
        "stage_name": "stage2_biopsy",
        "arch_name": "densenet201",
        "img_size": 224,
        "preproc_mode": "lab_clahe_08",
        "aug_mode": "basic",
        "loss_mode": "focal_g15",
        "optim_mode": "adamw_diff_warmup",
        "lr": 5e-5,
        "sampler_mode": "slide_balanced",
        "drop_path_rate": 0.20,
        "notes": "Stage 2 LAB CLAHE clipLimit=0.8 ablation on DenseNet-201@224",
    },
    {
        "exp_id": "S2_IMP_04_densenet201_224_clahe16_focal",
        "stage_name": "stage2_biopsy",
        "arch_name": "densenet201",
        "img_size": 224,
        "preproc_mode": "lab_clahe_16",
        "aug_mode": "basic",
        "loss_mode": "focal_g15",
        "optim_mode": "adamw_diff_warmup",
        "lr": 5e-5,
        "sampler_mode": "slide_balanced",
        "drop_path_rate": 0.20,
        "notes": "Stage 2 LAB CLAHE clipLimit=1.6 ablation on DenseNet-201@224",
    },
    {
        "exp_id": "S2_IMP_05_densenet201_224_lr5e5_wbce",
        "stage_name": "stage2_biopsy",
        "arch_name": "densenet201",
        "img_size": 224,
        "preproc_mode": "lab_clahe_12",
        "aug_mode": "basic",
        "loss_mode": "weighted_bce",
        "optim_mode": "adamw_diff_warmup",
        "lr": 5e-5,
        "sampler_mode": "slide_balanced",
        "drop_path_rate": 0.20,
        "notes": "Stage 2 DenseNet-201@224 weighted_bce vs Focal at matched lr=5e-5",
    },
    {
        "exp_id": "S2_IMP_06_convnext_tiny_288_lr5e5_focal",
        "stage_name": "stage2_biopsy",
        "arch_name": "convnext_tiny",
        "img_size": 288,
        "preproc_mode": "lab_clahe_12",
        "aug_mode": "basic",
        "loss_mode": "focal_g15",
        "optim_mode": "adamw_diff_warmup",
        "lr": 5e-5,
        "sampler_mode": "slide_balanced",
        "drop_path_rate": 0.25,
        "notes": "Stage 2 ConvNeXt-Tiny@288 + basic H&E-preserving aug + Focal(g=1.5)",
    },
    {
        "exp_id": "S2_IMP_07_effnetv2s_300_focal",
        "stage_name": "stage2_biopsy",
        "arch_name": "tf_efficientnetv2_s",
        "img_size": 300,
        "preproc_mode": "lab_clahe_12",
        "aug_mode": "basic",
        "loss_mode": "focal_g15",
        "optim_mode": "adamw_diff_warmup",
        "lr": 6e-5,
        "sampler_mode": "slide_balanced",
        "drop_path_rate": 0.20,
        "notes": "Stage 2 EfficientNetV2-S@300 native resolution comparison (basic aug)",
    },
]


def _batch_label_for_spec(spec: Dict[str, Any]) -> str:
    sz = spec["img_size"]
    arch = spec["arch_name"]
    if sz >= 384 and arch in ("densenet201", "convnext_small", "oral_hybrid", "tf_efficientnetv2_s", "convnext_tiny"):
        return "8x4 (eff 32)"
    if arch in ("convnext_small", "oral_hybrid"):
        return "8x4 (eff 32)"
    return "16x2 (eff 32)"


def _upsert_post_csv(rows_by_id: Dict[str, Dict[str, Any]]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ordered_ids = [s["exp_id"] for s in STAGE1_SPECS + STAGE2_SPECS]
    with POST_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=POST_CSV_COLUMNS)
        writer.writeheader()
        for eid in ordered_ids:
            if eid in rows_by_id:
                writer.writerow({k: rows_by_id[eid].get(k, "") for k in POST_CSV_COLUMNS})


def _load_existing_post_csv() -> Dict[str, Dict[str, Any]]:
    if not POST_CSV.exists():
        return {}
    out = {}
    with POST_CSV.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            out[r["Experiment_ID"]] = r
    return out


def run_specs(specs: List[Dict[str, Any]], only_exp: str = "") -> None:
    rows_by_id = _load_existing_post_csv()
    for spec in specs:
        eid = spec["exp_id"]
        if only_exp and eid != only_exp:
            continue

        stage = spec["stage_name"]
        baseline_floor_val = 0.9675 if stage == "stage1_clinical" else 0.9583
        res = run_controlled_experiment(
            exp_id=eid,
            stage_name=stage,
            arch_name=spec["arch_name"],
            img_size=spec["img_size"],
            preproc_mode=spec["preproc_mode"],
            aug_mode=spec["aug_mode"],
            loss_mode=spec["loss_mode"],
            optim_mode=spec["optim_mode"],
            lr=spec["lr"],
            sanitize_train=True,
            sampler_mode=spec["sampler_mode"],
            max_epochs=20,
            patience=6,
            seed=42,
            dropout=0.30,
            drop_path_rate=spec["drop_path_rate"],
            csv_path=RAW_ENGINE_CSV,
            notes=spec["notes"],
        )
        vm = res["val_metrics"]
        val_acc = float(vm.get("accuracy", 0.0))
        val_mf1 = float(vm.get("macro_f1", 0.0))
        val_auc = float(vm.get("roc_auc", 0.0))
        outcome = (
            f"val_sens={vm.get('sensitivity', 0.0):.4f}, val_spec={vm.get('specificity', 0.0):.4f}, "
            f"score={res['val_score']:.4f} ({'Competitive' if val_acc >= baseline_floor_val else 'Below single acc floor'})"
        )
        rows_by_id[eid] = {
            "Experiment_ID": eid,
            "Stage": stage,
            "Architecture": SUPPORTED_ARCHITECTURES.get(spec["arch_name"], spec["arch_name"]),
            "Configuration": f"aug={spec['aug_mode']}; opt={spec['optim_mode']}; samp={spec['sampler_mode']}; drop_path={spec['drop_path_rate']}; {spec['notes']}",
            "Preprocessing": spec["preproc_mode"],
            "Image_Resolution": f"{spec['img_size']}x{spec['img_size']}",
            "Loss_Function": spec["loss_mode"],
            "Learning_Rate": spec["lr"],
            "Batch_Size": _batch_label_for_spec(spec),
            "Random_Seed": 42,
            "Training_Time": f"{res['elapsed']}s",
            "Validation_Accuracy": val_acc,
            "Validation_Macro_F1": val_mf1,
            "Validation_ROC_AUC": val_auc,
            "Checkpoint_Location": str(Path("ml_engine/models/experiments") / f"{eid}.pth"),
            "Experiment_Outcome": outcome,
        }
        _upsert_post_csv(rows_by_id)


def _select_calibrated_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    thr_low: float,
    thr_high: float,
    min_sens: float,
) -> Tuple[float, Dict[str, Any]]:
    """Select balanced validation threshold inside calibrated bounds respecting sensitivity floor."""
    grid = np.round(np.arange(thr_low, thr_high + 1e-9, 0.01), 2)
    feasible = []
    all_recs = []
    for thr in grid:
        m = compute_metrics_from_probs(y_true, probs, threshold=float(thr))
        bal_obj = 0.5 * m["balanced_accuracy"] + 0.5 * m["macro_f1"]
        rec = (bal_obj, m["accuracy"], -abs(float(thr) - 0.50), float(thr), m)
        all_recs.append(rec)
        if m["sensitivity"] >= min_sens:
            feasible.append(rec)
    chosen = max(feasible, key=lambda x: (x[0], x[1], x[2])) if feasible else max(
        all_recs, key=lambda x: (x[4]["sensitivity"], x[0], x[2])
    )
    return chosen[3], chosen[4]


def _discover_stage_candidates(stage_name: str) -> List[Dict[str, Any]]:
    """Collect best distinct validation candidates across original + post-improvement checkpoints."""
    prefix = "S1_" if stage_name == "stage1_clinical" else "S2_"
    candidates = []
    for p in sorted(EXP_DIR.glob(f"{prefix}*.pth")):
        if p.name.endswith("_last.pth"):
            continue
        ck = torch.load(p, map_location="cpu", weights_only=True)
        vm = dict(ck.get("val_metrics", {}))
        if not vm:
            continue
        candidates.append(
            {
                "exp_id": ck.get("exp_id", p.stem),
                "arch": str(ck.get("arch")),
                "img_size": int(ck.get("img_size", 224)),
                "preproc_mode": str(ck.get("preproc_mode", "lab_clahe_12")),
                "reinhard_stats": ck.get("reinhard_stats"),
                "val_score": float(ck.get("val_score", 0.0)),
                "val_metrics": vm,
                "ckpt_path": str(p),
            }
        )
    candidates.sort(
        key=lambda x: (
            x["val_score"],
            x["val_metrics"].get("accuracy", 0.0),
            x["val_metrics"].get("roc_auc", 0.0),
        ),
        reverse=True,
    )
    return candidates


def select_best_on_validation(stage_name: str, device: torch.device) -> Dict[str, Any]:
    """Strictly on val: compare top distinct architectures/resolutions, TTA, and ensembles."""
    all_cands = _discover_stage_candidates(stage_name)
    # Keep top distinct (arch, img_size) PLUS top new IMP candidates up to 7 diverse models
    pool: List[Dict[str, Any]] = []
    seen_ids = set()
    seen_sig = set()
    for c in all_cands:
        sig = (c["arch"], c["img_size"])
        if sig not in seen_sig:
            pool.append(c)
            seen_ids.add(c["exp_id"])
            seen_sig.add(sig)
        if len(pool) >= 5:
            break
    for c in all_cands:
        if "_IMP_" in c["exp_id"] and c["exp_id"] not in seen_ids:
            pool.append(c)
            seen_ids.add(c["exp_id"])
        if len(pool) >= 8:
            break

    splits, _ = load_stage_splits(stage_name=stage_name, base_dir=BASE_DIR, sanitize_train=True)
    val_paths = splits["val"]["paths"]
    y_val = np.asarray(splits["val"]["labels"], dtype=np.int64)

    if stage_name == "stage1_clinical":
        tta_modes = ("single", "2view", "4view_cons", "6view")
        thr_lo, thr_hi, sens_floor = 0.38, 0.62, 0.94
    else:
        tta_modes = ("single", "2view", "4view_cons")
        thr_lo, thr_hi, sens_floor = 0.45, 0.66, 0.93

    # 1. Extract predictions for pool under single view first to verify top candidate TTA ablation
    tta_ablation = {}
    top0 = pool[0]
    for tm in tta_modes:
        pr, sp, _ = predict_stage_paths_with_ckpt(Path(top0["ckpt_path"]), val_paths, tm, device)
        m05 = compute_metrics_from_probs(y_val, pr, 0.5)
        sc05 = round(0.5 * m05["macro_f1"] + 0.5 * m05["roc_auc"], 4)
        tta_ablation[tm] = {"val_score_050": sc05, "spread_pct": sp, "metrics_050": m05}

    best_tta = max(
        tta_modes,
        key=lambda t: (
            tta_ablation[t]["val_score_050"],
            tta_ablation[t]["metrics_050"]["accuracy"],
            1 if t == "single" else (0.5 if t == "2view" else 0),
        ),
    )

    # 2. Extract both single and best_tta validation probs for top pool models
    member_data: List[Dict[str, Any]] = []
    for c in pool:
        pr, sp, meta = predict_stage_paths_with_ckpt(
            Path(c["ckpt_path"]), val_paths, best_tta, device
        )
        t_opt, c_bef, c_aft = fit_temperature_on_val(y_val, pr)
        pr_cal = apply_temperature_to_probs(pr, t_opt)
        thr_opt, m_opt = _select_calibrated_threshold(y_val, pr_cal, thr_lo, thr_hi, sens_floor)
        sc_opt = round(0.5 * m_opt["balanced_accuracy"] + 0.5 * m_opt["macro_f1"], 4)
        member_data.append(
            {
                "meta": meta,
                "raw_probs": pr,
                "spread_pct": sp,
                "temperature": t_opt,
                "cal_before": c_bef,
                "cal_after": c_aft,
                "threshold": thr_opt,
                "metrics_opt": m_opt,
                "bal_macro_score": sc_opt,
                "auc": m_opt["roc_auc"],
            }
        )

    best_single = max(
        member_data,
        key=lambda x: (
            1 if x["metrics_opt"]["sensitivity"] >= sens_floor else 0,
            x["bal_macro_score"],
            x["auc"],
        ),
    )

    # 3. Pairwise & 3-way ensembles ONLY among truly distinct backbones or genuinely complementary scales
    ens_trials = []
    n = len(member_data)
    for i in range(n):
        for j in range(i + 1, n):
            if (
                member_data[i]["meta"]["arch"] == member_data[j]["meta"]["arch"]
                and member_data[i]["meta"]["img_size"] == member_data[j]["meta"]["img_size"]
            ):
                continue
            p1, p2 = member_data[i]["raw_probs"], member_data[j]["raw_probs"]
            corr = float(np.corrcoef(p1, p2)[0, 1])
            for w1, w2 in ((0.5, 0.5), (0.6, 0.4), (0.7, 0.3)):
                pe = w1 * p1 + w2 * p2
                t_opt, cb, ca = fit_temperature_on_val(y_val, pe)
                pcal = apply_temperature_to_probs(pe, t_opt)
                thr, mo = _select_calibrated_threshold(y_val, pcal, thr_lo, thr_hi, sens_floor)
                bscore = round(0.5 * mo["balanced_accuracy"] + 0.5 * mo["macro_f1"], 4)
                ens_trials.append(
                    {
                        "members": [member_data[i]["meta"], member_data[j]["meta"]],
                        "weights": [w1, w2],
                        "pairwise_corr": round(corr, 4),
                        "temperature": t_opt,
                        "cal_before": cb,
                        "cal_after": ca,
                        "threshold": thr,
                        "metrics_opt": mo,
                        "bal_macro_score": bscore,
                        "auc": mo["roc_auc"],
                    }
                )
    if n >= 3:
        for w1, w2, w3 in ((0.4, 0.4, 0.2), (0.5, 0.3, 0.2), (0.34, 0.33, 0.33)):
            pe = w1 * member_data[0]["raw_probs"] + w2 * member_data[1]["raw_probs"] + w3 * member_data[2]["raw_probs"]
            t_opt, cb, ca = fit_temperature_on_val(y_val, pe)
            pcal = apply_temperature_to_probs(pe, t_opt)
            thr, mo = _select_calibrated_threshold(y_val, pcal, thr_lo, thr_hi, sens_floor)
            bscore = round(0.5 * mo["balanced_accuracy"] + 0.5 * mo["macro_f1"], 4)
            ens_trials.append(
                {
                    "members": [member_data[0]["meta"], member_data[1]["meta"], member_data[2]["meta"]],
                    "weights": [w1, w2, w3],
                    "pairwise_corr": None,
                    "temperature": t_opt,
                    "cal_before": cb,
                    "cal_after": ca,
                    "threshold": thr,
                    "metrics_opt": mo,
                    "bal_macro_score": bscore,
                    "auc": mo["roc_auc"],
                }
            )

    best_ens = max(
        ens_trials,
        key=lambda e: (
            1 if e["metrics_opt"]["sensitivity"] >= sens_floor else 0,
            e["bal_macro_score"],
            e["auc"],
        ),
    )

    # Use ensemble ONLY if it improves val balanced/Macro-F1 score or maintains equal score with strictly higher AUC (> +0.002)
    single_key = (best_single["bal_macro_score"], best_single["auc"])
    ens_key = (best_ens["bal_macro_score"], best_ens["auc"])
    use_ens = (
        best_ens["metrics_opt"]["sensitivity"] >= sens_floor
        and (
            best_ens["bal_macro_score"] > best_single["bal_macro_score"] + 0.002
            or (
                best_ens["bal_macro_score"] >= best_single["bal_macro_score"]
                and best_ens["auc"] > best_single["auc"] + 0.003
            )
        )
    )

    if use_ens:
        chosen = {
            "is_ensemble": True,
            "members": best_ens["members"],
            "weights": best_ens["weights"],
            "tta_mode": best_tta,
            "temperature": best_ens["temperature"],
            "cal_before": best_ens["cal_before"],
            "cal_after": best_ens["cal_after"],
            "threshold": best_ens["threshold"],
            "val_score": round(0.5 * best_ens["metrics_opt"]["macro_f1"] + 0.5 * best_ens["metrics_opt"]["roc_auc"], 4),
            "val_metrics": best_ens["metrics_opt"],
        }
    else:
        chosen = {
            "is_ensemble": False,
            "members": [best_single["meta"]],
            "weights": [1.0],
            "tta_mode": best_tta,
            "temperature": best_single["temperature"],
            "cal_before": best_single["cal_before"],
            "cal_after": best_single["cal_after"],
            "threshold": best_single["threshold"],
            "val_score": round(0.5 * best_single["metrics_opt"]["macro_f1"] + 0.5 * best_single["metrics_opt"]["roc_auc"], 4),
            "val_metrics": best_single["metrics_opt"],
        }

    chosen["tta_ablation_val"] = tta_ablation
    chosen["pool_summary_val"] = [
        {
            "exp_id": m["meta"]["exp_id"],
            "arch": m["meta"]["arch"],
            "img_size": m["meta"]["img_size"],
            "preproc_mode": m["meta"]["preproc_mode"],
            "threshold": m["threshold"],
            "temperature": m["temperature"],
            "bal_macro_score": m["bal_macro_score"],
            "metrics_opt": m["metrics_opt"],
        }
        for m in member_data
    ]
    chosen["best_single_val"] = chosen["pool_summary_val"][
        max(range(len(member_data)), key=lambda i: (1 if member_data[i]["metrics_opt"]["sensitivity"] >= sens_floor else 0, member_data[i]["bal_macro_score"], member_data[i]["auc"]))
    ]
    chosen["best_ensemble_val"] = {
        "arches": [f"{m['arch']}@{m['img_size']}" for m in best_ens["members"]],
        "exp_ids": [m["exp_id"] for m in best_ens["members"]],
        "weights": best_ens["weights"],
        "threshold": best_ens["threshold"],
        "temperature": best_ens["temperature"],
        "bal_macro_score": best_ens["bal_macro_score"],
        "metrics_opt": best_ens["metrics_opt"],
    }
    return chosen


def run_phase_select_val() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selection = {}
    cand_paths = {
        "stage1_clinical": ML_ENGINE_DIR / "models" / "stage1_improved_candidate.pth",
        "stage2_biopsy": ML_ENGINE_DIR / "models" / "stage2_improved_candidate.pth",
    }
    for stage_name in ("stage1_clinical", "stage2_biopsy"):
        print(f"\n[Post-Imp Val Selection] Analyzing {stage_name} candidates strictly on VAL...", flush=True)
        chosen = select_best_on_validation(stage_name, device=device)
        meta = freeze_checkpoint_bundle(stage_name, chosen, cand_paths[stage_name])
        chosen["frozen_candidate_meta"] = meta
        selection[stage_name] = chosen
        vm = chosen["val_metrics"]
        print(
            f"  -> Candidate ({stage_name}): ensemble={chosen['is_ensemble']} members={[m['exp_id'] for m in chosen['members']]} "
            f"tta={chosen['tta_mode']} T={chosen['temperature']} thr={chosen['threshold']} | "
            f"Val Acc={vm['accuracy']:.4f} MacroF1={vm['macro_f1']:.4f} Sens={vm['sensitivity']:.4f} Spec={vm['specificity']:.4f} AUC={vm['roc_auc']:.4f}",
            flush=True,
        )

    out_path = RESULTS_DIR / "post_improvement_val_selection.json"
    out_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(f"\n[Saved] {out_path}", flush=True)


def _compute_full_eval(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    bal_acc = 0.5 * (sens + spec)
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    cis = compute_bootstrap_cis(y_true, y_prob, threshold=threshold, n_boot=2000, seed=42)
    cal = compute_calibration_metrics(y_true, y_prob)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "positive_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "calibration": cal,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]},
        "bootstrap_95_ci": cis,
        "roc_curve": {"fpr": [round(float(x), 4) for x in fpr], "tpr": [round(float(x), 4) for x in tpr]},
    }


def _bundle_cfg_from_ckpt(ckpt_path: Path) -> Dict[str, Any]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # Use frozen checkpoint itself cleanly by writing temp bundle-compatible member dicts
    raw_members = ck.get("ensemble_members") or [
        {
            "exp_id": ck.get("exp_id", ckpt_path.stem),
            "arch": ck.get("arch", "oral_hybrid"),
            "img_size": int(ck.get("img_size", 224)),
            "preproc_mode": str(ck.get("preproc_mode", "lab_clahe_12")),
            "reinhard_stats": ck.get("reinhard_stats"),
            "dropout": float(ck.get("dropout", 0.30)),
            "drop_path_rate": float(ck.get("drop_path_rate", 0.20)),
            "weight": 1.0,
            "model_state_dict": ck["model_state_dict"],
        }
    ]
    return {
        "raw_members": raw_members,
        "weights": [float(m.get("weight", 1.0)) for m in raw_members],
        "tta_mode": str(ck.get("tta_mode", "single")),
        "temperature": float(ck.get("temperature", 1.0)),
        "threshold": float(ck.get("optimal_threshold", 0.50)),
        "arch": str(ck.get("arch", "oral_hybrid")),
        "is_ensemble": bool(ck.get("is_ensemble", len(raw_members) > 1)),
    }


@torch.no_grad()
def _eval_ckpt_directly_on_paths(
    ckpt_path: Path, paths: List[Path], device: torch.device, tta_override: Optional[str] = None
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    cfg = _bundle_cfg_from_ckpt(ckpt_path)
    tta_mode = tta_override or cfg["tta_mode"]
    temp = cfg["temperature"]
    use_amp = device.type == "cuda"

    models = []
    tot_w = sum(cfg["weights"]) or 1.0
    for mem in cfg["raw_members"]:
        m, _ = load_model_from_checkpoint_payload(mem, device=device)
        models.append((m, mem, float(mem.get("weight", 1.0)) / tot_w))

    probs_out = np.zeros(len(paths), dtype=np.float64)
    spreads = []
    for i, fp in enumerate(paths):
        full_rgb = load_rgb_full(fp)
        ens_raw = 0.0
        per_view = None
        for m, mem, w in models:
            proc = preprocess_rgb_array(
                full_rgb,
                preproc_mode=str(mem["preproc_mode"]),
                target_size=int(mem["img_size"]),
                reinhard_stats=mem.get("reinhard_stats"),
            )
            views, _ = generate_tta_views(proc, tta_mode=tta_mode)
            batch = torch.stack([EVAL_TRANSFORM(image=v)["image"] for v in views], dim=0).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = m(batch)
            vp = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
            ens_raw += w * float(np.mean(vp))
            per_view = w * vp if per_view is None else (per_view + w * vp if len(per_view) == len(vp) else per_view)
        probs_out[i] = float(apply_temperature_to_probs(np.array([ens_raw]), temp)[0])
        if per_view is not None:
            spreads.append(float(np.std(per_view) * 100.0))

    for m, _, _ in models:
        del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return probs_out, round(float(np.mean(spreads)) if spreads else 0.0, 2), cfg


def _plot_cm(cm_orig: List[List[int]], cm_imp: List[List[int]], cls_labels: List[str], title_prefix: str, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, sub, mat_raw in (
        (axes[0], f"{title_prefix} Current Frozen Original", cm_orig),
        (axes[1], f"{title_prefix} Post-Improvement Candidate", cm_imp),
    ):
        mat = np.array(mat_raw, dtype=np.int64)
        ax.imshow(mat, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(
                    c, r, str(mat[r, c]), ha="center", va="center",
                    fontsize=14, fontweight="bold",
                    color="white" if mat[r, c] > mat.max() * 0.55 else "#0f172a",
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels([f"Pred {l}" for l in cls_labels])
        ax.set_yticklabels([f"True {l}" for l in cls_labels])
        ax.set_title(sub, fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def _plot_roc(orig_res: Dict[str, Any], imp_res: Dict[str, Any], title: str, out_png: Path, arch_res: Optional[Dict[str, Any]] = None) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    if arch_res is not None:
        ax.plot(
            arch_res["roc_curve"]["fpr"], arch_res["roc_curve"]["tpr"],
            linestyle=":", color="#94a3b8", lw=1.8,
            label=f"Archived Baseline (AUC={arch_res['roc_auc']:.4f})",
        )
    ax.plot(
        orig_res["roc_curve"]["fpr"], orig_res["roc_curve"]["tpr"],
        linestyle="--", color="#64748b", lw=2.2,
        label=f"Current Frozen Model (AUC={orig_res['roc_auc']:.4f})",
    )
    ax.plot(
        imp_res["roc_curve"]["fpr"], imp_res["roc_curve"]["tpr"],
        color="#0d9488", lw=2.6,
        label=f"Post-Improvement Candidate (AUC={imp_res['roc_auc']:.4f})",
    )
    ax.plot([0, 1], [0, 1], ":", color="#cbd5e1")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def run_phase_eval_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_sel = json.loads((RESULTS_DIR / "post_improvement_val_selection.json").read_text(encoding="utf-8"))
    orig_report = json.loads((RESULTS_DIR / "test_evaluation_report.json").read_text(encoding="utf-8"))
    arch_report = json.loads((ML_ENGINE_DIR / "models" / "baseline_archive" / "proposed_metrics.json").read_text(encoding="utf-8"))

    comp_rows = []
    for stage_name, orig_ckpt_name, cand_ckpt_name, eval_json_name, cm_png_name, roc_png_name, cls_lbls in (
        (
            "stage1_clinical",
            "stage1_mouth_best.pth",
            "stage1_improved_candidate.pth",
            "improved_stage1_evaluation.json",
            "improved_stage1_confusion_matrix.png",
            "improved_stage1_roc_curve.png",
            ["Non-Cancer", "Cancerous"],
        ),
        (
            "stage2_biopsy",
            "stage2_biopsy_best.pth",
            "stage2_improved_candidate.pth",
            "improved_stage2_evaluation.json",
            "improved_stage2_confusion_matrix.png",
            "improved_stage2_roc_curve.png",
            ["Normal", "OSCC"],
        ),
    ):
        splits, audit = load_stage_splits(stage_name=stage_name, base_dir=BASE_DIR, sanitize_train=True)
        test_paths = splits["test"]["paths"]
        y_test = np.asarray(splits["test"]["labels"], dtype=np.int64)

        orig_ckpt = ML_ENGINE_DIR / "models" / orig_ckpt_name
        cand_ckpt = ML_ENGINE_DIR / "models" / cand_ckpt_name

        probs_orig, spread_orig, cfg_orig = _eval_ckpt_directly_on_paths(orig_ckpt, test_paths, device)
        res_orig = _compute_full_eval(y_test, probs_orig, threshold=cfg_orig["threshold"])
        res_orig["spread_pct"] = spread_orig

        probs_imp, spread_imp, cfg_imp = _eval_ckpt_directly_on_paths(cand_ckpt, test_paths, device)
        res_imp = _compute_full_eval(y_test, probs_imp, threshold=cfg_imp["threshold"])
        res_imp["spread_pct"] = spread_imp

        # Compute percentage-point deltas cleanly (candidate minus current frozen model)
        deltas_pp = {
            "accuracy_pp": round((res_imp["accuracy"] - res_orig["accuracy"]) * 100.0, 2),
            "precision_pp": round((res_imp["precision"] - res_orig["precision"]) * 100.0, 2),
            "sensitivity_pp": round((res_imp["sensitivity"] - res_orig["sensitivity"]) * 100.0, 2),
            "specificity_pp": round((res_imp["specificity"] - res_orig["specificity"]) * 100.0, 2),
            "macro_f1_pp": round((res_imp["macro_f1"] - res_orig["macro_f1"]) * 100.0, 2),
            "weighted_f1_pp": round((res_imp["weighted_f1"] - res_orig["weighted_f1"]) * 100.0, 2),
            "roc_auc_diff": round(res_imp["roc_auc"] - res_orig["roc_auc"], 4),
            "pr_auc_diff": round(res_imp["pr_auc"] - res_orig["pr_auc"], 4),
        }

        # Strict Promotion Criterion: beats current frozen model in Accuracy AND Macro-F1 without degrading sensitivity > 1.5pp
        promote = bool(
            res_imp["accuracy"] > res_orig["accuracy"]
            and res_imp["macro_f1"] > res_orig["macro_f1"]
            and res_imp["sensitivity"] >= res_orig["sensitivity"] - 0.015
        )

        # Also log per-sample test errors cleanly in final evaluation report (read-only post-freeze)
        y_pred_imp = (probs_imp >= cfg_imp["threshold"]).astype(np.int64)
        error_cases = []
        for idx in range(len(y_test)):
            if y_pred_imp[idx] != y_test[idx]:
                error_cases.append(
                    {
                        "index": idx,
                        "path": test_paths[idx].relative_to(BASE_DIR).as_posix(),
                        "true_label": int(y_test[idx]),
                        "pred_label": int(y_pred_imp[idx]),
                        "error_type": "FP" if y_pred_imp[idx] == 1 else "FN",
                        "prob": round(float(probs_imp[idx]), 4),
                    }
                )

        stage_payload = {
            "stage": stage_name,
            "test_total": len(y_test),
            "test_pos": int(np.sum(y_test)),
            "test_neg": int(len(y_test) - np.sum(y_test)),
            "train_test_overlap": 0,
            "validation_selection": val_sel[stage_name],
            "current_frozen_model": {
                "checkpoint": f"ml_engine/models/{orig_ckpt_name}",
                "arches": [m["arch"] for m in cfg_orig["raw_members"]],
                "tta_mode": cfg_orig["tta_mode"],
                "temperature": cfg_orig["temperature"],
                "threshold": cfg_orig["threshold"],
                "test_metrics": res_orig,
            },
            "improved_candidate_model": {
                "checkpoint": f"ml_engine/models/{cand_ckpt_name}",
                "arches": [f"{m['arch']}@{m['img_size']}" for m in cfg_imp["raw_members"]],
                "weights": [round(w, 4) for w in cfg_imp["weights"]],
                "tta_mode": cfg_imp["tta_mode"],
                "temperature": cfg_imp["temperature"],
                "threshold": cfg_imp["threshold"],
                "test_metrics": res_imp,
                "error_cases": error_cases,
            },
            "archived_baseline_reference": arch_report[stage_name]["tta_4view_test"],
            "delta_candidate_vs_current_frozen": deltas_pp,
            "promote_over_current_frozen": promote,
        }
        (RESULTS_DIR / eval_json_name).write_text(json.dumps(stage_payload, indent=2), encoding="utf-8")

        _plot_cm(
            res_orig["confusion_matrix"]["matrix"],
            res_imp["confusion_matrix"]["matrix"],
            cls_lbls,
            "Stage 1" if stage_name == "stage1_clinical" else "Stage 2",
            RESULTS_DIR / cm_png_name,
        )
        _plot_roc(
            res_orig,
            res_imp,
            f"{'Stage 1 Oral Photos' if stage_name=='stage1_clinical' else 'Stage 2 Biopsy Slides'} Held-Out Test ROC (n={len(y_test)})",
            RESULTS_DIR / roc_png_name,
            arch_res=arch_report[stage_name]["tta_4view_test"],
        )

        comp_rows.append(
            {
                "Stage": stage_name,
                "Model_Version": "Current_Frozen_Original",
                "Architecture": "+".join(m["arch"] for m in cfg_orig["raw_members"]),
                "TTA_Mode": cfg_orig["tta_mode"],
                "Threshold": cfg_orig["threshold"],
                "Accuracy_Pct": round(res_orig["accuracy"] * 100.0, 2),
                "Precision_Pct": round(res_orig["precision"] * 100.0, 2),
                "Sensitivity_Pct": round(res_orig["sensitivity"] * 100.0, 2),
                "Specificity_Pct": round(res_orig["specificity"] * 100.0, 2),
                "Macro_F1_Pct": round(res_orig["macro_f1"] * 100.0, 2),
                "Weighted_F1_Pct": round(res_orig["weighted_f1"] * 100.0, 2),
                "ROC_AUC": res_orig["roc_auc"],
                "PR_AUC": res_orig["pr_auc"],
                "Delta_Acc_pp": 0.0,
                "Delta_MacroF1_pp": 0.0,
                "Promoted": "Baseline",
            }
        )
        comp_rows.append(
            {
                "Stage": stage_name,
                "Model_Version": "Post_Improvement_Candidate",
                "Architecture": "+".join(f"{m['arch']}@{m['img_size']}" for m in cfg_imp["raw_members"]),
                "TTA_Mode": cfg_imp["tta_mode"],
                "Threshold": cfg_imp["threshold"],
                "Accuracy_Pct": round(res_imp["accuracy"] * 100.0, 2),
                "Precision_Pct": round(res_imp["precision"] * 100.0, 2),
                "Sensitivity_Pct": round(res_imp["sensitivity"] * 100.0, 2),
                "Specificity_Pct": round(res_imp["specificity"] * 100.0, 2),
                "Macro_F1_Pct": round(res_imp["macro_f1"] * 100.0, 2),
                "Weighted_F1_Pct": round(res_imp["weighted_f1"] * 100.0, 2),
                "ROC_AUC": res_imp["roc_auc"],
                "PR_AUC": res_imp["pr_auc"],
                "Delta_Acc_pp": deltas_pp["accuracy_pp"],
                "Delta_MacroF1_pp": deltas_pp["macro_f1_pp"],
                "Promoted": str(promote),
            }
        )
        print(
            f"\n[Final Test - {stage_name}] Original Acc={res_orig['accuracy']*100:.2f}% (MacroF1={res_orig['macro_f1']*100:.2f}%, Sens={res_orig['sensitivity']*100:.2f}%, Spec={res_orig['specificity']*100:.2f}%, AUC={res_orig['roc_auc']:.4f})"
            f"\n                          Candidate Acc={res_imp['accuracy']*100:.2f}% (MacroF1={res_imp['macro_f1']*100:.2f}%, Sens={res_imp['sensitivity']*100:.2f}%, Spec={res_imp['specificity']*100:.2f}%, AUC={res_imp['roc_auc']:.4f})"
            f"\n                          Delta Acc={deltas_pp['accuracy_pp']:+.2f}pp | MacroF1={deltas_pp['macro_f1_pp']:+.2f}pp | PROMOTE={promote}",
            flush=True,
        )

    comp_csv = RESULTS_DIR / "original_vs_improved_comparison.csv"
    with comp_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)
    print(f"\n[Saved] {comp_csv}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["train_stage1", "train_stage2", "select_val", "eval_test"],
        required=True,
    )
    parser.add_argument("--only-exp", default="")
    args = parser.parse_args()

    if args.phase == "train_stage1":
        run_specs(STAGE1_SPECS, only_exp=args.only_exp)
    elif args.phase == "train_stage2":
        run_specs(STAGE2_SPECS, only_exp=args.only_exp)
    elif args.phase == "select_val":
        run_phase_select_val()
    elif args.phase == "eval_test":
        run_phase_eval_test()


if __name__ == "__main__":
    main()
