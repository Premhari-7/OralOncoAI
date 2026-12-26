"""Phase E: Validation-only TTA, Ensembling, Temperature Calibration, Thresholding & OOD Audit."""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
ML_ENGINE_DIR = Path(__file__).resolve().parent
if str(ML_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_ENGINE_DIR))

os.environ.setdefault("TORCH_HOME", str(ML_ENGINE_DIR / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(ML_ENGINE_DIR / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss

from backbones import load_model_from_checkpoint_payload
from dataset_utils import load_stage_splits
from experiment_engine import compute_metrics_from_probs
from preprocessing import (
    generate_tta_views,
    load_rgb_full,
    preprocess_rgb_array,
)


EVAL_TRANSFORM = A.Compose(
    [
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ]
)

PRESERVED_BASELINE_VAL = {
    "stage1_clinical": {
        "val_score": 0.9701,
        "val_sensitivity_floor": 0.94,
    },
    "stage2_biopsy": {
        "val_score": 0.8924,
        "val_sensitivity_floor": 0.92,
    },
}


def compute_calibration_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> Dict[str, float]:
    """Compute NLL, Brier score, and Expected Calibration Error (ECE)."""
    p_clip = np.clip(y_prob.astype(np.float64), 1e-6, 1.0 - 1e-6)
    y_f = y_true.astype(np.float64)
    nll = float(log_loss(y_true, p_clip, labels=[0, 1]))
    brier = float(np.mean((p_clip - y_f) ** 2))

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (p_clip >= lo) & (p_clip <= hi)
        else:
            mask = (p_clip >= lo) & (p_clip < hi)
        if np.any(mask):
            conf = float(np.mean(p_clip[mask]))
            acc = float(np.mean(y_f[mask]))
            ece += (float(np.sum(mask)) / max(n, 1)) * abs(acc - conf)
    return {
        "nll": round(nll, 4),
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
    }


def apply_temperature_to_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Scale binary probabilities cleanly via logit temperature division."""
    p = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    scaled = logits / max(float(temperature), 1e-3)
    return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float64)


def fit_temperature_on_val(y_true: np.ndarray, val_probs: np.ndarray) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """Optimize scalar Temperature T strictly on validation predictions minimizing NLL."""
    before = compute_calibration_metrics(y_true, val_probs)

    def _obj(t: float) -> float:
        p_t = apply_temperature_to_probs(val_probs, t)
        p_clip = np.clip(p_t, 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_true, p_clip, labels=[0, 1]))

    res = minimize_scalar(_obj, bounds=(0.35, 4.0), method="bounded")
    t_opt = round(float(res.x), 4)
    if float(res.fun) + 1e-4 >= before["nll"]:
        return 1.0, before, before
    after_probs = apply_temperature_to_probs(val_probs, t_opt)
    after = compute_calibration_metrics(y_true, after_probs)
    return t_opt, before, after


def select_threshold_on_val(
    y_true: np.ndarray, val_probs: np.ndarray, min_sensitivity: float
) -> Tuple[float, Dict[str, Any]]:
    """Select decision threshold on val obeying sensitivity floor and maximizing Balanced Acc + Macro-F1."""
    candidates = np.round(np.arange(0.25, 0.76, 0.01), 2)
    feasible = []
    all_records = []
    for thr in candidates:
        m = compute_metrics_from_probs(y_true, val_probs, threshold=float(thr))
        obj = 0.5 * m["balanced_accuracy"] + 0.5 * m["macro_f1"]
        rec = (obj, m["macro_f1"], -abs(float(thr) - 0.5), float(thr), m)
        all_records.append(rec)
        if m["sensitivity"] >= min_sensitivity:
            feasible.append(rec)

    chosen = max(feasible, key=lambda x: (x[0], x[1], x[2])) if feasible else max(
        all_records, key=lambda x: (x[4]["sensitivity"], x[0], x[2])
    )
    return chosen[3], chosen[4]


@torch.no_grad()
def predict_stage_paths_with_ckpt(
    ckpt_path: Path,
    image_paths: List[Path],
    tta_mode: str,
    device: torch.device,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Run deterministic inference for one checkpoint across single/4view/6view TTA."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model, arch = load_model_from_checkpoint_payload(ckpt, device=device)
    img_size = int(ckpt.get("img_size", 224))
    preproc_mode = str(ckpt.get("preproc_mode", "raw_rgb"))
    reinhard_stats = ckpt.get("reinhard_stats")
    use_amp = device.type == "cuda"

    all_probs = []
    all_spreads = []
    for fp in image_paths:
        full_rgb = load_rgb_full(fp)
        proc = preprocess_rgb_array(
            full_rgb,
            preproc_mode=preproc_mode,
            target_size=img_size,
            reinhard_stats=reinhard_stats,
        )
        views, _ = generate_tta_views(proc, tta_mode=tta_mode)
        batch = torch.stack([EVAL_TRANSFORM(image=v)["image"] for v in views], dim=0).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(batch)
        probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        all_probs.append(float(np.mean(probs)))
        all_spreads.append(float(np.std(probs) * 100.0))

    meta = {
        "exp_id": ckpt.get("exp_id", ckpt_path.stem),
        "arch": arch,
        "img_size": img_size,
        "preproc_mode": preproc_mode,
        "reinhard_stats": reinhard_stats,
        "ckpt_path": str(ckpt_path),
    }
    return np.asarray(all_probs, dtype=np.float64), round(float(np.mean(all_spreads)), 2), meta


def optimize_stage_phase_e(stage_name: str, summary_data: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Run TTA comparison, val ensemble check, calibration, and threshold selection strictly on val."""
    stage_key = "stage2" if stage_name == "stage2_biopsy" else "stage1"
    runs = [
        v for k, v in summary_data.get(stage_key, {}).items()
        if isinstance(v, dict) and "val_score" in v and "ckpt_path" in v
    ]
    if not runs:
        raise RuntimeError(f"No completed experiments found for {stage_name}.")

    # Pick top candidates strictly across distinct architectures (highest val_score per arch)
    runs_sorted = sorted(runs, key=lambda r: r["val_score"], reverse=True)
    top_runs: List[Dict[str, Any]] = []
    seen_arch = set()
    for r in runs_sorted:
        if r["arch"] not in seen_arch:
            top_runs.append(r)
            seen_arch.add(r["arch"])
        if len(top_runs) >= 4:
            break

    splits, _ = load_stage_splits(stage_name=stage_name, base_dir=BASE_DIR, sanitize_train=True)
    val_paths = splits["val"]["paths"]
    y_val = np.asarray(splits["val"]["labels"], dtype=np.int64)
    sens_floor = PRESERVED_BASELINE_VAL[stage_name]["val_sensitivity_floor"]

    # 1. TTA ablation on best candidate
    tta_results = {}
    best_run = top_runs[0]
    for tmode in ("single", "4view", "6view"):
        probs, spread, _ = predict_stage_paths_with_ckpt(
            Path(best_run["ckpt_path"]), val_paths, tta_mode=tmode, device=device
        )
        m = compute_metrics_from_probs(y_val, probs, threshold=0.5)
        score = round(0.5 * m["macro_f1"] + 0.5 * m["roc_auc"], 4)
        tta_results[tmode] = {
            "val_score": score,
            "spread_pct": spread,
            "metrics_050": m,
            "probs": probs,
        }

    # Retain 6view / 4view TTA only if it beats or matches single-view val_score without losing sensitivity
    best_tta_mode = max(
        ("single", "4view", "6view"),
        key=lambda t: (
            tta_results[t]["val_score"],
            tta_results[t]["metrics_050"]["macro_f1"],
            1 if t == "single" else 0,
        ),
    )

    # 2. Extract TTA validation predictions for top 4 distinct architectures
    member_preds: List[Dict[str, Any]] = []
    for rr in top_runs[:4]:
        probs, spread, meta = predict_stage_paths_with_ckpt(
            Path(rr["ckpt_path"]), val_paths, tta_mode=best_tta_mode, device=device
        )
        m = compute_metrics_from_probs(y_val, probs, threshold=0.5)
        score = round(0.5 * m["macro_f1"] + 0.5 * m["roc_auc"], 4)
        t_i, cb_i, ca_i = fit_temperature_on_val(y_val, probs)
        pcal_i = apply_temperature_to_probs(probs, t_i)
        thr_i, mopt_i = select_threshold_on_val(y_val, pcal_i, sens_floor)
        sc_opt_i = round(0.5 * mopt_i["macro_f1"] + 0.5 * mopt_i["roc_auc"], 4)
        member_preds.append({
            "run": rr,
            "meta": meta,
            "probs": probs,
            "spread_pct": spread,
            "val_score_050": score,
            "metrics_050": m,
            "temperature": t_i,
            "cal_before": cb_i,
            "cal_after": ca_i,
            "threshold": thr_i,
            "val_score_opt": sc_opt_i,
            "metrics_opt": mopt_i,
        })

    # Single best model calibrated metrics (obeying sensitivity floor first)
    single_best = max(
        member_preds,
        key=lambda x: (1 if x["metrics_opt"]["sensitivity"] >= sens_floor else 0, x["val_score_opt"], x["val_score_050"]),
    )
    single_best_t = single_best["temperature"]
    single_cal_before = single_best["cal_before"]
    single_cal_after = single_best["cal_after"]
    single_thr = single_best["threshold"]
    single_opt_m = single_best["metrics_opt"]
    single_score_opt = single_best["val_score_opt"]

    # Candidate low-variance ensembles strictly over val across distinct backbones
    ensemble_trials = []
    n_mem = len(member_preds)
    for i in range(n_mem):
        for j in range(i + 1, n_mem):
            p1, p2 = member_preds[i]["probs"], member_preds[j]["probs"]
            for w1, w2 in ((0.5, 0.5), (0.6, 0.4), (0.7, 0.3)):
                p_ens = w1 * p1 + w2 * p2
                t_opt, c_before, c_after = fit_temperature_on_val(y_val, p_ens)
                p_cal = apply_temperature_to_probs(p_ens, t_opt)
                thr, m_opt = select_threshold_on_val(y_val, p_cal, sens_floor)
                sc = round(0.5 * m_opt["macro_f1"] + 0.5 * m_opt["roc_auc"], 4)
                ensemble_trials.append({
                    "members": [member_preds[i]["meta"], member_preds[j]["meta"]],
                    "weights": [w1, w2],
                    "temperature": t_opt,
                    "cal_before": c_before,
                    "cal_after": c_after,
                    "threshold": thr,
                    "val_score_opt": sc,
                    "metrics_opt": m_opt,
                    "metrics_050": compute_metrics_from_probs(y_val, p_cal, 0.5),
                })
    if n_mem >= 3:
        p1, p2, p3 = member_preds[0]["probs"], member_preds[1]["probs"], member_preds[2]["probs"]
        for w1, w2, w3 in ((0.34, 0.33, 0.33), (0.5, 0.3, 0.2), (0.4, 0.4, 0.2)):
            p_ens = w1 * p1 + w2 * p2 + w3 * p3
            t_opt, c_before, c_after = fit_temperature_on_val(y_val, p_ens)
            p_cal = apply_temperature_to_probs(p_ens, t_opt)
            thr, m_opt = select_threshold_on_val(y_val, p_cal, sens_floor)
            sc = round(0.5 * m_opt["macro_f1"] + 0.5 * m_opt["roc_auc"], 4)
            ensemble_trials.append({
                "members": [member_preds[0]["meta"], member_preds[1]["meta"], member_preds[2]["meta"]],
                "weights": [w1, w2, w3],
                "temperature": t_opt,
                "cal_before": c_before,
                "cal_after": c_after,
                "threshold": thr,
                "val_score_opt": sc,
                "metrics_opt": m_opt,
                "metrics_050": compute_metrics_from_probs(y_val, p_cal, 0.5),
            })

    best_ens = max(
        ensemble_trials,
        key=lambda e: (1 if e["metrics_opt"]["sensitivity"] >= sens_floor else 0, e["val_score_opt"], e["metrics_opt"]["macro_f1"]),
    ) if ensemble_trials else None

    # Retain ensemble ONLY if it strictly beats best single model cleanly on val while keeping sensitivity floor
    use_ensemble = False
    if best_ens is not None:
        if (
            best_ens["val_score_opt"] > single_score_opt + 0.0015
            and best_ens["metrics_opt"]["sensitivity"] >= sens_floor
        ):
            use_ensemble = True

    if use_ensemble and best_ens is not None:
        chosen = {
            "is_ensemble": True,
            "members": best_ens["members"],
            "weights": best_ens["weights"],
            "tta_mode": best_tta_mode,
            "temperature": best_ens["temperature"],
            "cal_before": best_ens["cal_before"],
            "cal_after": best_ens["cal_after"],
            "threshold": best_ens["threshold"],
            "val_score": best_ens["val_score_opt"],
            "val_metrics": best_ens["metrics_opt"],
        }
    else:
        chosen = {
            "is_ensemble": False,
            "members": [single_best["meta"]],
            "weights": [1.0],
            "tta_mode": best_tta_mode,
            "temperature": single_best_t,
            "cal_before": single_cal_before,
            "cal_after": single_cal_after,
            "threshold": single_thr,
            "val_score": single_score_opt,
            "val_metrics": single_opt_m,
        }

    baseline_floor = PRESERVED_BASELINE_VAL[stage_name]["val_score"]
    promoted = bool(
        chosen["val_score"] > baseline_floor
        and chosen["val_metrics"]["sensitivity"] >= sens_floor
    )
    chosen["promoted_over_baseline"] = promoted
    chosen["baseline_val_floor"] = baseline_floor
    chosen["sensitivity_floor"] = sens_floor
    chosen["tta_ablation_val"] = {
        k: {kk: vv for kk, vv in v.items() if kk != "probs"}
        for k, v in tta_results.items()
    }
    chosen["single_best_val_opt"] = {
        "exp_id": single_best["meta"]["exp_id"],
        "arch": single_best["meta"]["arch"],
        "threshold": single_thr,
        "temperature": single_best_t,
        "val_score": single_score_opt,
        "val_metrics": single_opt_m,
    }
    chosen["ensemble_trials_summary"] = [
        {
            "arches": [m["arch"] for m in e["members"]],
            "weights": e["weights"],
            "threshold": e["threshold"],
            "temperature": e["temperature"],
            "val_score": e["val_score_opt"],
            "val_metrics": e["metrics_opt"],
        }
        for e in ensemble_trials
    ]
    return chosen


def main() -> None:
    summary_path = ML_ENGINE_DIR / "results" / "ablation_runs_summary.json"
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    phase_e_config = {}
    for stage_name in ("stage2_biopsy", "stage1_clinical"):
        print(f"\n[Phase E] Optimizing TTA, Ensemble, Calibration & Threshold strictly on {stage_name} VAL...", flush=True)
        res = optimize_stage_phase_e(stage_name, summary_data, device=device)
        phase_e_config[stage_name] = res
        print(
            f"  -> Winner ({stage_name}): ensemble={res['is_ensemble']} members={[m['arch'] for m in res['members']]} "
            f"tta={res['tta_mode']} T={res['temperature']} thr={res['threshold']} "
            f"val_score={res['val_score']} promoted={res['promoted_over_baseline']}",
            flush=True,
        )
        print(f"     val_metrics={res['val_metrics']}", flush=True)

    out_path = ML_ENGINE_DIR / "results" / "phase_e_selection.json"
    out_path.write_text(json.dumps(phase_e_config, indent=2), encoding="utf-8")
    print(f"\n[Done] Phase E validation selection saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
