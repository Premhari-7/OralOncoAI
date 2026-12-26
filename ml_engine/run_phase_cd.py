"""Orchestrate controlled Phase C & Phase D ablation suites strictly on train/val."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

ML_ENGINE_DIR = Path(__file__).resolve().parent
if str(ML_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_ENGINE_DIR))

os.environ.setdefault("TORCH_HOME", str(ML_ENGINE_DIR / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(ML_ENGINE_DIR / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from experiment_engine import run_controlled_experiment


SUMMARY_JSON = ML_ENGINE_DIR / "results" / "ablation_runs_summary.json"


def _load_summary() -> Dict[str, Any]:
    if SUMMARY_JSON.exists():
        return json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    return {"stage2": {}, "stage1": {}}


def _save_summary(data: Dict[str, Any]) -> None:
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _select_best(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    return max(runs, key=lambda r: (r["val_score"], r["val_metrics"]["macro_f1"], r["val_metrics"]["roc_auc"]))


def run_stage2_r1_to_r2() -> None:
    summary = _load_summary()
    s2 = summary.setdefault("stage2", {})

    # ------------------------------------------------------------------
    # RANK 1: Stage 2 Train Sanitization & Full-Slide Balance Ablation
    # ------------------------------------------------------------------
    r1_runs = [
        run_controlled_experiment(
            exp_id="S2_R1_01_unsan_legacy",
            stage_name="stage2_biopsy",
            arch_name="efficientnet_b0",
            img_size=224,
            preproc_mode="legacy_macenko_clahe",
            aug_mode="basic",
            loss_mode="focal",
            optim_mode="adamw_uniform",
            lr=1e-4,
            sanitize_train=False,
            sampler_mode="uniform",
            notes="Rank 1 baseline: un-sanitized Stage 2 train + legacy Macenko/CLAHE",
        ),
        run_controlled_experiment(
            exp_id="S2_R1_02_san_legacy",
            stage_name="stage2_biopsy",
            arch_name="efficientnet_b0",
            img_size=224,
            preproc_mode="legacy_macenko_clahe",
            aug_mode="basic",
            loss_mode="focal",
            optim_mode="adamw_uniform",
            lr=1e-4,
            sanitize_train=True,
            sampler_mode="uniform",
            notes="Rank 1 variable: strict Stage 2 train sanitization (MD5+pHash cross-label & leak removal)",
        ),
        run_controlled_experiment(
            exp_id="S2_R1_03_san_slidebal",
            stage_name="stage2_biopsy",
            arch_name="efficientnet_b0",
            img_size=224,
            preproc_mode="legacy_macenko_clahe",
            aug_mode="basic",
            loss_mode="focal",
            optim_mode="adamw_uniform",
            lr=1e-4,
            sanitize_train=True,
            sampler_mode="slide_balanced",
            notes="Rank 1 variable: sanitized train + full-slide balanced WeightedRandomSampler",
        ),
    ]
    for r in r1_runs:
        s2[r["exp_id"]] = r
    r1_best = _select_best(r1_runs[1:])
    best_sampler = "slide_balanced" if "slidebal" in r1_best["exp_id"] else "uniform"
    print(f"\n[Rank 1 Winner] {r1_best['exp_id']} | val_score={r1_best['val_score']} -> sampler={best_sampler}", flush=True)
    _save_summary(summary)

    # ------------------------------------------------------------------
    # RANK 2: H&E Stain & Resampling Preprocessing Ablation
    # ------------------------------------------------------------------
    r2_configs = [
        ("S2_R2_01_raw_rgb", "raw_rgb", "Rank 2 preproc: INTER_AREA clean resize only (no Macenko/CLAHE)"),
        ("S2_R2_02_macenko_fixed", "macenko_fixed", "Rank 2 preproc: sign-canonicalized tissue-masked Macenko without CLAHE"),
        ("S2_R2_03_macenko_clahe12", "macenko_fixed_clahe12", "Rank 2 preproc: fixed Macenko + gentle CLAHE clipLimit=1.2"),
        ("S2_R2_04_lab_clahe12", "lab_clahe_12", "Rank 2 preproc: INTER_AREA + gentle LAB CLAHE clipLimit=1.2"),
        ("S2_R2_05_reinhard", "reinhard_norm", "Rank 2 preproc: tissue-masked Reinhard stain normalization (train fit)"),
        ("S2_R2_06_gamma_clahe12", "gamma_clahe_12", "Rank 2 preproc: gamma=1.05 + gentle CLAHE clipLimit=1.2"),
    ]
    r2_runs = []
    for eid, pmode, note in r2_configs:
        r = run_controlled_experiment(
            exp_id=eid,
            stage_name="stage2_biopsy",
            arch_name="efficientnet_b0",
            img_size=224,
            preproc_mode=pmode,
            aug_mode="basic",
            loss_mode="focal",
            optim_mode="adamw_uniform",
            lr=1e-4,
            sanitize_train=True,
            sampler_mode=best_sampler,
            notes=note,
        )
        r2_runs.append(r)
        s2[r["exp_id"]] = r
        _save_summary(summary)

    r2_best = _select_best(r2_runs + [r1_best])
    best_preproc = r2_best["preproc_mode"]
    s2["_best_r1_r2"] = {"sampler": best_sampler, "preproc": best_preproc, "exp_id": r2_best["exp_id"], "val_score": r2_best["val_score"]}
    _save_summary(summary)
    print(f"\n[Rank 2 Winner] {r2_best['exp_id']} | val_score={r2_best['val_score']} -> preproc={best_preproc}, sampler={best_sampler}", flush=True)


def run_stage2_r3(best_preproc: str, best_sampler: str, only_exp: str = "") -> None:
    summary = _load_summary()
    s2 = summary.setdefault("stage2", {})
    if "_best_r1_r2" in s2:
        best_preproc = s2["_best_r1_r2"]["preproc"]
        best_sampler = s2["_best_r1_r2"]["sampler"]

    # ------------------------------------------------------------------
    # RANK 3: Controlled 9-Architecture Benchmark (identical splits & preproc)
    # ------------------------------------------------------------------
    r3_specs = [
        ("S2_R3_01_efficientnet_b0", "efficientnet_b0", 224),
        ("S2_R3_02_densenet121", "densenet121", 224),
        ("S2_R3_03_densenet201", "densenet201", 224),
        ("S2_R3_04_effnetv2_s", "tf_efficientnetv2_s", 224),
        ("S2_R3_05_resnet50", "resnet50", 224),
        ("S2_R3_06_convnext_tiny", "convnext_tiny", 224),
        ("S2_R3_07_convnext_small", "convnext_small", 224),
        ("S2_R3_08_oral_hybrid", "oral_hybrid", 224),
        ("S2_R3_09_inception_v3", "inception_v3", 299),
    ]
    r3_runs = []
    for eid, arch, sz in r3_specs:
        if only_exp and eid != only_exp:
            if eid in s2:
                r3_runs.append(s2[eid])
            continue
        r = run_controlled_experiment(
            exp_id=eid,
            stage_name="stage2_biopsy",
            arch_name=arch,
            img_size=sz,
            preproc_mode=best_preproc,
            aug_mode="basic",
            loss_mode="focal",
            optim_mode="adamw_diff_warmup",
            lr=1e-4,
            sanitize_train=True,
            sampler_mode=best_sampler,
            notes=f"Rank 3 multi-arch comparison ({arch} @ {sz}x{sz}, adamw_diff_warmup)",
        )
        r3_runs.append(r)
        s2[r["exp_id"]] = r
        _save_summary(summary)

    r3_ranked = sorted(r3_runs, key=lambda x: x["val_score"], reverse=True)
    print("\n=== RANK 3 STAGE 2 ARCHITECTURE LEADERBOARD (VAL ONLY) ===", flush=True)
    for rank_i, rr in enumerate(r3_ranked, start=1):
        vm = rr["val_metrics"]
        print(
            f"  #{rank_i}: {rr['exp_id']} ({rr['arch']}) | Score={rr['val_score']:.4f} "
            f"Acc={vm['accuracy']:.4f} MacroF1={vm['macro_f1']:.4f} Sens={vm['sensitivity']:.4f} "
            f"Spec={vm['specificity']:.4f} AUC={vm['roc_auc']:.4f}",
            flush=True,
        )


def run_stage2_r4_to_r6(
    top_arches: List[str],
    best_preproc: str,
    best_sampler: str,
    only_exp: str = "",
) -> None:
    summary = _load_summary()
    s2 = summary.setdefault("stage2", {})

    # ------------------------------------------------------------------
    # RANK 4: Input Resolution Scaling (288 -> 320 -> 384) on Top 2 Archs
    # ------------------------------------------------------------------
    r4_runs = []
    for idx, arch in enumerate(top_arches[:2], start=1):
        if arch == "oral_hybrid":
            continue
        for res in (288, 320, 384):
            eid = f"S2_R4_{idx}_{arch}_{res}"
            if only_exp and eid != only_exp:
                if eid in s2:
                    r4_runs.append(s2[eid])
                continue
            r = run_controlled_experiment(
                exp_id=eid,
                stage_name="stage2_biopsy",
                arch_name=arch,
                img_size=res,
                preproc_mode=best_preproc,
                aug_mode="basic",
                loss_mode="focal",
                optim_mode="adamw_diff_warmup",
                lr=1e-4,
                sanitize_train=True,
                sampler_mode=best_sampler,
                notes=f"Rank 4 resolution scaling ({arch} @ {res}x{res})",
            )
            r4_runs.append(r)
            s2[r["exp_id"]] = r
            _save_summary(summary)

    candidates = [v for k, v in s2.items() if k.startswith("S2_R3_") or k.startswith("S2_R4_")]
    best_r4 = _select_best(candidates)
    best_arch = best_r4["arch"]
    best_res = int(best_r4["img_size"])
    if not only_exp:
        print(f"\n[Rank 4 Winner] {best_r4['exp_id']} ({best_arch}@{best_res}) | val_score={best_r4['val_score']}", flush=True)

    # ------------------------------------------------------------------
    # RANK 5: Histopathology Augmentation Ablation (none vs basic vs s2_histopath)
    # ------------------------------------------------------------------
    r5_runs = []
    for aug_m, eid in (
        ("none", "S2_R5_01_no_aug"),
        ("s2_histopath", "S2_R5_02_histopath_aug"),
    ):
        if only_exp and eid != only_exp:
            if eid in s2:
                r5_runs.append(s2[eid])
            continue
        r = run_controlled_experiment(
            exp_id=eid,
            stage_name="stage2_biopsy",
            arch_name=best_arch,
            img_size=best_res,
            preproc_mode=best_preproc,
            aug_mode=aug_m,
            loss_mode="focal",
            optim_mode="adamw_diff_warmup",
            lr=1e-4,
            sanitize_train=True,
            sampler_mode=best_sampler,
            notes=f"Rank 5 augmentation ablation (aug={aug_m}) on {best_arch}@{best_res}",
        )
        r5_runs.append(r)
        s2[r["exp_id"]] = r
        _save_summary(summary)

    r5_best = _select_best(r5_runs + [best_r4])
    best_aug = "s2_histopath" if "histopath" in r5_best["exp_id"] else ("none" if "no_aug" in r5_best["exp_id"] else "basic")
    if not only_exp:
        print(f"\n[Rank 5 Winner] {r5_best['exp_id']} -> aug={best_aug}", flush=True)

    # ------------------------------------------------------------------
    # RANK 6: Optimization, Regularization & Loss Function Ablation
    # ------------------------------------------------------------------
    r6_specs = [
        ("S2_R6_01_bce", "bce", "adamw_diff_warmup", 1e-4, False, "Rank 6 loss: standard BCE / CrossEntropyLoss"),
        ("S2_R6_02_weighted_bce", "weighted_bce", "adamw_diff_warmup", 1e-4, False, "Rank 6 loss: inverse-freq weighted BCE"),
        ("S2_R6_03_ls_bce", "ls_bce", "adamw_diff_warmup", 1e-4, False, "Rank 6 loss: label-smoothed (0.05) CrossEntropy"),
        ("S2_R6_04_weighted_ls_bce", "weighted_ls_bce", "adamw_diff_warmup", 1e-4, False, "Rank 6 loss: weighted label-smoothed (0.05) BCE"),
        ("S2_R6_05_lr5e5_warmup", "ls_bce", "adamw_diff_warmup", 5e-5, False, "Rank 6 optim: lower LR=5e-5 + differential warmup"),
        ("S2_R6_06_grad_unfreeze", "weighted_ls_bce", "adamw_diff_warmup", 1e-4, True, "Rank 6 optim: 1-epoch frozen warmup -> full unfreeze"),
        ("S2_R6_07_adamw_uniform_focal", "focal", "adamw_uniform", 1e-4, False, "Rank 6 optim: uniform AdamW (wd=1e-4) + FocalLoss baseline check"),
    ]
    for eid, lmode, omode, lr_v, unfreeze, note in r6_specs:
        if only_exp and eid != only_exp:
            continue
        r = run_controlled_experiment(
            exp_id=eid,
            stage_name="stage2_biopsy",
            arch_name=best_arch,
            img_size=best_res,
            preproc_mode=best_preproc,
            aug_mode=best_aug,
            loss_mode=lmode,
            optim_mode=omode,
            lr=lr_v,
            sanitize_train=True,
            sampler_mode=best_sampler,
            gradual_unfreeze=unfreeze,
            notes=note,
        )
        s2[r["exp_id"]] = r
        _save_summary(summary)


def run_stage1_ablations(only_exp: str = "", subphase: str = "all") -> None:
    summary = _load_summary()
    s1 = summary.setdefault("stage1", {})

    # 1. Stage 1 Preprocessing & Augmentation Ablation (drop GaussianBlur)
    s1_prep_specs = [
        ("S1_P1_01_clahe20_basic", "lab_clahe_20", "basic", "Stage 1 preproc baseline: LAB CLAHE 2.0 + basic aug"),
        ("S1_P1_02_clahe12_s1aug", "lab_clahe_12", "s1_clinical", "Stage 1 preproc: gentle CLAHE 1.2 + s1_clinical aug (no blur)"),
        ("S1_P1_03_raw_s1aug", "raw_rgb", "s1_clinical", "Stage 1 preproc: raw RGB INTER_AREA/CUBIC + s1_clinical aug"),
        ("S1_P1_04_gamma12_s1aug", "gamma_clahe_12", "s1_clinical", "Stage 1 preproc: gamma 1.05 + CLAHE 1.2 + s1_clinical aug"),
    ]
    s1_prep_runs = []
    if subphase in ("all", "p1"):
        for eid, pmode, amode, note in s1_prep_specs:
            if only_exp and eid != only_exp:
                if eid in s1:
                    s1_prep_runs.append(s1[eid])
                continue
            r = run_controlled_experiment(
                exp_id=eid,
                stage_name="stage1_clinical",
                arch_name="tf_efficientnetv2_s",
                img_size=224,
                preproc_mode=pmode,
                aug_mode=amode,
                loss_mode="focal",
                optim_mode="adamw_diff_warmup",
                lr=1e-4,
                sanitize_train=True,
                notes=note,
            )
            s1_prep_runs.append(r)
            s1[r["exp_id"]] = r
            _save_summary(summary)
    else:
        s1_prep_runs = [s1[eid] for eid, _, _, _ in s1_prep_specs if eid in s1]

    if s1_prep_runs:
        s1_best_prep = _select_best(s1_prep_runs)["preproc_mode"]
        s1["_best_p1"] = {"preproc": s1_best_prep}
        _save_summary(summary)
    else:
        s1_best_prep = s1.get("_best_p1", {}).get("preproc", "lab_clahe_12")

    # 2. Stage 1 Architecture Comparison
    s1_arch_specs = [
        ("S1_P2_01_efficientnet_b0", "efficientnet_b0", 224),
        ("S1_P2_02_convnext_tiny", "convnext_tiny", 224),
        ("S1_P2_03_convnext_small", "convnext_small", 224),
        ("S1_P2_04_densenet121", "densenet121", 224),
        ("S1_P2_05_densenet201", "densenet201", 224),
        ("S1_P2_06_effnetv2_s_300", "tf_efficientnetv2_s", 300),
        ("S1_P2_07_convnext_tiny_320", "convnext_tiny", 320),
        ("S1_P2_08_oral_hybrid", "oral_hybrid", 224),
    ]
    s1_arch_runs = []
    if subphase in ("all", "p2"):
        for eid, arch, sz in s1_arch_specs:
            if only_exp and eid != only_exp:
                if eid in s1:
                    s1_arch_runs.append(s1[eid])
                continue
            r = run_controlled_experiment(
                exp_id=eid,
                stage_name="stage1_clinical",
                arch_name=arch,
                img_size=sz,
                preproc_mode=s1_best_prep,
                aug_mode="s1_clinical",
                loss_mode="ls_bce",
                optim_mode="adamw_diff_warmup",
                lr=1e-4,
                sanitize_train=True,
                notes=f"Stage 1 arch/res comparison ({arch} @ {sz}x{sz})",
            )
            s1_arch_runs.append(r)
            s1[r["exp_id"]] = r
            _save_summary(summary)
    else:
        s1_arch_runs = [s1[eid] for eid, _, _ in s1_arch_specs if eid in s1]

    # 3. Loss & high-res check on top Stage 1 contender
    candidates = s1_arch_runs + s1_prep_runs
    if subphase in ("all", "p3") and candidates:
        s1_top = _select_best(candidates)
        for eid, lmode, sz in (
            ("S1_P3_01_top_focal", "focal", int(s1_top["img_size"])),
            ("S1_P3_02_top_wls_bce", "weighted_ls_bce", int(s1_top["img_size"])),
            ("S1_P3_03_top_384", "ls_bce", 384 if s1_top["arch"] != "oral_hybrid" else 224),
        ):
            if only_exp and eid != only_exp:
                continue
            r = run_controlled_experiment(
                exp_id=eid,
                stage_name="stage1_clinical",
                arch_name=s1_top["arch"],
                img_size=sz,
                preproc_mode=s1_best_prep,
                aug_mode="s1_clinical",
                loss_mode=lmode,
                optim_mode="adamw_diff_warmup",
                lr=8e-5,
                sanitize_train=True,
                notes=f"Stage 1 loss/res refinement on {s1_top['arch']}@{sz}",
            )
            s1[r["exp_id"]] = r
            _save_summary(summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["s2_r1_r2", "s2_r3", "s2_r4_r6", "stage1", "stage1_p1", "stage1_p2", "stage1_p3"],
        required=True,
    )
    parser.add_argument("--top-arches", nargs="+", default=["densenet201", "convnext_tiny"])
    parser.add_argument("--preproc", default="lab_clahe_12")
    parser.add_argument("--sampler", default="slide_balanced")
    parser.add_argument("--only-exp", default="")
    args = parser.parse_args()

    if args.phase == "s2_r1_r2":
        run_stage2_r1_to_r2()
    elif args.phase == "s2_r3":
        run_stage2_r3(args.preproc, args.sampler, only_exp=args.only_exp)
    elif args.phase == "s2_r4_r6":
        summary = _load_summary()
        meta = summary.get("stage2", {}).get("_best_r1_r2", {})
        run_stage2_r4_to_r6(args.top_arches, meta.get("preproc", args.preproc), meta.get("sampler", args.sampler), only_exp=args.only_exp)
    elif args.phase == "stage1":
        run_stage1_ablations(only_exp=args.only_exp, subphase="all")
    elif args.phase == "stage1_p1":
        run_stage1_ablations(only_exp=args.only_exp, subphase="p1")
    elif args.phase == "stage1_p2":
        run_stage1_ablations(only_exp=args.only_exp, subphase="p2")
    elif args.phase == "stage1_p3":
        run_stage1_ablations(only_exp=args.only_exp, subphase="p3")


if __name__ == "__main__":
    main()
