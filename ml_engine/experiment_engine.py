"""Reusable controlled experiment trainer, memmap dataset cache, and CSV tracker."""

import csv
import gc
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
ML_ENGINE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(ML_ENGINE_DIR / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(ML_ENGINE_DIR / ".cache" / "huggingface"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from backbones import SUPPORTED_ARCHITECTURES, build_classifier
from dataset_utils import load_stage_splits
from preprocessing import compute_reinhard_stats_from_paths, load_and_preprocess_path

cv2.setNumThreads(0)

CSV_COLUMNS = [
    "Experiment_ID",
    "Date",
    "Architecture",
    "Input_Resolution",
    "Preprocessing",
    "Augmentation",
    "Loss_Function",
    "Optimizer",
    "Learning_Rate",
    "Random_Seed",
    "Best_Epoch",
    "Train_Accuracy",
    "Val_Accuracy",
    "Val_Macro_F1",
    "Val_Sensitivity",
    "Val_Specificity",
    "Val_ROC_AUC",
    "Test_Metrics_Final_Only",
    "Training_Time",
    "Hardware_Configuration",
    "Notes",
]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FocalLoss(nn.Module):
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            focal = self.alpha.gather(0, targets) * focal
        return focal.mean()


class MemmapImageDataset(Dataset):
    """Low-RAM uint8 dataset backed by numpy array or disk memmap."""

    def __init__(self, arr: np.ndarray, labels: List[int], transform: A.Compose) -> None:
        self.arr = arr
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.arr[idx]
        aug = self.transform(image=img)
        return aug["image"], self.labels[idx]


def build_transforms(
    stage_name: str, aug_mode: str, img_size: int
) -> Tuple[A.Compose, A.Compose]:
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    if aug_mode == "none":
        train_ops = []
    elif aug_mode == "basic":
        if stage_name == "stage2_biopsy":
            train_ops = [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.9, 1.1),
                    rotate=(-15, 15),
                    translate_percent=(-0.04, 0.04),
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.4,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.4),
            ]
        else:
            train_ops = [
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    scale=(0.9, 1.1),
                    rotate=(-20, 20),
                    translate_percent=(-0.06, 0.06),
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.6,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
                A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=15, p=0.4),
            ]
    elif aug_mode == "s2_histopath":
        train_ops = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomResizedCrop(
                size=(img_size, img_size),
                scale=(0.65, 1.0),
                ratio=(0.90, 1.11),
                p=0.5,
            ),
            A.Affine(
                scale=(0.92, 1.08),
                rotate=(-18, 18),
                translate_percent=(-0.04, 0.04),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.45,
            ),
            A.HueSaturationValue(hue_shift_limit=7, sat_shift_limit=14, val_shift_limit=12, p=0.55),
            A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.45),
            A.RandomGamma(gamma_limit=(88, 114), p=0.35),
        ]
    elif aug_mode == "s2_histopath_lite":
        train_ops = [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomResizedCrop(
                size=(img_size, img_size),
                scale=(0.82, 1.0),
                ratio=(0.94, 1.06),
                p=0.35,
            ),
            A.Affine(
                scale=(0.94, 1.06),
                rotate=(-12, 12),
                translate_percent=(-0.03, 0.03),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.35,
            ),
            A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=8, p=0.45),
            A.RandomBrightnessContrast(brightness_limit=0.08, contrast_limit=0.08, p=0.35),
        ]
    elif aug_mode == "s1_clinical":
        train_ops = [
            A.HorizontalFlip(p=0.5),
            A.RandomResizedCrop(
                size=(img_size, img_size),
                scale=(0.74, 1.0),
                ratio=(0.88, 1.14),
                p=0.45,
            ),
            A.Affine(
                scale=(0.9, 1.1),
                rotate=(-18, 18),
                translate_percent=(-0.05, 0.05),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.55,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.14, contrast_limit=0.14, p=0.5),
            A.HueSaturationValue(hue_shift_limit=6, sat_shift_limit=12, val_shift_limit=12, p=0.45),
        ]
    else:
        raise ValueError(f"Unsupported augmentation mode: {aug_mode}")

    train_tf = A.Compose([*train_ops, A.Normalize(mean=mean, std=std), ToTensorV2()])
    eval_tf = A.Compose([A.Normalize(mean=mean, std=std), ToTensorV2()])
    return train_tf, eval_tf


def compute_metrics_from_probs(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    bal_acc = 0.5 * (sens + spec)
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(sens, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "f1_score": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "macro_f1": round(macro_f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def prepare_memmap_cache(
    stage_name: str,
    sanitize_train: bool,
    preproc_mode: str,
    img_size: int,
    cache_root: Path,
) -> Tuple[Dict[str, Tuple[np.ndarray, List[int], List[bool]]], Dict[str, Any]]:
    """Build or reuse memmap-backed preprocessed arrays for train/val cleanly."""
    splits, audit = load_stage_splits(
        stage_name=stage_name,
        base_dir=BASE_DIR,
        sanitize_train=sanitize_train,
        cross_split_phash_thresh=8 if sanitize_train else -1,
        within_train_cross_label_phash_thresh=6 if sanitize_train else -1,
    )

    reinhard_stats = None
    if preproc_mode == "reinhard_norm":
        reinhard_stats = compute_reinhard_stats_from_paths(splits["train"]["paths"])

    cache_key = f"{stage_name}_san{int(sanitize_train)}_{preproc_mode}_{img_size}"
    stage_cache_dir = cache_root / cache_key
    # Keep disk footprint bounded: remove stale memmap caches from prior preproc/res configs
    if cache_root.exists():
        for old_dir in cache_root.iterdir():
            if old_dir.is_dir() and old_dir.name != cache_key:
                for f in old_dir.iterdir():
                    try:
                        f.unlink()
                    except OSError:
                        pass
                try:
                    old_dir.rmdir()
                except OSError:
                    pass
    stage_cache_dir.mkdir(parents=True, exist_ok=True)
    meta_file = stage_cache_dir / "meta.json"

    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("train_n") == len(splits["train"]["labels"]) and meta.get("val_n") == len(splits["val"]["labels"]):
            loaded = {}
            for sp_name in ("train", "val"):
                n = len(splits[sp_name]["labels"])
                mmap = np.memmap(
                    stage_cache_dir / f"{sp_name}.dat",
                    dtype="uint8",
                    mode="r",
                    shape=(n, img_size, img_size, 3),
                )
                arr_data = np.array(mmap, copy=True) if (n * img_size * img_size * 3) < 1_800_000_000 else mmap
                loaded[sp_name] = (arr_data, splits[sp_name]["labels"], splits[sp_name]["is_aug"])
            return loaded, {"audit": audit, "reinhard_stats": meta.get("reinhard_stats")}

    print(
        f"[Cache] Preprocessing {cache_key} (train={len(splits['train']['labels'])}, val={len(splits['val']['labels'])})...",
        flush=True,
    )
    loaded = {}
    for sp_name in ("train", "val"):
        paths = splits[sp_name]["paths"]
        n = len(paths)
        dat_path = stage_cache_dir / f"{sp_name}.dat"
        mmap = np.memmap(dat_path, dtype="uint8", mode="w+", shape=(n, img_size, img_size, 3))

        def _proc_idx(idx_fp):
            idx, fp = idx_fp
            return idx, load_and_preprocess_path(
                fp,
                preproc_mode=preproc_mode,
                target_size=img_size,
                reinhard_stats=reinhard_stats,
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            for count, (idx, arr_item) in enumerate(pool.map(_proc_idx, enumerate(paths), chunksize=16), start=1):
                mmap[idx] = arr_item
                if count % 1000 == 0 or count == n:
                    mmap.flush()
        mmap_ro = np.memmap(dat_path, dtype="uint8", mode="r", shape=(n, img_size, img_size, 3))
        arr_data = np.array(mmap_ro, copy=True) if (n * img_size * img_size * 3) < 1_800_000_000 else mmap_ro
        loaded[sp_name] = (
            arr_data,
            splits[sp_name]["labels"],
            splits[sp_name]["is_aug"],
        )

    meta_file.write_text(
        json.dumps({"train_n": len(splits["train"]["labels"]), "val_n": len(splits["val"]["labels"]), "reinhard_stats": reinhard_stats}),
        encoding="utf-8",
    )
    return loaded, {"audit": audit, "reinhard_stats": reinhard_stats}


def append_experiment_row(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_COLUMNS})


@torch.no_grad()
def evaluate_loader_logits(
    model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list = []
    targets_list = []
    pin = device.type == "cuda"
    for imgs, tgts in loader:
        imgs = imgs.to(device, non_blocking=pin)
        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(imgs)
        logits_list.append(out.float().cpu().numpy())
        targets_list.append(tgts.numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(targets_list, axis=0)


def _softmax_pos(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return e[:, 1] / np.sum(e, axis=1)


def run_controlled_experiment(
    exp_id: str,
    stage_name: str,
    arch_name: str,
    img_size: int,
    preproc_mode: str,
    aug_mode: str,
    loss_mode: str,
    optim_mode: str,
    lr: float,
    sanitize_train: bool = True,
    sampler_mode: str = "uniform",
    max_epochs: int = 16,
    patience: int = 5,
    seed: int = 42,
    dropout: float = 0.30,
    drop_path_rate: float = 0.20,
    gradual_unfreeze: bool = False,
    cache_root: Path = ML_ENGINE_DIR / ".cache" / "preproc_memmap",
    exp_dir: Path = ML_ENGINE_DIR / "models" / "experiments",
    csv_path: Path = ML_ENGINE_DIR / "results" / "experiment_results.csv",
    notes: str = "",
) -> Dict[str, Any]:
    """Run one single-variable train/val experiment with AMP, early stopping, and CSV logging."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    hw_desc = f"{torch.cuda.get_device_name(0) if use_amp else 'CPU'} (AMP={use_amp})"

    ckpt_path = exp_dir / f"{exp_id}.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    logits_path = exp_dir / f"{exp_id}_val.npz"

    if ckpt_path.exists() and logits_path.exists() and csv_path.exists():
        matched_row = None
        with open(csv_path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("Experiment_ID", "") == exp_id:
                    matched_row = row
        if matched_row is not None:
            saved_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            print(f"[{exp_id}] Resume hit: reusing finished checkpoint & metrics cleanly.", flush=True)
            return {
                "exp_id": exp_id,
                "stage": stage_name,
                "arch": str(saved_ckpt.get("arch", arch_name)),
                "img_size": int(saved_ckpt.get("img_size", img_size)),
                "preproc_mode": str(saved_ckpt.get("preproc_mode", preproc_mode)),
                "val_score": float(saved_ckpt.get("val_score", 0.0)),
                "val_metrics": dict(saved_ckpt.get("val_metrics", {})),
                "best_epoch": int(saved_ckpt.get("epoch", 0)),
                "train_acc": float(matched_row.get("Train_Accuracy", 0.0) or 0.0),
                "elapsed": float(str(matched_row.get("Training_Time", "0s")).rstrip("s") or 0.0),
                "ckpt_path": str(ckpt_path),
                "val_npz": str(logits_path),
            }

    cached, extra_meta = prepare_memmap_cache(
        stage_name=stage_name,
        sanitize_train=sanitize_train,
        preproc_mode=preproc_mode,
        img_size=img_size,
        cache_root=cache_root,
    )
    tr_arr, tr_labels, tr_is_aug = cached["train"]
    va_arr, va_labels, _ = cached["val"]

    train_tf, eval_tf = build_transforms(stage_name, aug_mode=aug_mode, img_size=img_size)
    train_ds = MemmapImageDataset(tr_arr, tr_labels, train_tf)
    val_ds = MemmapImageDataset(va_arr, va_labels, eval_tf)

    if img_size >= 384 and arch_name in ("densenet201", "convnext_small", "oral_hybrid"):
        batch_size, grad_accum = 8, 4
    elif (
        (img_size >= 384 and arch_name in ("convnext_tiny", "tf_efficientnetv2_s"))
        or (img_size >= 320 and arch_name in ("convnext_small", "oral_hybrid"))
        or arch_name in ("convnext_small", "oral_hybrid")
    ):
        batch_size, grad_accum = 8, 4
    else:
        batch_size, grad_accum = 16, 2

    if sampler_mode == "slide_balanced":
        weights = np.array(
            [1.0 if is_aug else 3.0 for is_aug in tr_is_aug], dtype=np.float64
        )
        # Also give slightly extra balance to minority class among full slides if Stage 2
        if stage_name == "stage2_biopsy":
            for i, (lbl, is_aug) in enumerate(zip(tr_labels, tr_is_aug)):
                if lbl == 0 and not is_aug:
                    weights[i] = 5.0
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(weights),
            num_samples=len(tr_labels),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=use_amp
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=use_amp
        )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_amp
    )

    label_arr = np.asarray(tr_labels, dtype=np.int64)
    counts = np.bincount(label_arr, minlength=2).astype(np.float32)
    inv_freq = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    alpha_tensor = torch.tensor(inv_freq, dtype=torch.float32, device=device)

    model = build_classifier(
        arch_name=arch_name,
        num_classes=2,
        pretrained=True,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
    ).to(device)

    if loss_mode == "focal":
        criterion = FocalLoss(alpha=alpha_tensor, gamma=2.0)
    elif loss_mode == "focal_g15":
        criterion = FocalLoss(alpha=alpha_tensor, gamma=1.5)
    elif loss_mode == "bce":
        criterion = nn.CrossEntropyLoss()
    elif loss_mode == "weighted_bce":
        criterion = nn.CrossEntropyLoss(weight=alpha_tensor)
    elif loss_mode == "ls_bce":
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    elif loss_mode == "weighted_ls_bce":
        criterion = nn.CrossEntropyLoss(weight=alpha_tensor, label_smoothing=0.05)
    else:
        raise ValueError(f"Unsupported loss_mode: {loss_mode}")

    if optim_mode == "adamw_uniform":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epochs, eta_min=1e-6
        )
    elif optim_mode == "adamw_diff_warmup":
        if hasattr(model, "backbone_parameters"):
            param_groups = [
                {"params": list(model.backbone_parameters()), "lr": lr, "weight_decay": 1e-2},
                {"params": list(model.head_parameters()), "lr": lr * 4.0, "weight_decay": 1e-2},
            ]
        else:
            param_groups = [{"params": list(model.parameters()), "lr": lr, "weight_decay": 5e-3}]
        optimizer = torch.optim.AdamW(param_groups)
        warmup_epochs = min(2, max(1, max_epochs // 6))

        def _lr_lambda(ep_idx: int) -> float:
            if ep_idx < warmup_epochs:
                return float(ep_idx + 1) / float(warmup_epochs)
            progress = (ep_idx - warmup_epochs) / max(1, max_epochs - warmup_epochs)
            return max(0.02, 0.5 * (1.0 + np.cos(np.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    else:
        raise ValueError(f"Unsupported optim_mode: {optim_mode}")

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_epoch = 0
    best_train_acc = 0.0
    best_val_metrics: Dict[str, Any] = {}
    best_val_logits: Optional[np.ndarray] = None
    best_val_targets: Optional[np.ndarray] = None
    epoch_history: List[Dict[str, Any]] = []
    patience_cnt = 0
    t0 = time.time()
    num_batches = len(train_loader)

    if use_amp:
        torch.cuda.reset_peak_memory_stats()
    print(
        f"\n[{exp_id}] {stage_name} | arch={arch_name} res={img_size} preproc={preproc_mode} "
        f"aug={aug_mode} loss={loss_mode} opt={optim_mode} lr={lr} bs={batch_size}x{grad_accum} samp={sampler_mode}",
        flush=True,
    )

    for epoch in range(1, max_epochs + 1):
        if gradual_unfreeze and hasattr(model, "backbone_parameters"):
            freeze = epoch == 1
            for p in model.backbone_parameters():
                p.requires_grad = not freeze

        model.train()
        running_tr_loss = 0.0
        correct_tr = 0
        total_tr = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (imgs, targets) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=use_amp)
            targets = targets.to(device, non_blocking=use_amp)

            rem = num_batches - ((step_idx - 1) // grad_accum) * grad_accum
            denom = min(grad_accum, rem)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, targets)
                scaled_loss = loss / denom

            scaler.scale(scaled_loss).backward()
            if step_idx % grad_accum == 0 or step_idx == num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                preds = torch.argmax(logits.float(), dim=1)
                correct_tr += int((preds == targets).sum().item())
                bs_cur = targets.size(0)
                running_tr_loss += float(loss.item()) * bs_cur
                total_tr += bs_cur

        scheduler.step()
        train_loss = running_tr_loss / max(total_tr, 1)
        train_acc = correct_tr / max(total_tr, 1)

        val_logits, val_targets = evaluate_loader_logits(model, val_loader, device, use_amp)
        with torch.no_grad():
            val_loss = float(criterion(torch.from_numpy(val_logits).to(device), torch.from_numpy(val_targets).to(device)).item())
        val_probs = _softmax_pos(val_logits)
        val_metrics = compute_metrics_from_probs(val_targets, val_probs, threshold=0.5)
        val_score = 0.5 * val_metrics["macro_f1"] + 0.5 * val_metrics["roc_auc"]
        epoch_history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_sensitivity": val_metrics["sensitivity"],
            "val_specificity": val_metrics["specificity"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_score": round(val_score, 4),
        })

        print(
            f"  Ep {epoch:02d}/{max_epochs} | tr_acc={train_acc:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_macroF1={val_metrics['macro_f1']:.4f} "
            f"val_sens={val_metrics['sensitivity']:.4f} val_spec={val_metrics['specificity']:.4f} "
            f"val_auc={val_metrics['roc_auc']:.4f} score={val_score:.4f}",
            flush=True,
        )

        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            best_train_acc = train_acc
            best_val_metrics = val_metrics
            best_val_logits = val_logits
            best_val_targets = val_targets
            patience_cnt = 0
            torch.save(
                {
                    "exp_id": exp_id,
                    "stage": stage_name,
                    "arch": arch_name,
                    "img_size": img_size,
                    "preproc_mode": preproc_mode,
                    "reinhard_stats": extra_meta.get("reinhard_stats"),
                    "dropout": dropout,
                    "drop_path_rate": drop_path_rate,
                    "use_clinical": False,
                    "epoch": epoch,
                    "val_score": round(best_score, 4),
                    "val_metrics": best_val_metrics,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                print(f"  Early stopping at epoch {epoch} (best={best_epoch}).", flush=True)
                break

        torch.save(
            {
                "exp_id": exp_id,
                "stage": stage_name,
                "arch": arch_name,
                "img_size": img_size,
                "preproc_mode": preproc_mode,
                "use_clinical": False,
                "epoch": epoch,
                "val_score": round(val_score, 4),
                "model_state_dict": model.state_dict(),
            },
            exp_dir / f"{exp_id}_last.pth",
        )

    elapsed = round(time.time() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if use_amp else 0.0
    print(f"[{exp_id}] Finished in {elapsed}s | best_epoch={best_epoch} val_score={best_score:.4f} peak_vram={peak_vram_gb:.2f}GB", flush=True)

    # Save val logits & epoch learning curves for Phase E/F
    logits_path = exp_dir / f"{exp_id}_val.npz"
    if best_val_logits is not None and best_val_targets is not None:
        np.savez(logits_path, logits=best_val_logits, targets=best_val_targets)
    hist_path = exp_dir / f"{exp_id}_history.json"
    hist_path.write_text(json.dumps(epoch_history, indent=2), encoding="utf-8")

    csv_row = {
        "Experiment_ID": exp_id,
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Architecture": SUPPORTED_ARCHITECTURES.get(arch_name, arch_name),
        "Input_Resolution": f"{img_size}x{img_size}",
        "Preprocessing": preproc_mode,
        "Augmentation": f"{aug_mode}|samp={sampler_mode}",
        "Loss_Function": loss_mode,
        "Optimizer": optim_mode,
        "Learning_Rate": lr,
        "Random_Seed": seed,
        "Best_Epoch": best_epoch,
        "Train_Accuracy": round(best_train_acc, 4),
        "Val_Accuracy": best_val_metrics.get("accuracy", 0.0),
        "Val_Macro_F1": best_val_metrics.get("macro_f1", 0.0),
        "Val_Sensitivity": best_val_metrics.get("sensitivity", 0.0),
        "Val_Specificity": best_val_metrics.get("specificity", 0.0),
        "Val_ROC_AUC": best_val_metrics.get("roc_auc", 0.0),
        "Test_Metrics_Final_Only": "HELD_OUT_FROZEN",
        "Training_Time": f"{elapsed}s",
        "Hardware_Configuration": hw_desc,
        "Notes": notes,
    }
    append_experiment_row(csv_path, csv_row)

    del model, optimizer, scheduler, scaler, train_loader, val_loader, train_ds, val_ds, cached
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "exp_id": exp_id,
        "stage": stage_name,
        "arch": arch_name,
        "img_size": img_size,
        "preproc_mode": preproc_mode,
        "val_score": round(best_score, 4),
        "val_metrics": best_val_metrics,
        "best_epoch": best_epoch,
        "train_acc": round(best_train_acc, 4),
        "elapsed": elapsed,
        "ckpt_path": str(ckpt_path),
        "val_npz": str(logits_path),
    }
