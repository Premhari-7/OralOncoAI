import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

BASE_DIR = Path(__file__).resolve().parent.parent
ML_ENGINE_DIR = Path(__file__).resolve().parent
if str(ML_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_ENGINE_DIR))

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
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset

from gradcam_utils import generate_gradcam_plusplus_overlay
from hybrid_model import OralHybridNet

cv2.setNumThreads(0)


SEED = 42
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2
NUM_WORKERS = 0
IMAGE_SIZE = 224
MAX_EPOCHS = 18
EARLY_STOP_PATIENCE = 6
LABEL_TO_IDX = {"non_cancerous": 0, "cancerous": 1}

# Canonical H&E reference stain vectors & max concentrations for Macenko normalization
_HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]], dtype=np.float32)
_MAX_C_REF = np.array([1.9705, 1.0308], dtype=np.float32)


def set_seed(seed: int = SEED) -> None:
    """Set deterministic seeds across NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_rgb_resized(image_path: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    """Open an image safely as uint8 RGB resized to (size, size)."""
    with Image.open(image_path) as im:
        if im.format == "JPEG" and im.mode == "RGB":
            im.draft("RGB", (size * 2, size * 2))
        im = ImageOps.exif_transpose(im)
        if im.mode in ("P", "PA"):
            im = im.convert("RGBA")
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")
        rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.uint8)


def apply_lab_clahe(rgb_uint8: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast enhancement on the L channel in LAB color space."""
    lab = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def apply_he_stain_norm_and_clahe(
    rgb_uint8: np.ndarray, io_val: float = 240.0, alpha: float = 1.0, beta: float = 0.15
) -> np.ndarray:
    """Apply Macenko H&E optical-density stain normalization followed by LAB CLAHE."""
    img = rgb_uint8.astype(np.float32)
    h, w, _ = img.shape
    pixels = img.reshape(-1, 3)

    od = -np.log((pixels + 1.0) / io_val)
    od_hat = od[np.all(od >= beta, axis=1)]

    if od_hat.shape[0] >= 64:
        try:
            cov = np.cov(od_hat.T)
            _, eigvecs = np.linalg.eigh(cov)
            top2 = eigvecs[:, 1:3]
            that = od_hat @ top2
            phi = np.arctan2(that[:, 1], that[:, 0])

            min_phi = np.percentile(phi, alpha)
            max_phi = np.percentile(phi, 100.0 - alpha)
            v_min = top2 @ np.array([np.cos(min_phi), np.sin(min_phi)], dtype=np.float32)
            v_max = top2 @ np.array([np.cos(max_phi), np.sin(max_phi)], dtype=np.float32)

            if v_min[0] > v_max[0]:
                he = np.stack([v_min, v_max], axis=1)
            else:
                he = np.stack([v_max, v_min], axis=1)

            c, _, _, _ = np.linalg.lstsq(he, od.T, rcond=None)
            max_c = np.percentile(c, 99.0, axis=1)
            max_c = np.maximum(max_c, 1e-4)
            c_norm = c * (_MAX_C_REF / max_c)[:, None]

            reconstructed = io_val * np.exp(-(_HE_REF @ c_norm))
            norm_img = np.clip(reconstructed.T.reshape(h, w, 3), 0, 255).astype(np.uint8)
        except np.linalg.LinAlgError:
            norm_img = rgb_uint8
    else:
        norm_img = rgb_uint8

    return apply_lab_clahe(norm_img)


def preprocess_stage_image(image_path: Path, stage_name: str) -> np.ndarray:
    """Load and apply stage-specific deterministic medical preprocessing."""
    rgb = load_rgb_resized(image_path, size=IMAGE_SIZE)
    if stage_name == "stage2_biopsy":
        return apply_he_stain_norm_and_clahe(rgb)
    return apply_lab_clahe(rgb)


def generate_4view_tta_images(proc_rgb: np.ndarray) -> List[np.ndarray]:
    """Generate 4 deterministic TTA views: Original, H-Flip, 92% Center Crop, Mild Contrast."""
    h, w, _ = proc_rgb.shape
    ch, cw = int(round(h * 0.92)), int(round(w * 0.92))
    y0 = max((h - ch) // 2, 0)
    x0 = max((w - cw) // 2, 0)
    cropped = proc_rgb[y0 : y0 + ch, x0 : x0 + cw]
    crop_resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    mild_contrast = cv2.convertScaleAbs(proc_rgb, alpha=1.08, beta=4)

    return [
        proc_rgb,
        np.fliplr(proc_rgb).copy(),
        crop_resized,
        mild_contrast,
    ]


def build_medical_transforms(stage_name: str) -> Tuple[A.Compose, A.Compose]:
    """Build stage-appropriate training augmentations and deterministic eval transform."""
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    if stage_name == "stage2_biopsy":
        train_tf = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    scale=(0.9, 1.1),
                    rotate=(-15, 15),
                    translate_percent=(-0.04, 0.04),
                    p=0.4,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.12, contrast_limit=0.12, p=0.4),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )
    else:
        train_tf = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.Affine(
                    scale=(0.9, 1.1),
                    rotate=(-20, 20),
                    translate_percent=(-0.06, 0.06),
                    p=0.6,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
                A.HueSaturationValue(
                    hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=15, p=0.4
                ),
                A.GaussianBlur(blur_limit=(3, 5), p=0.2),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )

    eval_tf = A.Compose(
        [
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )
    return train_tf, eval_tf


class PreprocessedImageDataset(Dataset):
    """In-memory preprocessed RGB image dataset for fast, pure image-only training."""

    def __init__(
        self,
        images_rgb: List[np.ndarray],
        labels: List[int],
        transform: A.Compose,
    ) -> None:
        self.images_rgb = images_rgb
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images_rgb)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        augmented = self.transform(image=self.images_rgb[idx])
        return augmented["image"], self.labels[idx]


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with per-class inverse-frequency alpha weights."""

    def __init__(
        self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_term = (1.0 - pt) ** self.gamma
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            loss = alpha_t * focal_term * ce_loss
        else:
            loss = focal_term * ce_loss
        return loss.mean()


def _compute_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_clean_image_splits(
    stage_name: str, base_dir: Path
) -> Tuple[Dict[str, Tuple[List[Path], List[int]]], int, int]:
    """Load split image paths strictly from folders and enforce 0 MD5 train/eval overlap."""
    stage_dir = base_dir / "dataset" / stage_name
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    raw_splits: Dict[str, List[Tuple[Path, int, str]]] = {}
    for split_name in ("train", "val", "test"):
        items: List[Tuple[Path, int, str]] = []
        for cls_name, cls_idx in LABEL_TO_IDX.items():
            cls_dir = stage_dir / split_name / cls_name
            if not cls_dir.exists():
                raise FileNotFoundError(f"Missing directory: {cls_dir}")
            for fp in sorted(cls_dir.iterdir()):
                if fp.is_file() and fp.suffix.lower() in valid_exts:
                    items.append((fp, cls_idx, _compute_md5(fp)))
        raw_splits[split_name] = items

    val_md5s = {item[2] for item in raw_splits["val"]}
    test_md5s = {item[2] for item in raw_splits["test"]}
    protected_md5s = val_md5s | test_md5s

    clean_train = [item for item in raw_splits["train"] if item[2] not in protected_md5s]
    excluded_train = len(raw_splits["train"]) - len(clean_train)
    if excluded_train > 0:
        print(
            f"[{stage_name}] Excluded {excluded_train} train image(s) whose MD5 overlapped val/test.",
            flush=True,
        )

    final_train_md5s = {item[2] for item in clean_train}
    train_test_overlap = len(final_train_md5s & test_md5s)
    if train_test_overlap != 0:
        raise RuntimeError(f"{stage_name} train_test_overlap={train_test_overlap}, expected 0!")

    splits: Dict[str, Tuple[List[Path], List[int]]] = {
        "train": ([x[0] for x in clean_train], [x[1] for x in clean_train]),
        "val": ([x[0] for x in raw_splits["val"]], [x[1] for x in raw_splits["val"]]),
        "test": ([x[0] for x in raw_splits["test"]], [x[1] for x in raw_splits["test"]]),
    }
    return splits, train_test_overlap, excluded_train


def precompute_stage_arrays(
    splits: Dict[str, Tuple[List[Path], List[int]]], stage_name: str
) -> Dict[str, Tuple[List[np.ndarray], List[int]]]:
    """Deterministically preprocess all split images once into 224x224 RGB arrays."""
    cached: Dict[str, Tuple[List[np.ndarray], List[int]]] = {}
    total_all = sum(len(v[0]) for v in splits.values())
    done = 0
    t0 = time.time()
    print(f"[{stage_name}] Precomputing deterministic medical preprocessing for {total_all} images...", flush=True)

    for split_name, (paths, labels) in splits.items():
        arrs: List[np.ndarray] = []
        for fp in paths:
            arrs.append(preprocess_stage_image(fp, stage_name))
            done += 1
            if done % 500 == 0 or done == total_all:
                print(f"[{stage_name}] Preprocessed {done}/{total_all} images...", flush=True)
        cached[split_name] = (arrs, labels)

    print(f"[{stage_name}] Preprocessing cache ready in {round(time.time() - t0, 2)}s.", flush=True)
    return cached


def compute_detailed_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, object]:
    """Compute scalar metrics, macro F1, confusion matrix, and ROC curve coordinates."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    if len(np.unique(y_true)) > 1:
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        roc_points = {
            "fpr": [round(float(v), 4) for v in fpr],
            "tpr": [round(float(v), 4) for v in tpr],
            "thresholds": [round(float(min(max(v, 0.0), 1.0)), 4) for v in thresholds],
        }
    else:
        roc_points = {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0], "thresholds": [1.0, 0.0]}

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "macro_f1": round(macro_f1, 4),
        "specificity": round(specificity, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        },
        "roc_curve": roc_points,
    }


@torch.no_grad()
def evaluate_single_view(
    model: OralHybridNet,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    """Evaluate pure image-only OralHybridNet on a single-view DataLoader."""
    model.eval()
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []
    pin = device.type == "cuda"

    for images, targets in loader:
        images = images.to(device, non_blocking=pin)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
        probs = torch.softmax(logits.float(), dim=1)[:, 1]
        all_targets.append(targets.numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    return compute_detailed_metrics(y_true, y_prob), y_true, y_prob


@torch.no_grad()
def evaluate_4view_tta(
    model: OralHybridNet,
    test_arrays: List[np.ndarray],
    test_labels: List[int],
    eval_tf: A.Compose,
    device: torch.device,
    use_amp: bool,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, float]:
    """Evaluate pure image-only OralHybridNet using 4-View Test-Time Augmentation."""
    model.eval()
    y_true = np.asarray(test_labels, dtype=np.int64)
    all_mean_probs: List[float] = []
    all_spreads: List[float] = []

    for proc_rgb in test_arrays:
        views = generate_4view_tta_images(proc_rgb)
        batch_tensors = torch.stack([eval_tf(image=v)["image"] for v in views], dim=0).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(batch_tensors)
        probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
        all_mean_probs.append(float(np.mean(probs)))
        all_spreads.append(float(np.std(probs) * 100.0))

    y_prob = np.asarray(all_mean_probs, dtype=np.float32)
    metrics = compute_detailed_metrics(y_true, y_prob)
    mean_spread = round(float(np.mean(all_spreads)), 2)
    metrics["mean_multi_view_spread_percent"] = mean_spread
    return metrics, y_true, y_prob, mean_spread


def save_sample_gradcam_verification(
    stage_name: str,
    ckpt_path: Path,
    test_paths: List[Path],
    test_arrays: List[np.ndarray],
    eval_tf: A.Compose,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_png: Path,
) -> Dict[str, object]:
    """Generate and save a pure image-only Grad-CAM++ verification image from Test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OralHybridNet(num_classes=2, use_clinical=False, pretrained=False).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    pos_indices = np.where(y_true == 1)[0]
    best_pos_idx = int(pos_indices[np.argmax(y_prob[pos_indices])]) if len(pos_indices) > 0 else int(np.argmax(y_prob))

    proc_rgb = test_arrays[best_pos_idx]
    img_tensor = eval_tf(image=proc_rgb)["image"].unsqueeze(0)

    b64_png, _, pred_idx, cancer_prob = generate_gradcam_plusplus_overlay(
        model=model,
        image_tensor=img_tensor,
        rgb_image=proc_rgb,
        clinical_tensor=None,
        target_class=1,
        save_path=output_png,
    )

    print(
        f"[Grad-CAM++] Saved {stage_name} sample to {output_png} "
        f"(pred={pred_idx}, prob={cancer_prob:.4f}, b64_len={len(b64_png)})",
        flush=True,
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "source_test_image": test_paths[best_pos_idx].relative_to(BASE_DIR).as_posix(),
        "gradcam_image": output_png.relative_to(BASE_DIR).as_posix(),
        "predicted_class": pred_idx,
        "cancer_probability": round(cancer_prob, 4),
        "base64_png_chars": len(b64_png),
    }


def train_and_evaluate_stage(
    stage_name: str,
    best_ckpt_name: str,
    gradcam_filename: str,
    models_dir: Path,
    results_dir: Path,
) -> Dict[str, object]:
    """Train pure image-only OralHybridNet and evaluate Single-View + 4-View TTA."""
    splits, train_test_overlap, excluded_train = load_clean_image_splits(stage_name, BASE_DIR)
    cached = precompute_stage_arrays(splits, stage_name)

    train_tf, eval_tf = build_medical_transforms(stage_name)
    train_arrs, train_labels = cached["train"]
    val_arrs, val_labels = cached["val"]
    test_arrs, test_labels = cached["test"]

    train_ds = PreprocessedImageDataset(train_arrs, train_labels, train_tf)
    val_ds = PreprocessedImageDataset(val_arrs, val_labels, eval_tf)
    test_ds = PreprocessedImageDataset(test_arrs, test_labels, eval_tf)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    pin = use_amp

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin,
    )

    label_arr = np.asarray(train_labels, dtype=np.int64)
    counts = np.bincount(label_arr, minlength=2).astype(np.float32)
    alpha_weights = counts.sum() / (2.0 * np.maximum(counts, 1.0))
    alpha_tensor = torch.tensor(alpha_weights, dtype=torch.float32, device=device)

    model = OralHybridNet(num_classes=2, use_clinical=False, pretrained=True).to(device)
    criterion = FocalLoss(alpha=alpha_tensor, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = models_dir / best_ckpt_name
    best_score = -1.0
    best_epoch = 0
    best_val_metrics: Dict[str, object] = {}
    patience_counter = 0
    start_time = time.time()
    num_batches = len(train_loader)

    print(
        f"\n[Train Image-Only] {stage_name} | use_clinical=False | alpha={alpha_weights.round(4).tolist()} "
        f"| train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} | overlap={train_test_overlap}",
        flush=True,
    )

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        n_samples = 0
        optimizer.zero_grad(set_to_none=True)

        for step_idx, (images, targets) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=pin)
            targets = targets.to(device, non_blocking=pin)

            rem = num_batches - ((step_idx - 1) // GRAD_ACCUM_STEPS) * GRAD_ACCUM_STEPS
            denom = min(GRAD_ACCUM_STEPS, rem)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
                scaled_loss = loss / denom

            scaler.scale(scaled_loss).backward()

            if step_idx % GRAD_ACCUM_STEPS == 0 or step_idx == num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            n_samples += bs

        scheduler.step()
        train_loss = running_loss / max(n_samples, 1)
        val_metrics, _, _ = evaluate_single_view(model, val_loader, device, use_amp)
        val_score = 0.5 * float(val_metrics["macro_f1"]) + 0.5 * float(val_metrics["roc_auc"])
        epoch_sec = round(time.time() - epoch_start, 1)

        print(
            f"  Epoch {epoch:02d}/{MAX_EPOCHS} ({epoch_sec}s) | loss={train_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_macro_f1={val_metrics['macro_f1']:.4f} "
            f"val_spec={val_metrics['specificity']:.4f} val_auc={val_metrics['roc_auc']:.4f} "
            f"val_score={val_score:.4f}",
            flush=True,
        )

        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            best_val_metrics = {k: v for k, v in val_metrics.items() if k != "roc_curve"}
            patience_counter = 0
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "stage": stage_name,
                    "use_clinical": False,
                    "epoch": epoch,
                    "val_score": round(best_score, 4),
                    "val_metrics": best_val_metrics,
                    "macro_f1": val_metrics["macro_f1"],
                },
                ckpt_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(
                    f"  Early stopping triggered at epoch {epoch} (best epoch={best_epoch}).",
                    flush=True,
                )
                break

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    single_metrics, _, _ = evaluate_single_view(model, test_loader, device, use_amp)
    tta_metrics, y_true_tta, y_prob_tta, mean_spread = evaluate_4view_tta(
        model, test_arrs, test_labels, eval_tf, device, use_amp
    )
    elapsed_sec = round(time.time() - start_time, 2)

    print(
        f"[Test Single-View] {stage_name} (ep {best_epoch}) -> "
        f"Acc={single_metrics['accuracy']:.4f} MacroF1={single_metrics['macro_f1']:.4f} "
        f"Spec={single_metrics['specificity']:.4f} AUC={single_metrics['roc_auc']:.4f}",
        flush=True,
    )
    print(
        f"[Test 4-View TTA]  {stage_name} (ep {best_epoch}) -> "
        f"Acc={tta_metrics['accuracy']:.4f} Prec={tta_metrics['precision']:.4f} "
        f"Rec={tta_metrics['recall']:.4f} F1={tta_metrics['f1_score']:.4f} "
        f"MacroF1={tta_metrics['macro_f1']:.4f} Spec={tta_metrics['specificity']:.4f} "
        f"AUC={tta_metrics['roc_auc']:.4f} Spread={mean_spread:.2f}% ({elapsed_sec}s)",
        flush=True,
    )

    del model, optimizer, scheduler, scaler, train_loader, val_loader, test_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gradcam_info = save_sample_gradcam_verification(
        stage_name=stage_name,
        ckpt_path=ckpt_path,
        test_paths=splits["test"][0],
        test_arrays=test_arrs,
        eval_tf=eval_tf,
        y_true=y_true_tta,
        y_prob=y_prob_tta,
        output_png=results_dir / gradcam_filename,
    )

    train_pos = sum(train_labels)
    val_pos = sum(val_labels)
    test_pos = sum(test_labels)

    return {
        "mode": "pure_image_only",
        "use_clinical": False,
        "train_test_overlap": train_test_overlap,
        "train_overlap_excluded": excluded_train,
        "dataset_splits": {
            "train": {"total": len(train_labels), "cancerous": train_pos, "non_cancerous": len(train_labels) - train_pos},
            "val": {"total": len(val_labels), "cancerous": val_pos, "non_cancerous": len(val_labels) - val_pos},
            "test": {"total": len(test_labels), "cancerous": test_pos, "non_cancerous": len(test_labels) - test_pos},
        },
        "best_epoch": best_epoch,
        "validation_score": round(best_score, 4),
        "best_validation_metrics": best_val_metrics,
        "training_seconds": elapsed_sec,
        "device": torch.cuda.get_device_name(0) if use_amp else "cpu",
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
        "num_workers": NUM_WORKERS,
        "amp": use_amp,
        "checkpoint": ckpt_path.relative_to(BASE_DIR).as_posix(),
        "single_view_test": single_metrics,
        "tta_4view_test": tta_metrics,
        "gradcam_verification": gradcam_info,
    }


def main() -> None:
    set_seed(SEED)
    models_dir = ML_ENGINE_DIR / "models"
    results_dir = ML_ENGINE_DIR / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    proposed_results = {
        "architecture": "OralHybridNet (tf_efficientnetv2_s + swin_tiny_patch4_window7_224, Bidirectional Cross-Attention Gated Fusion)",
        "training_paradigm": "Two independent pure image-only networks (use_clinical=False); clinical factors separated into epidemiological risk engine",
        "stage1_clinical": train_and_evaluate_stage(
            stage_name="stage1_clinical",
            best_ckpt_name="stage1_mouth_best.pth",
            gradcam_filename="stage1_gradcam_sample.png",
            models_dir=models_dir,
            results_dir=results_dir,
        ),
        "stage2_biopsy": train_and_evaluate_stage(
            stage_name="stage2_biopsy",
            best_ckpt_name="stage2_biopsy_best.pth",
            gradcam_filename="stage2_gradcam_sample.png",
            models_dir=models_dir,
            results_dir=results_dir,
        ),
    }

    metrics_path = results_dir / "proposed_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(proposed_results, fh, indent=2)
    print(f"\n[Done] Pure image-only metrics saved to {metrics_path}", flush=True)


if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()
