import gc
import hashlib
import io
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(line_buffering=True)

BASE_DIR = Path(__file__).resolve().parent.parent
ML_ENGINE_DIR = Path(__file__).resolve().parent

os.environ.setdefault("TORCH_HOME", str(ML_ENGINE_DIR / ".cache" / "torch"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import imagehash
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models

cv2.setNumThreads(0)


SEED = 42
BATCH_SIZE = 16
NUM_WORKERS = 2
PIN_MEMORY = True
IMAGE_SIZE = 224
LABEL_TO_IDX = {"non_cancerous": 0, "cancerous": 1}
IDX_TO_LABEL = {0: "non_cancerous", 1: "cancerous"}


def set_seed(seed: int = SEED) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _convert_open_pil_to_rgb(im: Image.Image, draft_size: Optional[int] = None) -> Image.Image:
    """Convert an open PIL image safely to RGB, handling EXIF orientation and transparency."""
    if draft_size is not None and im.format == "JPEG" and im.mode == "RGB":
        im.draft("RGB", (draft_size, draft_size))
    im = ImageOps.exif_transpose(im)
    if im.mode in ("P", "PA"):
        im = im.convert("RGBA")
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def load_pil_rgb(image_path: Path, draft_size: Optional[int] = None) -> Image.Image:
    """Open an image file safely as RGB."""
    with Image.open(image_path) as im:
        return _convert_open_pil_to_rgb(im, draft_size=draft_size)


def load_pil_rgb_from_bytes(
    raw_bytes: bytes, draft_size: Optional[int] = None
) -> Tuple[Image.Image, Tuple[int, int]]:
    """Open image bytes safely as RGB and return original (width, height)."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        orig_size = im.size
        return _convert_open_pil_to_rgb(im, draft_size=draft_size), orig_size


@dataclass
class ImageRecord:
    source_tag: str
    label: str
    path: Path
    md5: str
    width: int
    height: int
    phash: Optional[imagehash.ImageHash] = None
    hflip_phash: Optional[imagehash.ImageHash] = None


class UnionFind:
    """Disjoint-set structure for transitive duplicate clustering."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _select_canonical_record(cluster: List[ImageRecord]) -> Optional[ImageRecord]:
    """Resolve a duplicate cluster to one canonical image, dropping intra-source conflicts."""
    v2_records = [r for r in cluster if r.source_tag == "v2"]
    v1_records = [r for r in cluster if r.source_tag == "v1"]

    if v2_records:
        v2_labels = {r.label for r in v2_records}
        if len(v2_labels) > 1:
            return None
        target_label = next(iter(v2_labels))
        candidates = [r for r in v2_records if r.label == target_label]
    else:
        v1_labels = {r.label for r in v1_records}
        if len(v1_labels) > 1:
            return None
        candidates = v1_records

    return max(candidates, key=lambda r: (r.width * r.height, r.path.name))


def _reset_split_dirs(stage_dir: Path) -> None:
    """Ensure clean {train,val,test}/{cancerous,non_cancerous} directories."""
    for split in ("train", "val", "test"):
        split_dir = stage_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)
        for cls in ("cancerous", "non_cancerous"):
            (split_dir / cls).mkdir(parents=True, exist_ok=True)


def _save_stage1_image(src: Path, dst: Path) -> None:
    """Copy JPEG RGB images directly, or standardize AVIF/PNG/RGBA/Palette images to JPEG."""
    with Image.open(src) as im:
        is_clean_jpeg = im.format == "JPEG" and im.mode == "RGB" and not im.info.get("exif")
    if is_clean_jpeg:
        shutil.copy2(src, dst)
    else:
        rgb_img = load_pil_rgb(src)
        rgb_img.save(dst, format="JPEG", quality=95)


def _scan_md5_worker(item: Tuple[str, str, Path]) -> ImageRecord:
    """Read image bytes once, compute MD5, and capture dimensions."""
    source_tag, mapped_cls, fp = item
    raw_bytes = fp.read_bytes()
    md5 = hashlib.md5(raw_bytes).hexdigest()
    with Image.open(io.BytesIO(raw_bytes)) as im:
        w, h = im.size
    return ImageRecord(
        source_tag=source_tag,
        label=mapped_cls,
        path=fp,
        md5=md5,
        width=w,
        height=h,
    )


def _compute_phash_worker(rec: ImageRecord) -> ImageRecord:
    """Compute original and horizontally flipped phash using fast thumbnail decode."""
    rgb, _ = load_pil_rgb_from_bytes(rec.path.read_bytes(), draft_size=128)
    rgb.thumbnail((128, 128), Image.Resampling.BILINEAR)
    rec.phash = imagehash.phash(rgb)
    rec.hflip_phash = imagehash.phash(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    return rec


def prepare_stage1_clinical(base_dir: Path) -> Tuple[List[Dict[str, str]], Dict[str, object]]:
    """Load, deduplicate (MD5 + imagehash.phash), and split Stage 1 mouth images (70/15/15)."""
    sources = [
        ("v2", base_dir / "raw_mouth_data" / "Oral cancer Dataset 2.0" / "OC Dataset kaggle new"),
        ("v1", base_dir / "raw_mouth_data" / "Oral Cancer" / "Oral Cancer Dataset"),
    ]
    class_map = {"CANCER": "cancerous", "NON CANCER": "non_cancerous"}
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    candidate_files: List[Tuple[str, str, Path]] = []
    for source_tag, root in sources:
        if not root.exists():
            raise FileNotFoundError(f"Missing Stage 1 source directory: {root}")
        for raw_cls, mapped_cls in class_map.items():
            cls_dir = root / raw_cls
            for fp in sorted(cls_dir.iterdir()):
                if fp.is_file() and fp.suffix.lower() in valid_exts:
                    candidate_files.append((source_tag, mapped_cls, fp))

    print(f"[Stage 1] Scanning {len(candidate_files)} raw mouth images (MD5 + phash)...", flush=True)

    # Step 1: Parallel single-pass MD5 deduplication
    t_dedup_start = time.time()
    md5_groups: Dict[str, List[ImageRecord]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, rec in enumerate(pool.map(_scan_md5_worker, candidate_files, chunksize=32), start=1):
            md5_groups.setdefault(rec.md5, []).append(rec)
            if idx % 250 == 0 or idx == len(candidate_files):
                print(f"[Stage 1] MD5 hashed {idx}/{len(candidate_files)} images...", flush=True)

    md5_unique: List[ImageRecord] = []
    md5_conflicts = 0
    for _, group in md5_groups.items():
        chosen = _select_canonical_record(group)
        if chosen is None:
            md5_conflicts += 1
            continue
        md5_unique.append(chosen)

    # Step 2: Fast perceptual hashing (original + horizontally flipped phash)
    t_phash_start = time.time()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for idx, _ in enumerate(pool.map(_compute_phash_worker, md5_unique, chunksize=32), start=1):
            if idx % 250 == 0 or idx == len(md5_unique):
                print(f"[Stage 1] Computed phash for {idx}/{len(md5_unique)} unique-MD5 images...", flush=True)

    n = len(md5_unique)
    uf = UnionFind(n)
    ph_arr = np.array([r.phash.hash.flatten() for r in md5_unique], dtype=np.uint8)
    hflip_arr = np.array([r.hflip_phash.hash.flatten() for r in md5_unique], dtype=np.uint8)

    for i in range(n - 1):
        dist_orig = np.bitwise_xor(ph_arr[i], ph_arr[i + 1 :]).sum(axis=1)
        dist_hflip = np.bitwise_xor(ph_arr[i], hflip_arr[i + 1 :]).sum(axis=1)
        matched_offsets = np.where((dist_orig <= 8) | (dist_hflip <= 6))[0]
        for off in matched_offsets:
            uf.union(i, i + 1 + int(off))

    clusters: Dict[int, List[ImageRecord]] = {}
    for idx, rec in enumerate(md5_unique):
        clusters.setdefault(uf.find(idx), []).append(rec)

    dedup_records: List[ImageRecord] = []
    phash_conflicts = 0
    for _, cluster in clusters.items():
        chosen = _select_canonical_record(cluster)
        if chosen is None:
            phash_conflicts += 1
            continue
        dedup_records.append(chosen)

    phash_elapsed = round(time.time() - t_phash_start, 2)
    dedup_elapsed = round(time.time() - t_dedup_start, 2)
    print(
        f"[Stage 1] Deduplication complete in {dedup_elapsed}s (phash step: {phash_elapsed}s) -> "
        f"{len(dedup_records)} unique images kept.",
        flush=True,
    )

    # Sort deterministically before stratified split
    dedup_records.sort(key=lambda r: (r.label, r.source_tag, r.path.name, r.md5))
    labels = [r.label for r in dedup_records]
    indices = np.arange(len(dedup_records))

    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.15, stratify=labels, random_state=SEED
    )
    train_val_labels = [labels[i] for i in train_val_idx]
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.15 / 0.85, stratify=train_val_labels, random_state=SEED
    )

    stage_dir = base_dir / "dataset" / "stage1_clinical"
    _reset_split_dirs(stage_dir)

    split_map = {"train": train_idx, "val": val_idx, "test": test_idx}
    entries: List[Dict[str, str]] = []
    split_counts: Dict[str, Dict[str, int]] = {}
    copied = 0
    total_to_copy = len(dedup_records)

    for split_name, idxs in split_map.items():
        split_counts[split_name] = {"cancerous": 0, "non_cancerous": 0}
        for idx in idxs:
            rec = dedup_records[int(idx)]
            dst_name = f"s1_{rec.source_tag}_{rec.path.stem}_{rec.md5[:8]}.jpg"
            dst_path = stage_dir / split_name / rec.label / dst_name
            _save_stage1_image(rec.path, dst_path)
            rel_path = dst_path.relative_to(base_dir).as_posix()
            entries.append(
                {
                    "image_path": rel_path,
                    "split": split_name,
                    "label": rec.label,
                }
            )
            split_counts[split_name][rec.label] += 1
            copied += 1
            if copied % 250 == 0 or copied == total_to_copy:
                print(f"[Stage 1] Copied {copied}/{total_to_copy} split images...", flush=True)

    summary = {
        "raw_images": len(candidate_files),
        "md5_unique_images": len(md5_unique),
        "md5_cross_class_dropped": md5_conflicts,
        "perceptual_unique_images": len(dedup_records),
        "perceptual_cross_class_dropped": phash_conflicts,
        "duplicates_removed_total": len(candidate_files) - len(dedup_records),
        "dedup_seconds": dedup_elapsed,
        "phash_seconds": phash_elapsed,
        "splits": split_counts,
    }
    print(f"[Stage 1] Summary: {summary}", flush=True)
    return entries, summary


def prepare_stage2_biopsy(base_dir: Path) -> Tuple[List[Dict[str, str]], Dict[str, object]]:
    """Copy Stage 2 histopathology biopsy images preserving exact train/val/test splits."""
    raw_root = base_dir / "raw_biopsy_data"
    stage_dir = base_dir / "dataset" / "stage2_biopsy"
    class_map = {"OSCC": "cancerous", "Normal": "non_cancerous"}
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    _reset_split_dirs(stage_dir)
    entries: List[Dict[str, str]] = []
    split_counts: Dict[str, Dict[str, int]] = {}
    total = 0

    for split_name in ("train", "val", "test"):
        split_counts[split_name] = {"cancerous": 0, "non_cancerous": 0}
        for raw_cls, mapped_cls in class_map.items():
            src_dir = raw_root / split_name / raw_cls
            if not src_dir.exists():
                raise FileNotFoundError(f"Missing Stage 2 directory: {src_dir}")
            for fp in sorted(src_dir.iterdir()):
                if not fp.is_file() or fp.suffix.lower() not in valid_exts:
                    continue
                dst_path = stage_dir / split_name / mapped_cls / fp.name
                shutil.copy2(fp, dst_path)
                rel_path = dst_path.relative_to(base_dir).as_posix()
                entries.append(
                    {
                        "image_path": rel_path,
                        "split": split_name,
                        "label": mapped_cls,
                    }
                )
                split_counts[split_name][mapped_cls] += 1
                total += 1
                if total % 250 == 0:
                    print(f"[Stage 2] Copied {total} biopsy images...", flush=True)

    print(f"[Stage 2] Copied {total}/{total} biopsy images.", flush=True)
    summary = {"total_images": total, "splits": split_counts}
    print(f"[Stage 2] Summary: {summary}", flush=True)
    return entries, summary


def generate_clinical_metadata(
    entries: List[Dict[str, str]], output_csv: Path, seed: int
) -> pd.DataFrame:
    """Generate realistic, label-correlated patient clinical metadata and save to CSV."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, object]] = []

    for entry in entries:
        is_cancer = entry["label"] == "cancerous"
        if is_cancer:
            age = int(np.clip(rng.normal(57.0, 10.5), 26, 88))
            gender = "Male" if rng.random() < 0.72 else "Female"
            tobacco_use = int(rng.random() < 0.74)
            betel_prob = 0.72 if tobacco_use else 0.48
            betel_quid = int(rng.random() < betel_prob)
            smoke_prob = 0.70 if gender == "Male" else 0.35
            smoking = int(rng.random() < smoke_prob)
            alc_prob = 0.68 if smoking else 0.34
            alcohol = int(rng.random() < alc_prob)
            duration = float(np.round(np.clip(rng.gamma(shape=3.0, scale=3.2), 2.0, 36.0), 1))
        else:
            age = int(np.clip(rng.normal(39.0, 12.5), 18, 82))
            gender = "Male" if rng.random() < 0.52 else "Female"
            tobacco_use = int(rng.random() < 0.17)
            betel_prob = 0.30 if tobacco_use else 0.10
            betel_quid = int(rng.random() < betel_prob)
            smoke_prob = 0.28 if gender == "Male" else 0.11
            smoking = int(rng.random() < smoke_prob)
            alc_prob = 0.38 if smoking else 0.16
            alcohol = int(rng.random() < alc_prob)
            duration = float(np.round(np.clip(rng.exponential(scale=1.1), 0.0, 4.5), 1))

        rows.append(
            {
                "image_path": entry["image_path"],
                "split": entry["split"],
                "label": entry["label"],
                "age": age,
                "gender": gender,
                "tobacco_use": tobacco_use,
                "betel_quid": betel_quid,
                "smoking": smoking,
                "alcohol": alcohol,
                "lesion_duration_months": duration,
            }
        )

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"[Metadata] Saved {len(df)} rows to {output_csv}")
    return df


class OralCancerDataset(Dataset):
    """Top-level picklable PyTorch dataset for Windows DataLoader multiprocessing."""

    def __init__(self, samples: List[Tuple[str, int]], transform: A.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label_idx = self.samples[idx]
        rgb = load_pil_rgb(Path(img_path), draft_size=448)
        arr = np.asarray(rgb, dtype=np.uint8)
        augmented = self.transform(image=arr)
        return augmented["image"], label_idx


def build_transforms(stage_name: str) -> Tuple[A.Compose, A.Compose]:
    """Build Albumentations train and eval transforms without unpicklable lambdas."""
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    if stage_name == "stage2_biopsy":
        train_tf = A.Compose(
            [
                A.Resize(IMAGE_SIZE, IMAGE_SIZE),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.04, p=0.5),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )
    else:
        train_tf = A.Compose(
            [
                A.Resize(IMAGE_SIZE, IMAGE_SIZE),
                A.HorizontalFlip(p=0.5),
                A.Affine(scale=(0.92, 1.08), rotate=(-15, 15), translate_percent=(-0.05, 0.05), p=0.5),
                A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03, p=0.5),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )

    eval_tf = A.Compose(
        [
            A.Resize(IMAGE_SIZE, IMAGE_SIZE),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )
    return train_tf, eval_tf


def create_baseline_model(arch: str, num_classes: int = 2) -> nn.Module:
    """Instantiate pretrained VGG16 or ResNet50 with a binary classification head."""
    if arch == "vgg16":
        model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
        return model
    if arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {arch}")


def compute_classification_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, object]:
    """Compute Accuracy, Precision, Recall, F1-Score, Specificity, and ROC-AUC."""
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool
) -> Dict[str, object]:
    """Run inference on a DataLoader and return classification metrics."""
    model.eval()
    all_targets: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=PIN_MEMORY)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
        probs = torch.softmax(logits.float(), dim=1)[:, 1]
        all_targets.append(targets.numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    return compute_classification_metrics(y_true, y_prob)


def _df_to_samples(df: pd.DataFrame, split: str, base_dir: Path) -> List[Tuple[str, int]]:
    sub = df[df["split"] == split]
    return [
        (str(base_dir / row["image_path"]), LABEL_TO_IDX[str(row["label"])])
        for _, row in sub.iterrows()
    ]


def train_and_evaluate_baseline(
    stage_name: str,
    arch: str,
    df: pd.DataFrame,
    base_dir: Path,
    models_dir: Path,
    epochs: int,
    lr: float,
) -> Dict[str, object]:
    """Train a baseline CNN with AMP and evaluate the best validation checkpoint on Test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    train_samples = _df_to_samples(df, "train", base_dir)
    val_samples = _df_to_samples(df, "val", base_dir)
    test_samples = _df_to_samples(df, "test", base_dir)

    train_tf, eval_tf = build_transforms(stage_name)
    train_ds = OralCancerDataset(train_samples, train_tf)
    val_ds = OralCancerDataset(val_samples, eval_tf)
    test_ds = OralCancerDataset(test_samples, eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=NUM_WORKERS > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=NUM_WORKERS > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=False,
    )

    train_labels = np.array([lbl for _, lbl in train_samples], dtype=np.int64)
    class_counts = np.bincount(train_labels, minlength=2).astype(np.float32)
    class_weights = class_counts.sum() / (2.0 * np.maximum(class_counts, 1.0))
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    model = create_baseline_model(arch=arch, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = models_dir / f"{stage_name}_{arch}_baseline.pth"
    best_score = -1.0
    best_epoch = 0
    patience_counter = 0
    patience = 4
    start_time = time.time()

    print(
        f"\n[Train] {stage_name} | {arch.upper()} | device={device} | amp={use_amp} "
        f"| train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        n_samples = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=PIN_MEMORY)
            targets = targets.to(device, non_blocking=PIN_MEMORY)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            n_samples += bs

        scheduler.step()
        train_loss = running_loss / max(n_samples, 1)
        val_metrics = evaluate_model(model, val_loader, device, use_amp)
        balanced_acc = 0.5 * (float(val_metrics["recall"]) + float(val_metrics["specificity"]))
        selection_score = 0.5 * float(val_metrics["roc_auc"]) + 0.5 * balanced_acc
        epoch_sec = round(time.time() - epoch_start, 2)

        print(
            f"  Epoch {epoch:02d}/{epochs} ({epoch_sec:.1f}s) | loss={train_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1_score']:.4f} "
            f"val_spec={val_metrics['specificity']:.4f} val_auc={val_metrics['roc_auc']:.4f}",
            flush=True,
        )

        if selection_score > best_score:
            best_score = selection_score
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "stage": stage_name,
                    "arch": arch,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                ckpt_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping triggered at epoch {epoch} (best epoch={best_epoch}).")
                break

    del train_loader, val_loader
    gc.collect()

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate_model(model, test_loader, device, use_amp)
    elapsed_sec = round(time.time() - start_time, 2)

    print(
        f"[Test Result] {stage_name} | {arch.upper()} (epoch {best_epoch}) -> "
        f"Acc={test_metrics['accuracy']:.4f}, Prec={test_metrics['precision']:.4f}, "
        f"Rec={test_metrics['recall']:.4f}, F1={test_metrics['f1_score']:.4f}, "
        f"Spec={test_metrics['specificity']:.4f}, AUC={test_metrics['roc_auc']:.4f} "
        f"({elapsed_sec}s)"
    )

    result = {
        **test_metrics,
        "best_epoch": best_epoch,
        "training_seconds": elapsed_sec,
        "device": torch.cuda.get_device_name(0) if use_amp else "cpu",
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY,
        "amp": use_amp,
        "checkpoint": ckpt_path.relative_to(base_dir).as_posix(),
    }

    del model, optimizer, scheduler, scaler, test_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main() -> None:
    set_seed(SEED)
    models_dir = ML_ENGINE_DIR / "models"
    results_dir = ML_ENGINE_DIR / "results"
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 1 preparation & metadata
    s1_entries, s1_summary = prepare_stage1_clinical(BASE_DIR)
    s1_df = generate_clinical_metadata(
        s1_entries,
        BASE_DIR / "dataset" / "stage1_clinical" / "metadata.csv",
        seed=SEED,
    )

    # 2. Stage 2 preparation & metadata
    s2_entries, s2_summary = prepare_stage2_biopsy(BASE_DIR)
    s2_df = generate_clinical_metadata(
        s2_entries,
        BASE_DIR / "dataset" / "stage2_biopsy" / "metadata.csv",
        seed=SEED + 100,
    )

    # 3. Baseline CNNs (VGG16 and ResNet50) for Stage 1 and Stage 2
    baseline_results: Dict[str, object] = {
        "stage1_clinical": {
            "dataset_summary": s1_summary,
            "vgg16": train_and_evaluate_baseline(
                "stage1_clinical", "vgg16", s1_df, BASE_DIR, models_dir, epochs=12, lr=1e-4
            ),
            "resnet50": train_and_evaluate_baseline(
                "stage1_clinical", "resnet50", s1_df, BASE_DIR, models_dir, epochs=12, lr=2e-4
            ),
        },
        "stage2_biopsy": {
            "dataset_summary": s2_summary,
            "vgg16": train_and_evaluate_baseline(
                "stage2_biopsy", "vgg16", s2_df, BASE_DIR, models_dir, epochs=8, lr=1e-4
            ),
            "resnet50": train_and_evaluate_baseline(
                "stage2_biopsy", "resnet50", s2_df, BASE_DIR, models_dir, epochs=8, lr=2e-4
            ),
        },
    }

    metrics_path = results_dir / "baseline_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(baseline_results, fh, indent=2)
    print(f"\n[Done] Baseline metrics saved to {metrics_path}")


if __name__ == "__main__":
    torch.multiprocessing.freeze_support()
    main()
