"""Clean dataset loading, MD5 + perceptual deduplication, and contradiction filtering."""

import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import imagehash
import numpy as np
from PIL import Image, ImageOps


LABEL_TO_IDX = {"non_cancerous": 0, "cancerous": 1}
IDX_TO_LABEL = {0: "non_cancerous", 1: "cancerous"}
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class SplitItem:
    path: Path
    label_idx: int
    split: str
    md5: str
    phash_bits: np.ndarray
    hflip_bits: np.ndarray
    is_aug_tile: bool


def _hash_worker(args: Tuple[Path, int, str]) -> SplitItem:
    fp, label_idx, split_name = args
    raw = fp.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    with Image.open(fp) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im_small = im.resize((128, 128), Image.Resampling.BILINEAR)
        ph = imagehash.phash(im_small).hash.flatten().astype(np.uint8)
        hf = imagehash.phash(im_small.transpose(Image.Transpose.FLIP_LEFT_RIGHT)).hash.flatten().astype(np.uint8)
    is_aug = fp.name.startswith("aug_")
    return SplitItem(
        path=fp,
        label_idx=label_idx,
        split=split_name,
        md5=md5,
        phash_bits=ph,
        hflip_bits=hf,
        is_aug_tile=is_aug,
    )


def _scan_stage_items(stage_dir: Path) -> Dict[str, List[SplitItem]]:
    cache_path = stage_dir.parent.parent / "ml_engine" / ".cache" / f"hashes_{stage_dir.name}.json"
    tasks: List[Tuple[Path, int, str]] = []
    for split_name in ("train", "val", "test"):
        for cls_name, cls_idx in LABEL_TO_IDX.items():
            cls_dir = stage_dir / split_name / cls_name
            if not cls_dir.exists():
                raise FileNotFoundError(f"Missing directory: {cls_dir}")
            for fp in sorted(cls_dir.iterdir()):
                if fp.is_file() and fp.suffix.lower() in VALID_EXTS:
                    tasks.append((fp, cls_idx, split_name))

    cached_map: Dict[str, Dict[str, object]] = {}
    if cache_path.exists():
        import json as _json
        try:
            cached_map = _json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached_map = {}

    if len(cached_map) == len(tasks) and all(str(fp) in cached_map for fp, _, _ in tasks):
        grouped: Dict[str, List[SplitItem]] = {"train": [], "val": [], "test": []}
        for fp, cls_idx, split_name in tasks:
            rec = cached_map[str(fp)]
            grouped[split_name].append(
                SplitItem(
                    path=fp,
                    label_idx=cls_idx,
                    split=split_name,
                    md5=str(rec["md5"]),
                    phash_bits=np.asarray(rec["ph"], dtype=np.uint8),
                    hflip_bits=np.asarray(rec["hf"], dtype=np.uint8),
                    is_aug_tile=fp.name.startswith("aug_"),
                )
            )
        return grouped

    grouped: Dict[str, List[SplitItem]] = {"train": [], "val": [], "test": []}
    to_save: Dict[str, Dict[str, object]] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for item in pool.map(_hash_worker, tasks, chunksize=32):
            grouped[item.split].append(item)
            to_save[str(item.path)] = {
                "md5": item.md5,
                "ph": item.phash_bits.tolist(),
                "hf": item.hflip_bits.tolist(),
            }
    import json as _json
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(_json.dumps(to_save), encoding="utf-8")
    return grouped


def load_stage_splits(
    stage_name: str,
    base_dir: Path,
    sanitize_train: bool = True,
    cross_split_phash_thresh: int = 8,
    within_train_cross_label_phash_thresh: int = 4,
) -> Tuple[Dict[str, Dict[str, List]], Dict[str, object]]:
    """Load untouched val/test splits and MD5+pHash-sanitized train split."""
    stage_dir = base_dir / "dataset" / stage_name
    grouped = _scan_stage_items(stage_dir)
    raw_train = grouped["train"]
    val_items = grouped["val"]
    test_items = grouped["test"]

    protected = val_items + test_items
    protected_md5s = {it.md5 for it in protected}

    # Stack protected hashes for vectorized Hamming distance comparison
    prot_ph = np.stack([it.phash_bits for it in protected], axis=0)
    prot_hf = np.stack([it.hflip_bits for it in protected], axis=0)

    kept_after_md5: List[SplitItem] = []
    excl_md5 = 0
    excl_phash = 0

    for tr in raw_train:
        if tr.md5 in protected_md5s:
            excl_md5 += 1
            continue
        if sanitize_train and cross_split_phash_thresh >= 0:
            d1 = np.bitwise_xor(tr.phash_bits, prot_ph).sum(axis=1)
            d2 = np.bitwise_xor(tr.phash_bits, prot_hf).sum(axis=1)
            d3 = np.bitwise_xor(tr.hflip_bits, prot_ph).sum(axis=1)
            if (
                np.any(d1 <= cross_split_phash_thresh)
                or np.any(d2 <= cross_split_phash_thresh)
                or np.any(d3 <= cross_split_phash_thresh)
            ):
                excl_phash += 1
                continue
        kept_after_md5.append(tr)

    dropped_within_md5_cross_label = 0
    dedup_within_md5_same_label = 0
    dropped_within_phash_cross_label = 0

    if sanitize_train:
        by_md5: Dict[str, List[SplitItem]] = defaultdict(list)
        for it in kept_after_md5:
            by_md5[it.md5].append(it)

        dedup_train: List[SplitItem] = []
        for _, grp in by_md5.items():
            lbls = {g.label_idx for g in grp}
            if len(lbls) > 1:
                dropped_within_md5_cross_label += len(grp)
                continue
            # Prefer full non-aug slide if present, deterministic sorted order
            chosen = sorted(grp, key=lambda x: (1 if x.is_aug_tile else 0, x.path.name))[0]
            dedup_train.append(chosen)
            dedup_within_md5_same_label += len(grp) - 1

        # Remove within-train perceptual cross-labeled pairs (e.g. rotated/flipped contradicting tiles)
        if within_train_cross_label_phash_thresh >= 0 and len(dedup_train) > 1:
            n = len(dedup_train)
            tr_ph = np.stack([x.phash_bits for x in dedup_train], axis=0)
            tr_hf = np.stack([x.hflip_bits for x in dedup_train], axis=0)
            tr_lbl = np.array([x.label_idx for x in dedup_train], dtype=np.int64)
            bad_indices = set()
            for i in range(n - 1):
                d_o = np.bitwise_xor(tr_ph[i], tr_ph[i + 1 :]).sum(axis=1)
                d_h = np.bitwise_xor(tr_ph[i], tr_hf[i + 1 :]).sum(axis=1)
                diffs = np.where((d_o <= within_train_cross_label_phash_thresh) | (d_h <= within_train_cross_label_phash_thresh))[0]
                for off in diffs:
                    j = i + 1 + int(off)
                    if tr_lbl[i] != tr_lbl[j]:
                        bad_indices.add(i)
                        bad_indices.add(j)
            dropped_within_phash_cross_label = len(bad_indices)
            final_train = [it for idx, it in enumerate(dedup_train) if idx not in bad_indices]
        else:
            final_train = dedup_train
    else:
        final_train = kept_after_md5

    # Verify zero exact MD5 train-test overlap
    test_md5s = {it.md5 for it in test_items}
    train_md5s = {it.md5 for it in final_train}
    assert len(train_md5s & test_md5s) == 0, "Train/test exact MD5 overlap detected!"

    def _pack(items: Sequence[SplitItem]) -> Dict[str, List]:
        return {
            "paths": [it.path for it in items],
            "labels": [it.label_idx for it in items],
            "is_aug": [it.is_aug_tile for it in items],
        }

    splits = {
        "train": _pack(final_train),
        "val": _pack(val_items),
        "test": _pack(test_items),
    }

    audit = {
        "stage": stage_name,
        "sanitize_train": sanitize_train,
        "raw_train_count": len(raw_train),
        "excluded_val_test_md5": excl_md5,
        "excluded_val_test_phash": excl_phash,
        "dropped_within_train_cross_label_md5": dropped_within_md5_cross_label,
        "dedup_within_train_same_label_md5": dedup_within_md5_same_label,
        "dropped_within_train_cross_label_phash": dropped_within_phash_cross_label,
        "final_train_count": len(final_train),
        "train_pos": sum(splits["train"]["labels"]),
        "train_neg": len(final_train) - sum(splits["train"]["labels"]),
        "train_full_slides_pos": sum(1 for it in final_train if it.label_idx == 1 and not it.is_aug_tile),
        "train_full_slides_neg": sum(1 for it in final_train if it.label_idx == 0 and not it.is_aug_tile),
        "val_count": len(val_items),
        "val_pos": sum(splits["val"]["labels"]),
        "val_neg": len(val_items) - sum(splits["val"]["labels"]),
        "test_count": len(test_items),
        "test_pos": sum(splits["test"]["labels"]),
        "test_neg": len(test_items) - sum(splits["test"]["labels"]),
    }
    return splits, audit
