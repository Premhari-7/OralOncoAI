"""Deterministic, unified image loading, stain normalization, and TTA preprocessing."""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

# Canonical H&E reference optical-density vectors & max concentrations (Macenko)
_HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]], dtype=np.float32)
_MAX_C_REF = np.array([1.9705, 1.0308], dtype=np.float32)

# Default clean Stage 2 train Reinhard LAB statistics (overridden cleanly from train split)
DEFAULT_REINHARD_STATS: Dict[str, Tuple[float, float, float]] = {
    "mean": (145.0965, 145.2004, 100.4708),
    "std": (44.872, 9.4017, 10.9784),
}


def load_rgb_full(image_path: Path) -> np.ndarray:
    """Load an image at full resolution as uint8 RGB without JPEG draft downscaling."""
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("P", "PA"):
            im = im.convert("RGBA")
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            rgb = bg
        else:
            rgb = im.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def resize_rgb_high_quality(rgb_uint8: np.ndarray, target_size: int) -> np.ndarray:
    """Resize uint8 RGB cleanly using INTER_AREA for downscaling and INTER_CUBIC for upscaling."""
    h, w = rgb_uint8.shape[:2]
    if h == target_size and w == target_size:
        return rgb_uint8.copy()
    if h >= target_size and w >= target_size:
        interp = cv2.INTER_AREA
    elif h <= target_size and w <= target_size:
        interp = cv2.INTER_CUBIC
    else:
        interp = cv2.INTER_AREA
    return cv2.resize(rgb_uint8, (target_size, target_size), interpolation=interp)


def apply_lab_clahe(
    rgb_uint8: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)
) -> np.ndarray:
    """Apply CLAHE on L-channel in CIE LAB color space."""
    lab = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def apply_legacy_macenko_clahe(
    rgb_uint8: np.ndarray, io_val: float = 240.0, alpha: float = 1.0, beta: float = 0.15
) -> np.ndarray:
    """Legacy Macenko + CLAHE clipLimit=2.0 kept solely for controlled visual ablation."""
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

    return apply_lab_clahe(norm_img, clip_limit=2.0)


def apply_macenko_fixed(
    rgb_uint8: np.ndarray, io_val: float = 255.0, alpha: float = 1.0, beta: float = 0.15
) -> np.ndarray:
    """Sign-canonicalized, tissue-masked Macenko H&E normalization without post-CLAHE saturation."""
    img = rgb_uint8.astype(np.float32)
    h, w, _ = img.shape
    pixels = img.reshape(-1, 3)

    od = -np.log((pixels + 1.0) / io_val)
    tissue_mask = np.all(od >= beta, axis=1)
    od_hat = od[tissue_mask]

    if od_hat.shape[0] < 64:
        return rgb_uint8.copy()

    try:
        cov = np.cov(od_hat.T)
        _, eigvecs = np.linalg.eigh(cov)
        top2 = eigvecs[:, 1:3].copy()
        # Canonicalize eigenvector sign so both basis directions sit consistently in positive OD
        for col_idx in range(2):
            if np.sum(top2[:, col_idx]) < 0.0:
                top2[:, col_idx] *= -1.0

        that = od_hat @ top2
        phi = np.arctan2(that[:, 1], that[:, 0])

        min_phi = np.percentile(phi, alpha)
        max_phi = np.percentile(phi, 100.0 - alpha)
        v_min = top2 @ np.array([np.cos(min_phi), np.sin(min_phi)], dtype=np.float32)
        v_max = top2 @ np.array([np.cos(max_phi), np.sin(max_phi)], dtype=np.float32)

        if np.sum(v_min) < 0.0:
            v_min = -v_min
        if np.sum(v_max) < 0.0:
            v_max = -v_max

        v_min_norm = v_min / max(float(np.linalg.norm(v_min)), 1e-6)
        v_max_norm = v_max / max(float(np.linalg.norm(v_max)), 1e-6)

        if (v_min_norm[0] - v_min_norm[2]) > (v_max_norm[0] - v_max_norm[2]):
            he = np.stack([v_min_norm, v_max_norm], axis=1)
        else:
            he = np.stack([v_max_norm, v_min_norm], axis=1)

        c, _, _, _ = np.linalg.lstsq(he, od.T, rcond=None)
        c = np.maximum(c, 0.0)

        # Compute 99th percentile concentration strictly over tissue pixels
        c_tissue = c[:, tissue_mask]
        max_c = np.percentile(c_tissue, 99.0, axis=1)
        max_c = np.maximum(max_c, 0.25)
        scale = np.clip(_MAX_C_REF / max_c, 0.55, 1.85)
        c_norm = c * scale[:, None]

        reconstructed = io_val * np.exp(-(_HE_REF @ c_norm))
        reconstructed = np.clip(reconstructed.T.reshape(h, w, 3), 0.0, 255.0)
        return reconstructed.astype(np.uint8)
    except np.linalg.LinAlgError:
        return rgb_uint8.copy()


def compute_reinhard_stats_from_paths(paths: Sequence[Path], max_samples: int = 250) -> Dict[str, List[float]]:
    """Compute tissue-masked LAB channel means and stds strictly from clean training slides."""
    means = []
    stds = []
    step = max(1, len(paths) // max_samples)
    for fp in paths[::step][:max_samples]:
        rgb = resize_rgb_high_quality(load_rgb_full(fp), 224)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        tissue = lab[:, :, 0] < 228.0
        vals = lab[tissue] if np.sum(tissue) >= 64 else lab.reshape(-1, 3)
        means.append(vals.mean(axis=0))
        stds.append(np.maximum(vals.std(axis=0), 1.0))
    return {
        "mean": [round(float(x), 4) for x in np.mean(means, axis=0)],
        "std": [round(float(x), 4) for x in np.mean(stds, axis=0)],
    }


def apply_reinhard_norm(
    rgb_uint8: np.ndarray, reinhard_stats: Optional[Dict[str, Sequence[float]]] = None
) -> np.ndarray:
    """Apply tissue-masked Reinhard LAB color transfer preserving clean white glass."""
    stats = reinhard_stats or DEFAULT_REINHARD_STATS
    ref_mean = np.asarray(stats["mean"], dtype=np.float32)
    ref_std = np.asarray(stats["std"], dtype=np.float32)

    lab = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2LAB).astype(np.float32)
    tissue = lab[:, :, 0] < 228.0
    if np.sum(tissue) < 64:
        return rgb_uint8.copy()
    src_vals = lab[tissue]
    src_mean = src_vals.mean(axis=0)
    src_std = np.maximum(src_vals.std(axis=0), 1e-3)
    scale = np.clip(ref_std / src_std, 0.65, 1.55)
    # Apply only on chromatic + tissue luminance, gently preserving background whites
    shifted = (lab - src_mean) * scale + ref_mean
    bg_alpha = np.clip((242.0 - lab[:, :, 0]) / 20.0, 0.0, 1.0)[..., None]
    out_lab = bg_alpha * shifted + (1.0 - bg_alpha) * lab
    out_lab = np.clip(out_lab, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)


def apply_controlled_gamma_clahe(
    rgb_uint8: np.ndarray, gamma: float = 1.05, clip_limit: float = 1.2
) -> np.ndarray:
    """Apply subtle highlight-safe gamma shaping followed by gentle LAB CLAHE."""
    lut = np.array(
        [((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8
    )
    gamma_rgb = cv2.LUT(rgb_uint8, lut)
    return apply_lab_clahe(gamma_rgb, clip_limit=clip_limit)


def preprocess_rgb_array(
    rgb_uint8: np.ndarray,
    preproc_mode: str,
    target_size: int = 224,
    reinhard_stats: Optional[Dict[str, Sequence[float]]] = None,
) -> np.ndarray:
    """Unified deterministic preprocessing shared identically across train, val, test, and API."""
    resized = resize_rgb_high_quality(rgb_uint8, target_size=target_size)
    if preproc_mode == "raw_rgb":
        return resized
    if preproc_mode == "lab_clahe_20":
        return apply_lab_clahe(resized, clip_limit=2.0)
    if preproc_mode == "lab_clahe_08":
        return apply_lab_clahe(resized, clip_limit=0.8)
    if preproc_mode == "lab_clahe_12":
        return apply_lab_clahe(resized, clip_limit=1.2)
    if preproc_mode == "lab_clahe_16":
        return apply_lab_clahe(resized, clip_limit=1.6)
    if preproc_mode == "legacy_macenko_clahe":
        return apply_legacy_macenko_clahe(resized)
    if preproc_mode == "macenko_fixed":
        return apply_macenko_fixed(resized)
    if preproc_mode == "macenko_fixed_clahe12":
        return apply_lab_clahe(apply_macenko_fixed(resized), clip_limit=1.2)
    if preproc_mode == "reinhard_norm":
        return apply_reinhard_norm(resized, reinhard_stats=reinhard_stats)
    if preproc_mode == "gamma_clahe_12":
        return apply_controlled_gamma_clahe(resized, gamma=1.05, clip_limit=1.2)
    raise ValueError(f"Unsupported preprocessing mode: {preproc_mode}")


def load_and_preprocess_path(
    image_path: Path,
    preproc_mode: str,
    target_size: int = 224,
    reinhard_stats: Optional[Dict[str, Sequence[float]]] = None,
) -> np.ndarray:
    """Load an image file cleanly at native resolution and preprocess deterministically."""
    full_rgb = load_rgb_full(image_path)
    return preprocess_rgb_array(
        full_rgb,
        preproc_mode=preproc_mode,
        target_size=target_size,
        reinhard_stats=reinhard_stats,
    )


def _center_crop_resize(rgb_uint8: np.ndarray, scale: float) -> np.ndarray:
    h, w = rgb_uint8.shape[:2]
    if scale >= 0.999:
        return rgb_uint8.copy()
    ch, cw = max(int(round(h * scale)), 1), max(int(round(w * scale)), 1)
    y0 = max((h - ch) // 2, 0)
    x0 = max((w - cw) // 2, 0)
    cropped = rgb_uint8[y0 : y0 + ch, x0 : x0 + cw]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def generate_tta_views(
    proc_rgb: np.ndarray, tta_mode: str = "6view"
) -> Tuple[List[np.ndarray], List[str]]:
    """Generate deterministic test-time augmentation views ('single', '4view', or '6view')."""
    if tta_mode == "single":
        return [proc_rgb], ["original"]
    if tta_mode == "2view":
        return [proc_rgb, np.fliplr(proc_rgb).copy()], ["original", "horizontal_flip"]
    if tta_mode == "4view_cons":
        crop96 = _center_crop_resize(proc_rgb, 0.96)
        return (
            [proc_rgb, np.fliplr(proc_rgb).copy(), crop96, np.fliplr(crop96).copy()],
            ["original", "horizontal_flip", "crop_096", "crop_096_hflip"],
        )
    if tta_mode == "4view":
        views = [
            proc_rgb,
            np.fliplr(proc_rgb).copy(),
            _center_crop_resize(proc_rgb, 0.92),
            cv2.convertScaleAbs(proc_rgb, alpha=1.08, beta=4),
        ]
        names = ["original", "horizontal_flip", "center_crop_92", "mild_contrast"]
        return views, names
    if tta_mode == "6view":
        views: List[np.ndarray] = []
        names: List[str] = []
        for tag, scale in (("100", 1.0), ("094", 0.94), ("088", 0.88)):
            crop = _center_crop_resize(proc_rgb, scale)
            views.append(crop)
            names.append(f"crop_{tag}")
            views.append(np.fliplr(crop).copy())
            names.append(f"crop_{tag}_hflip")
        return views, names
    raise ValueError(f"Unsupported TTA mode: {tta_mode}")
