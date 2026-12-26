import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent.parent
ML_ENGINE_DIR = BASE_DIR / "ml_engine"
if str(ML_ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ML_ENGINE_DIR))

os.environ.setdefault("TORCH_HOME", str(ML_ENGINE_DIR / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(ML_ENGINE_DIR / ".cache" / "huggingface"))
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

DEFAULT_CENTROIDS_PATH = Path(
    os.environ.get(
        "OOD_CENTROIDS_PATH",
        str(BASE_DIR / "backend" / "config" / "ood_centroids.pt"),
    )
)
DATASET_DIR = BASE_DIR / "dataset"

STAGE_ALIASES = {
    "stage1": "stage1_clinical",
    "stage1_clinical": "stage1_clinical",
    "mouth": "stage1_clinical",
    "stage2": "stage2_biopsy",
    "stage2_biopsy": "stage2_biopsy",
    "biopsy": "stage2_biopsy",
}


def normalize_stage_name(stage: str) -> str:
    key = stage.strip().lower()
    if key not in STAGE_ALIASES:
        raise ValueError(f"Unsupported stage '{stage}'. Use 'stage1_clinical' or 'stage2_biopsy'.")
    return STAGE_ALIASES[key]


def decode_rgb_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded image bytes safely into a uint8 RGB numpy array."""
    import io

    with Image.open(io.BytesIO(image_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("P", "PA"):
            im = im.convert("RGBA")
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[3])
            return np.asarray(bg, dtype=np.uint8)
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


class ImageQualityAndOODGuard:
    """Image quality filter (blur/glare) and deep EfficientNetV2 cosine-similarity OOD gatekeeper."""

    def __init__(
        self,
        centroids_path: Path = DEFAULT_CENTROIDS_PATH,
        dataset_dir: Path = DATASET_DIR,
        max_samples_per_stage: int = 300,
        blur_threshold: float = 35.0,
        glare_threshold: float = 0.45,
        min_dimension: int = 64,
        max_aspect_ratio: float = 4.5,
    ) -> None:
        self.centroids_path = centroids_path
        self.dataset_dir = dataset_dir
        self.max_samples_per_stage = max_samples_per_stage
        self.blur_threshold = blur_threshold
        self.glare_threshold = glare_threshold
        self.min_dimension = min_dimension
        self.max_aspect_ratio = max_aspect_ratio
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.embedder = (
            timm.create_model("tf_efficientnetv2_s", pretrained=True, num_classes=0)
            .to(self.device)
            .eval()
        )
        data_cfg = timm.data.resolve_model_data_config(self.embedder)
        self.input_size = int(data_cfg["input_size"][-1])
        self.mean = np.array(data_cfg["mean"], dtype=np.float32)
        self.std = np.array(data_cfg["std"], dtype=np.float32)

        self.stage_stats: Dict[str, Dict[str, Any]] = {}
        self._load_or_build_centroids()

    def _preprocess_for_embedder(self, rgb_uint8: np.ndarray) -> torch.Tensor:
        resized = cv2.resize(
            rgb_uint8, (self.input_size, self.input_size), interpolation=cv2.INTER_CUBIC
        )
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
        return tensor

    @torch.no_grad()
    def _extract_embedding(self, rgb_uint8: np.ndarray) -> torch.Tensor:
        tensor = self._preprocess_for_embedder(rgb_uint8).to(self.device)
        feat = self.embedder(tensor)
        return F.normalize(feat.float(), p=2, dim=1).squeeze(0).cpu()

    @torch.no_grad()
    def _extract_batch_embeddings(self, paths: List[Path], batch_size: int = 32) -> torch.Tensor:
        all_embs: List[torch.Tensor] = []
        for idx in range(0, len(paths), batch_size):
            batch_tensors: List[torch.Tensor] = []
            for fp in paths[idx : idx + batch_size]:
                rgb = decode_rgb_from_bytes(fp.read_bytes())
                batch_tensors.append(self._preprocess_for_embedder(rgb).squeeze(0))
            batch = torch.stack(batch_tensors, dim=0).to(self.device)
            feats = self.embedder(batch)
            all_embs.append(F.normalize(feats.float(), p=2, dim=1).cpu())
        return torch.cat(all_embs, dim=0)

    def _sample_stage_train_paths(self, stage_name: str) -> List[Path]:
        from dataset_utils import load_stage_splits

        splits, _ = load_stage_splits(
            stage_name=stage_name,
            base_dir=BASE_DIR,
            sanitize_train=True,
            cross_split_phash_thresh=8,
            within_train_cross_label_phash_thresh=6,
        )
        per_cls_limit = self.max_samples_per_stage // 2
        rng = np.random.default_rng(42)
        sampled: List[Path] = []
        tr_paths = splits["train"]["paths"]
        tr_labels = splits["train"]["labels"]
        for cls_idx in (1, 0):
            files = [p for p, l in zip(tr_paths, tr_labels) if l == cls_idx]
            if len(files) <= per_cls_limit:
                sampled.extend(files)
            else:
                non_aug = [p for p in files if not p.name.startswith("aug_")]
                aug = [p for p in files if p.name.startswith("aug_")]
                if non_aug and aug:
                    n_orig = min(len(non_aug), int(per_cls_limit * 0.7))
                    n_aug = min(len(aug), per_cls_limit - n_orig)
                    idx_o = rng.choice(len(non_aug), size=n_orig, replace=False)
                    idx_a = rng.choice(len(aug), size=n_aug, replace=False)
                    sampled.extend([non_aug[int(i)] for i in sorted(idx_o)])
                    sampled.extend([aug[int(i)] for i in sorted(idx_a)])
                else:
                    idxs = rng.choice(len(files), size=per_cls_limit, replace=False)
                    sampled.extend([files[int(i)] for i in sorted(idxs)])
        return sampled[: self.max_samples_per_stage]

    def _load_or_build_centroids(self) -> None:
        if self.centroids_path.exists():
            payload = torch.load(self.centroids_path, map_location="cpu", weights_only=True)
            if isinstance(payload, dict) and "stage1_clinical" in payload and "stage2_biopsy" in payload:
                self.stage_stats = payload
                return

        stats: Dict[str, Dict[str, Any]] = {}
        for stage_name in ("stage1_clinical", "stage2_biopsy"):
            paths = self._sample_stage_train_paths(stage_name)
            embs = self._extract_batch_embeddings(paths)
            centroid = F.normalize(embs.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
            sims = (embs @ centroid).numpy()
            p2 = float(np.percentile(sims, 2.0))
            threshold = round(max(p2 - 0.03, 0.05), 4)
            stats[stage_name] = {
                "centroid": centroid,
                "threshold": threshold,
                "p2_similarity": round(p2, 4),
                "mean_similarity": round(float(np.mean(sims)), 4),
                "num_samples": len(paths),
            }

        self.centroids_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(stats, self.centroids_path)
        self.stage_stats = stats

    def check_quality(self, rgb_uint8: np.ndarray) -> Tuple[float, float]:
        """Compute Laplacian variance blur score and saturated white pixel ratio."""
        resized = cv2.resize(rgb_uint8, (224, 224), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        glare_ratio = float(np.mean(np.all(resized >= 248, axis=2)))
        return blur_score, glare_ratio

    def validate_image(self, rgb_uint8: np.ndarray, stage: str) -> Dict[str, Any]:
        """Validate image resolution, aspect ratio, sharpness, glare, and cosine similarity."""
        canonical_stage = normalize_stage_name(stage)
        other_stage = "stage2_biopsy" if canonical_stage == "stage1_clinical" else "stage1_clinical"

        h, w = rgb_uint8.shape[:2]
        min_dim = min(h, w)
        aspect_ratio = max(h, w) / max(min_dim, 1)
        if min_dim < self.min_dimension:
            return {
                "is_valid": False,
                "stage": canonical_stage,
                "reason": "LOW_RESOLUTION",
                "cosine_similarity": 0.0,
                "threshold": float(self.stage_stats[canonical_stage]["threshold"]),
                "other_stage_similarity": 0.0,
                "other_stage_threshold": float(self.stage_stats[other_stage]["threshold"]),
                "blur_score": 0.0,
                "glare_percent": 0.0,
                "guidance": (
                    f"Image resolution ({w}x{h}) is below minimum clinical threshold "
                    f"({self.min_dimension}x{self.min_dimension} px). Upload a clearer capture."
                ),
            }
        if aspect_ratio > self.max_aspect_ratio:
            return {
                "is_valid": False,
                "stage": canonical_stage,
                "reason": "INVALID_ASPECT_RATIO",
                "cosine_similarity": 0.0,
                "threshold": float(self.stage_stats[canonical_stage]["threshold"]),
                "other_stage_similarity": 0.0,
                "other_stage_threshold": float(self.stage_stats[other_stage]["threshold"]),
                "blur_score": 0.0,
                "glare_percent": 0.0,
                "guidance": (
                    f"Extreme image aspect ratio ({w}x{h}) detected. Upload a standard specimen frame."
                ),
            }

        blur_score, glare_ratio = self.check_quality(rgb_uint8)
        emb = self._extract_embedding(rgb_uint8)

        cur_centroid = self.stage_stats[canonical_stage]["centroid"]
        cur_thresh = float(self.stage_stats[canonical_stage]["threshold"])
        cur_sim = float(torch.dot(emb, cur_centroid).item())

        oth_centroid = self.stage_stats[other_stage]["centroid"]
        oth_thresh = float(self.stage_stats[other_stage]["threshold"])
        oth_sim = float(torch.dot(emb, oth_centroid).item())

        glare_pct = round(glare_ratio * 100.0, 2)
        blur_val = round(blur_score, 2)
        cur_sim_val = round(cur_sim, 4)
        oth_sim_val = round(oth_sim, 4)

        if blur_score < self.blur_threshold:
            return {
                "is_valid": False,
                "stage": canonical_stage,
                "reason": "BLURRY_IMAGE",
                "cosine_similarity": cur_sim_val,
                "threshold": cur_thresh,
                "other_stage_similarity": oth_sim_val,
                "other_stage_threshold": oth_thresh,
                "blur_score": blur_val,
                "glare_percent": glare_pct,
                "guidance": (
                    f"Image is too blurry for reliable lesion analysis (Laplacian variance "
                    f"{blur_val} < {self.blur_threshold}). Hold the camera steady and refocus "
                    "on the oral mucosa or biopsy slide."
                ),
            }

        if glare_ratio > self.glare_threshold:
            return {
                "is_valid": False,
                "stage": canonical_stage,
                "reason": "FLASH_GLARE",
                "cosine_similarity": cur_sim_val,
                "threshold": cur_thresh,
                "other_stage_similarity": oth_sim_val,
                "other_stage_threshold": oth_thresh,
                "blur_score": blur_val,
                "glare_percent": glare_pct,
                "guidance": (
                    f"Severe overexposure / flash glare detected ({glare_pct}% saturated white "
                    f"pixels > 45%). Reduce direct flash reflection and re-capture under "
                    "diffused illumination."
                ),
            }

        if cur_sim < cur_thresh:
            if oth_sim >= oth_thresh and oth_sim > cur_sim + 0.03:
                other_label = (
                    "Stage 2 Histopathology Biopsy Slide"
                    if other_stage == "stage2_biopsy"
                    else "Stage 1 Clinical Mouth Photo"
                )
                selected_label = (
                    "Stage 1 Clinical Mouth Photo"
                    if canonical_stage == "stage1_clinical"
                    else "Stage 2 Histopathology Biopsy Slide"
                )
                return {
                    "is_valid": False,
                    "stage": canonical_stage,
                    "reason": "WRONG_STAGE_IMAGE",
                    "cosine_similarity": cur_sim_val,
                    "threshold": cur_thresh,
                    "other_stage_similarity": oth_sim_val,
                    "other_stage_threshold": oth_thresh,
                    "blur_score": blur_val,
                    "glare_percent": glare_pct,
                    "guidance": (
                        f"Uploaded image does not match {selected_label} (cosine similarity "
                        f"{cur_sim_val} < {cur_thresh}), and instead matches {other_label} "
                        f"({oth_sim_val} >= {oth_thresh}). Please switch to the matching workflow stage."
                    ),
                }

            expected_desc = (
                "an intraoral clinical mouth photograph"
                if canonical_stage == "stage1_clinical"
                else "an H&E stained histopathology biopsy slide"
            )
            return {
                "is_valid": False,
                "stage": canonical_stage,
                "reason": "OUT_OF_DISTRIBUTION",
                "cosine_similarity": cur_sim_val,
                "threshold": cur_thresh,
                "other_stage_similarity": oth_sim_val,
                "other_stage_threshold": oth_thresh,
                "blur_score": blur_val,
                "glare_percent": glare_pct,
                "guidance": (
                    f"Out-of-distribution image rejected (cosine similarity {cur_sim_val} < "
                    f"calibrated threshold {cur_thresh}). The upload does not resemble "
                    f"{expected_desc}. Please upload a valid clinical specimen image."
                ),
            }

        return {
            "is_valid": True,
            "stage": canonical_stage,
            "reason": "OK",
            "cosine_similarity": cur_sim_val,
            "threshold": cur_thresh,
            "other_stage_similarity": oth_sim_val,
            "other_stage_threshold": oth_thresh,
            "blur_score": blur_val,
            "glare_percent": glare_pct,
            "guidance": "Image passed quality and clinical domain verification.",
        }
