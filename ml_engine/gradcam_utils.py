import base64
import io
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class MultimodalCAMWrapper(nn.Module):
    """Adapter exposing a single-input forward(images) interface to GradCAM++."""

    def __init__(
        self, model: nn.Module, clinical_tensor: Optional[torch.Tensor] = None
    ) -> None:
        super().__init__()
        self.model = model
        self.clinical_tensor = clinical_tensor

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if getattr(self.model, "use_clinical", False):
            if self.clinical_tensor is None:
                clin = torch.zeros(
                    images.size(0),
                    getattr(self.model, "clinical_dim", 7),
                    device=images.device,
                    dtype=images.dtype,
                )
            else:
                clin = self.clinical_tensor.to(device=images.device, dtype=images.dtype)
                if clin.size(0) == 1 and images.size(0) > 1:
                    clin = clin.expand(images.size(0), -1)
            return self.model(images, clin)
        return self.model(images)


def resolve_cam_target_layers(model: nn.Module) -> Tuple[List[nn.Module], str]:
    """Dynamically resolve final spatial convolutional layer for any supported architecture."""
    if hasattr(model, "eff_branch") and hasattr(model.eff_branch, "conv_head"):
        return [model.eff_branch.conv_head], "eff_branch.conv_head"

    backbone = getattr(model, "backbone", model)
    arch_name = str(getattr(model, "arch_name", "")).lower()

    if hasattr(backbone, "conv_head"):
        return [backbone.conv_head], "backbone.conv_head"
    if hasattr(backbone, "stages"):
        return [backbone.stages[-1].blocks[-1]], "backbone.stages[-1].blocks[-1]"
    if hasattr(backbone, "features") and hasattr(backbone.features, "denseblock4"):
        return [backbone.features.denseblock4], "backbone.features.denseblock4"
    if hasattr(backbone, "layer4"):
        return [backbone.layer4[-1]], "backbone.layer4[-1]"
    if hasattr(backbone, "Mixed_7c"):
        return [backbone.Mixed_7c], "backbone.Mixed_7c"

    # Generic fallback: find last 2D convolution module cleanly
    last_conv: Optional[nn.Module] = None
    last_name = "conv2d"
    for name, mod in backbone.named_modules():
        if isinstance(mod, nn.Conv2d):
            last_conv = mod
            last_name = name
    if last_conv is not None:
        return [last_conv], last_name
    raise RuntimeError(f"Unable to resolve spatial Grad-CAM++ target layer for '{arch_name}'.")


def _normalize_rgb_float(rgb_image: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Convert uint8/float RGB image to float32 [0, 1] resized to (H, W)."""
    if rgb_image.shape[:2] != target_hw:
        rgb_image = cv2.resize(
            rgb_image, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA
        )
    if rgb_image.dtype == np.uint8:
        rgb_float = rgb_image.astype(np.float32) / 255.0
    else:
        rgb_float = np.clip(rgb_image.astype(np.float32), 0.0, 1.0)
    return rgb_float


def encode_rgb_to_base64_png(rgb_uint8: np.ndarray) -> str:
    """Encode a uint8 RGB numpy array into a base64 PNG string."""
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_gradcam_plusplus_overlay(
    model: nn.Module,
    image_tensor: torch.Tensor,
    rgb_image: np.ndarray,
    clinical_tensor: Optional[torch.Tensor] = None,
    target_class: Optional[int] = None,
    image_weight: float = 0.55,
    colormap: int = cv2.COLORMAP_JET,
    save_path: Optional[Path] = None,
) -> Tuple[str, np.ndarray, int, float]:
    """Generate a Grad-CAM++ heatmap overlay targeting the model's final spatial conv stage."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    inp = image_tensor.to(device=device, dtype=torch.float32)
    if inp.ndim == 3:
        inp = inp.unsqueeze(0)

    clin = None
    if clinical_tensor is not None:
        clin = clinical_tensor.to(device=device, dtype=torch.float32)
        if clin.ndim == 1:
            clin = clin.unsqueeze(0)

    wrapper = MultimodalCAMWrapper(model, clin).to(device)
    target_layers, _layer_desc = resolve_cam_target_layers(model)

    with torch.no_grad():
        logits = wrapper(inp)
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        cancer_prob = float(probs[0, 1].item())

    cam_target_idx = pred_idx if target_class is None else int(target_class)
    targets = [ClassifierOutputTarget(cam_target_idx)]

    with torch.enable_grad():
        with GradCAMPlusPlus(model=wrapper, target_layers=target_layers) as cam:
            grayscale_cam = cam(input_tensor=inp, targets=targets)[0]

    grayscale_cam = np.nan_to_num(grayscale_cam, nan=0.0, posinf=1.0, neginf=0.0)
    rgb_float = _normalize_rgb_float(rgb_image, target_hw=(inp.shape[2], inp.shape[3]))
    overlay_rgb = show_cam_on_image(
        rgb_float,
        grayscale_cam,
        use_rgb=True,
        colormap=colormap,
        image_weight=image_weight,
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        orig_uint8 = (np.clip(rgb_float, 0.0, 1.0) * 255.0).astype(np.uint8)
        comparison = np.concatenate([orig_uint8, overlay_rgb], axis=1)
        Image.fromarray(comparison).save(save_path, format="PNG")

    if was_training:
        model.train()

    return encode_rgb_to_base64_png(overlay_rgb), overlay_rgb, pred_idx, cancer_prob
