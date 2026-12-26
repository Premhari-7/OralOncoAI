"""Unified model factory supporting OralHybridNet, single CNN/ConvNeXt backbones, and ensembles."""

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_ML_ENGINE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(_ML_ENGINE_DIR / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(_ML_ENGINE_DIR / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "0")

import timm
import torch
import torch.nn as nn

from hybrid_model import OralHybridNet


SUPPORTED_ARCHITECTURES = {
    "oral_hybrid": "OralHybridNet (tf_efficientnetv2_s + swin_tiny_patch4_window7_224)",
    "efficientnet_b0": "EfficientNet-B0",
    "tf_efficientnetv2_s": "EfficientNetV2-S",
    "convnext_tiny": "ConvNeXt-Tiny",
    "convnext_small": "ConvNeXt-Small",
    "densenet121": "DenseNet-121",
    "densenet201": "DenseNet-201",
    "resnet50": "ResNet-50",
    "inception_v3": "Inception-V3",
}


class MedicalVisionClassifier(nn.Module):
    """Regularized pure-image classifier wrapping a timm backbone for oral oncology."""

    def __init__(
        self,
        arch_name: str,
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.30,
        drop_path_rate: float = 0.20,
    ) -> None:
        super().__init__()
        self.arch_name = arch_name
        self.use_clinical = False

        extra_kwargs: Dict[str, Any] = {}
        if arch_name.startswith("convnext"):
            extra_kwargs["drop_path_rate"] = drop_path_rate

        self.backbone = timm.create_model(
            arch_name,
            pretrained=pretrained,
            num_classes=0,
            **extra_kwargs,
        )
        in_features = int(self.backbone.num_features)
        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(images)
        return self.head(feats)

    def backbone_parameters(self) -> Iterable[nn.Parameter]:
        return self.backbone.parameters()

    def head_parameters(self) -> Iterable[nn.Parameter]:
        return self.head.parameters()


def build_classifier(
    arch_name: str,
    num_classes: int = 2,
    pretrained: bool = True,
    dropout: float = 0.30,
    drop_path_rate: float = 0.20,
) -> nn.Module:
    """Instantiate pure image-only classifier (`use_clinical=False`) for any supported backbone."""
    if arch_name == "oral_hybrid":
        model = OralHybridNet(
            num_classes=num_classes,
            use_clinical=False,
            pretrained=pretrained,
            dropout=dropout,
        )
        return model
    if arch_name in SUPPORTED_ARCHITECTURES:
        return MedicalVisionClassifier(
            arch_name=arch_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            drop_path_rate=drop_path_rate,
        )
    raise ValueError(f"Unsupported architecture '{arch_name}'. Supported: {list(SUPPORTED_ARCHITECTURES)}")


def load_model_from_checkpoint_payload(
    ckpt: Dict[str, Any], device: torch.device
) -> Tuple[nn.Module, str]:
    """Reconstruct a single model accurately from checkpoint metadata."""
    if ckpt.get("use_clinical", False):
        raise RuntimeError("Checkpoint has use_clinical=True; pure image-only checkpoint required.")

    arch_name = str(ckpt.get("arch", "oral_hybrid"))
    dropout = float(ckpt.get("dropout", 0.30 if arch_name != "oral_hybrid" else 0.25))
    drop_path_rate = float(ckpt.get("drop_path_rate", 0.20))
    model = build_classifier(
        arch_name=arch_name,
        num_classes=2,
        pretrained=False,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, arch_name
