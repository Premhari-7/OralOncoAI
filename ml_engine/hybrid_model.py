from typing import Optional

import timm
import torch
import torch.nn as nn


CLINICAL_FEATURES = [
    "age",
    "gender",
    "tobacco_use",
    "betel_quid",
    "smoking",
    "alcohol",
    "lesion_duration_months",
]


class CrossAttentionGatedFusion(nn.Module):
    """Fuse local CNN texture features and global Swin transformer features."""

    def __init__(
        self,
        eff_dim: int,
        swin_dim: int,
        embed_dim: int = 512,
        num_heads: int = 8,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.eff_proj = nn.Sequential(
            nn.Linear(eff_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.swin_proj = nn.Sequential(
            nn.Linear(swin_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

        self.eff_to_swin_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.swin_to_eff_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_eff = nn.LayerNorm(embed_dim)
        self.norm_swin = nn.LayerNorm(embed_dim)

        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, f_eff: torch.Tensor, f_swin: torch.Tensor) -> torch.Tensor:
        z_eff = self.eff_proj(f_eff).unsqueeze(1)    # (B, 1, D)
        z_swin = self.swin_proj(f_swin).unsqueeze(1)  # (B, 1, D)

        # Bidirectional cross-attention between local CNN and global Swin representations
        eff_attn, _ = self.eff_to_swin_attn(query=z_eff, key=z_swin, value=z_swin)
        swin_attn, _ = self.swin_to_eff_attn(query=z_swin, key=z_eff, value=z_eff)

        h_eff = self.norm_eff(z_eff + eff_attn).squeeze(1)
        h_swin = self.norm_swin(z_swin + swin_attn).squeeze(1)

        combined = torch.cat([h_eff, h_swin], dim=1)
        gate = self.gate_net(combined)
        gated_mix = gate * h_eff + (1.0 - gate) * h_swin
        interaction = h_eff * h_swin
        return self.out_proj(torch.cat([gated_mix, interaction], dim=1))


class OralHybridNet(nn.Module):
    """Dual-branch EfficientNetV2-S + Swin-Tiny hybrid network with optional clinical fusion."""

    def __init__(
        self,
        num_classes: int = 2,
        clinical_dim: int = len(CLINICAL_FEATURES),
        use_clinical: bool = False,
        pretrained: bool = True,
        embed_dim: int = 512,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.use_clinical = use_clinical
        self.clinical_dim = clinical_dim

        self.eff_branch = timm.create_model(
            "tf_efficientnetv2_s", pretrained=pretrained, num_classes=0
        )
        self.swin_branch = timm.create_model(
            "swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=0
        )

        eff_dim = self.eff_branch.num_features
        swin_dim = self.swin_branch.num_features

        self.visual_fusion = CrossAttentionGatedFusion(
            eff_dim=eff_dim,
            swin_dim=swin_dim,
            embed_dim=embed_dim,
            num_heads=8,
            dropout=dropout,
        )

        if self.use_clinical:
            self.clinical_mlp = nn.Sequential(
                nn.BatchNorm1d(clinical_dim),
                nn.Linear(clinical_dim, 64),
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
            )
            classifier_in = embed_dim + 128
        else:
            self.clinical_mlp = None
            classifier_in = embed_dim

        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_in),
            nn.Dropout(dropout),
            nn.Linear(classifier_in, 256),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )

    def forward(
        self, images: torch.Tensor, clinical: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        f_eff = self.eff_branch(images)
        f_swin = self.swin_branch(images)
        vis_emb = self.visual_fusion(f_eff, f_swin)

        if self.use_clinical:
            if clinical is None:
                raise ValueError(
                    "clinical tensor is required when OralHybridNet(use_clinical=True)."
                )
            clin_emb = self.clinical_mlp(clinical)
            fused = torch.cat([vis_emb, clin_emb], dim=1)
        else:
            fused = vis_emb

        return self.classifier(fused)
