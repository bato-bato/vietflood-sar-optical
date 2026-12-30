"""Deep learning flood segmentation models (Optical-only, SAR-only, Cloud-Aware Gated Fusion)."""

from __future__ import annotations

from typing import Literal

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

Modality = Literal["optical", "sar", "fusion"]


class GatedMultimodalStem(nn.Module):
    """Spatial modality gate combining SAR (3ch) and Optical (6ch) into a 3ch encoder input.

    Learns per-pixel reliability weights between SAR and Optical streams so the network
    exploits fine optical boundaries in clear skies and seamlessly routes through SAR
    under heavy tropical cloud occlusion.
    """

    def __init__(self, sar_channels: int = 3, opt_channels: int = 6, hidden: int = 24) -> None:
        super().__init__()
        self.sar_stem = nn.Sequential(
            nn.Conv2d(sar_channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.opt_stem = nn.Sequential(
            nn.Conv2d(opt_channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, kernel_size=1),
        )
        self.fuse_proj = nn.Sequential(
            nn.Conv2d(hidden * 2, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True),
        )

    def forward(self, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        f_sar = self.sar_stem(s1)
        f_opt = self.opt_stem(s2)
        concat = torch.cat([f_sar, f_opt], dim=1)
        weights = torch.softmax(self.gate(concat), dim=1)
        w_sar = weights[:, 0:1]
        w_opt = weights[:, 1:2]
        gated = torch.cat([f_sar * w_sar, f_opt * w_opt], dim=1)
        return self.fuse_proj(gated)


class FloodSegmentationModel(nn.Module):
    """Unified U-Net wrapper supporting `optical`, `sar`, and `fusion` flood segmentation."""

    def __init__(
        self,
        modality: Modality,
        encoder_name: str = "resnet18",
        encoder_weights: str | None = "imagenet",
    ) -> None:
        super().__init__()
        self.modality = modality
        self.encoder_name = encoder_name

        if modality == "optical":
            self.stem: nn.Module | None = None
            in_ch = 6
        elif modality == "sar":
            self.stem = None
            in_ch = 3
        elif modality == "fusion":
            self.stem = GatedMultimodalStem(sar_channels=3, opt_channels=6, hidden=24)
            in_ch = 3
        else:
            raise ValueError(f"Unsupported modality: {modality}")

        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_ch,
            classes=1,
        )

    def forward(self, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        """Return water segmentation logits of shape [B, 1, H, W]."""
        if self.modality == "optical":
            x = s2
        elif self.modality == "sar":
            x = s1
        else:
            assert self.stem is not None
            x = self.stem(s1, s2)
        return self.unet(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class MaskedBCEDiceLoss(nn.Module):
    """Combined BCEWithLogits + Soft Dice loss strictly ignoring invalid_label (-1)."""

    def __init__(
        self,
        invalid_label: int = -1,
        pos_weight: float = 2.0,
        bce_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.invalid_label = invalid_label
        self.pos_weight = pos_weight
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute loss on [B, 1, H, W] logits and [B, H, W] int64 targets (0, 1, or -1)."""
        valid = targets != self.invalid_label
        if not torch.any(valid):
            return logits.sum() * 0.0

        flat_logits = logits.squeeze(1)[valid]
        flat_targets = (targets[valid] == 1).to(dtype=flat_logits.dtype)

        pos_w = torch.tensor(self.pos_weight, device=logits.device, dtype=flat_logits.dtype)
        bce = nn.functional.binary_cross_entropy_with_logits(
            flat_logits, flat_targets, pos_weight=pos_w
        )

        probs = torch.sigmoid(flat_logits)
        inter = (probs * flat_targets).sum()
        denom = probs.sum() + flat_targets.sum()
        dice_loss = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

        return self.bce_weight * bce + (1.0 - self.bce_weight) * dice_loss
