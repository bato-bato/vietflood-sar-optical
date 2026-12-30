"""Unit tests for deep learning segmentation models and strict -1 masked loss."""

from __future__ import annotations

import pytest
import torch

from vietflood.models.segmentation import FloodSegmentationModel, MaskedBCEDiceLoss


@pytest.mark.parametrize("modality", ["optical", "sar", "fusion"])
def test_segmentation_model_forward_shapes(modality: str) -> None:
    model = FloodSegmentationModel(modality=modality, encoder_name="resnet18", encoder_weights=None)
    s1 = torch.randn(2, 3, 64, 64)
    s2 = torch.randn(2, 6, 64, 64)
    out = model(s1, s2)
    assert out.shape == (2, 1, 64, 64)
    assert model.count_parameters() > 0


def test_masked_bce_dice_loss_ignores_minus_one_pixels() -> None:
    loss_fn = MaskedBCEDiceLoss(invalid_label=-1)
    targets = torch.tensor([[[1, 0, -1, -1], [0, 1, -1, 0]]], dtype=torch.int64)

    logits_a = torch.zeros(1, 1, 2, 4, requires_grad=True)
    logits_b = logits_a.clone().detach()
    # Perturb logits massively only on invalid (-1) pixels
    logits_b[0, 0, 0, 2] = 25.0
    logits_b[0, 0, 0, 3] = -25.0
    logits_b[0, 0, 1, 2] = 15.0
    logits_b.requires_grad_(True)

    loss_a = loss_fn(logits_a, targets)
    loss_b = loss_fn(logits_b, targets)
    assert torch.isclose(loss_a, loss_b, atol=1e-6)

    loss_a.backward()
    assert logits_a.grad is not None
    # Gradients on invalid (-1) pixels must be strictly 0
    assert float(logits_a.grad[0, 0, 0, 2]) == 0.0
    assert float(logits_a.grad[0, 0, 1, 2]) == 0.0


def test_masked_loss_all_invalid_returns_zero_without_nan() -> None:
    loss_fn = MaskedBCEDiceLoss(invalid_label=-1)
    logits = torch.randn(1, 1, 4, 4, requires_grad=True)
    targets = torch.full((1, 4, 4), -1, dtype=torch.int64)
    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)
    assert float(loss.item()) == 0.0
