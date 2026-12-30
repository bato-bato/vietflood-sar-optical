"""Unit tests for masked metrics (-1 ignored), synthetic cloud occlusion, and rule baselines."""

from __future__ import annotations

import numpy as np
import pytest

from vietflood.eval.cloud_occlusion import (
    apply_synthetic_cloud_occlusion,
    generate_synthetic_cloud_mask,
)
from vietflood.eval.metrics import BinarySegmentationMeter
from vietflood.models.baselines import (
    predict_cloud_aware_rule_fusion,
    predict_mndwi,
    predict_ndwi,
    predict_sar_otsu,
    predict_sar_threshold,
)


def test_meter_strictly_ignores_invalid_minus_one_pixels() -> None:
    target = np.array([[1, 1, 0, -1], [0, 0, -1, -1]], dtype=np.int64)
    # Predictions on -1 positions intentionally flipped to verify zero impact
    pred_a = np.array([[1, 0, 0, 1], [0, 1, 1, 0]], dtype=np.uint8)
    pred_b = np.array([[1, 0, 0, 0], [0, 1, 0, 1]], dtype=np.uint8)

    m_a = BinarySegmentationMeter()
    m_b = BinarySegmentationMeter()
    m_a.update(pred_a, target)
    m_b.update(pred_b, target)

    res_a = m_a.compute()
    res_b = m_b.compute()
    assert res_a == res_b
    assert res_a["ignored_pixels"] == 3
    assert res_a["valid_pixels"] == 5
    # TP=1, FP=1, FN=1 => IoU = 1/3
    assert res_a["water_iou"] == pytest.approx(1 / 3, abs=1e-4)


@pytest.mark.parametrize("coverage", [0.0, 0.3, 0.6, 0.9])
def test_synthetic_cloud_mask_hits_target_coverage(coverage: float) -> None:
    mask, alpha = generate_synthetic_cloud_mask(128, 128, coverage=coverage, seed=42)
    actual = float(mask.mean())
    assert abs(actual - coverage) < 0.015
    assert alpha.min() >= 0.0 and alpha.max() <= 1.0

    # Deterministic check
    mask2, _ = generate_synthetic_cloud_mask(128, 128, coverage=coverage, seed=42)
    assert np.array_equal(mask, mask2)


def test_apply_cloud_occlusion_brightens_optical_only() -> None:
    s2 = np.full((6, 64, 64), 0.1, dtype=np.float32)
    occ, mask = apply_synthetic_cloud_occlusion(s2, coverage=0.6, seed=123)
    assert occ.shape == s2.shape
    assert float(occ[0:3, mask].mean()) > 0.55
    assert np.allclose(occ[:, ~mask], s2[:, ~mask])


def test_rule_baselines_detect_synthetic_water_patch() -> None:
    s1 = np.full((2, 32, 32), -9.0, dtype=np.float32)
    s1[0, :16, :16] = -18.5
    s1[1, :16, :16] = -25.0

    s2 = np.full((6, 32, 32), 0.2, dtype=np.float32)
    # Water has higher green (idx 1) than NIR (idx 3) and SWIR1 (idx 4)
    s2[1, :16, :16] = 0.12
    s2[3, :16, :16] = 0.03
    s2[4, :16, :16] = 0.02

    assert predict_sar_otsu(s1)[:16, :16].mean() > 0.9
    assert predict_sar_threshold(s1)[:16, :16].mean() == 1.0
    assert predict_ndwi(s2)[:16, :16].mean() == 1.0
    assert predict_mndwi(s2)[:16, :16].mean() == 1.0

    # Under 100% bright cloud occlusion, cloud-aware fusion falls back to SAR cleanly
    s2_cloudy, _ = apply_synthetic_cloud_occlusion(s2, coverage=1.0, seed=7)
    fused = predict_cloud_aware_rule_fusion(s1, s2_cloudy)
    assert fused[:16, :16].mean() == 1.0
    assert fused[16:, 16:].mean() == 0.0
