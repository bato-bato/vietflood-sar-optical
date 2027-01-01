"""Unit tests for masked metrics (-1 ignored), synthetic cloud occlusion, and rule baselines."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from vietflood.data.sen1floods11 import ChipPaths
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


def _load_eval_baselines_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_baselines.py"
    spec = importlib.util.spec_from_file_location("eval_baselines_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def test_eval_baselines_s1_nan_masking_and_split_evaluation(tmp_path: Path) -> None:
    eb = _load_eval_baselines_module()

    # Unit check on _mask_s1_nan_pixels: all-NaN SAR pixels become -1 without mutating caller array
    s1 = np.full((2, 4, 4), -10.0, dtype=np.float32)
    s1[:, 0, 0] = np.nan  # both polarizations NaN -> must become -1
    s1[0, 0, 1] = np.nan  # only VV NaN (VH finite) -> keep original label
    lbl_orig = np.ones((4, 4), dtype=np.int64)
    lbl_masked = eb._mask_s1_nan_pixels(s1, lbl_orig)
    assert int(lbl_orig[0, 0]) == 1  # original not mutated
    assert int(lbl_masked[0, 0]) == -1
    assert int(lbl_masked[0, 1]) == 1

    # End-to-end check on evaluate_baselines_on_split with a synthetic chip containing S1-NaN + -1
    def _write_tif(path: Path, arr: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        count = 1 if arr.ndim == 2 else arr.shape[0]
        h, w = arr.shape[-2], arr.shape[-1]
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=count,
            dtype=arr.dtype,
            crs="EPSG:4326",
            transform=from_origin(106.5, 17.5, 0.0001, 0.0001),
        ) as dst:
            if arr.ndim == 2:
                dst.write(arr, 1)
            else:
                dst.write(arr)

    s1_chip = np.full((2, 16, 16), -9.0, dtype=np.float32)
    s1_chip[0, :8, :8] = -18.5
    s1_chip[1, :8, :8] = -25.0
    s1_chip[:, 14:16, 14:16] = np.nan  # 4 all-NaN S1 pixels on valid land

    s2_chip = np.full((13, 16, 16), 2000.0, dtype=np.float32)
    s2_chip[2, :8, :8] = 1200.0  # B03 green
    s2_chip[7, :8, :8] = 300.0  # B08 NIR
    s2_chip[11, :8, :8] = 200.0  # B11 SWIR1

    lbl_chip = np.zeros((16, 16), dtype=np.int16)
    lbl_chip[:8, :8] = 1
    lbl_chip[12:14, 0:4] = -1  # 8 explicit -1 pixels

    chip = ChipPaths(
        chip_id="Synthetic_1",
        event="Synthetic",
        split="test",
        s1_path=tmp_path / "S1Hand" / "Synthetic_1_S1Hand.tif",
        s2_path=tmp_path / "S2Hand" / "Synthetic_1_S2Hand.tif",
        label_path=tmp_path / "LabelHand" / "Synthetic_1_LabelHand.tif",
    )
    _write_tif(chip.s1_path, s1_chip)
    _write_tif(chip.s2_path, s2_chip)
    _write_tif(chip.label_path, lbl_chip)

    tuned = {"sar_vv_db": -15.0, "sar_vh_db": -22.0, "ndwi_thresh": 0.0, "mndwi_thresh": 0.0}
    res = eb.evaluate_baselines_on_split([chip], tuned=tuned, coverages=[0.0, 0.9], base_seed=42)

    # 8 explicit -1 pixels + 4 all-NaN S1 pixels = 12 ignored pixels total
    assert res["sar_calibrated"]["0%"]["ignored_pixels"] == 12
    assert res["sar_calibrated"]["0%"]["valid_pixels"] == 256 - 12
    assert res["sar_calibrated"]["0%"]["water_iou"] == pytest.approx(1.0)
    assert res["sar_calibrated"]["90%"]["water_iou"] == res["sar_calibrated"]["0%"]["water_iou"]
