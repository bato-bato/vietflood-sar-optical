"""Unit tests for Vietnam SAR/Optical error taxonomy and diagnostic patch selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vietflood.analytics.error_analysis import (
    compute_error_taxonomy_metrics,
    detect_urban_double_bounce_pockets,
    find_top_window,
    plot_error_analysis_panels,
)


def test_find_top_window_locates_hotspot() -> None:
    ind = np.zeros((100, 100), dtype=np.uint8)
    ind[60:80, 70:90] = 1
    y0, x0 = find_top_window(ind, patch_size=30)
    assert 50 <= y0 <= 65
    assert 60 <= x0 <= 75


def test_detect_urban_double_bounce_pockets() -> None:
    vv = np.full((60, 60), -18.0, dtype=np.float32)
    water = np.ones((60, 60), dtype=np.uint8)
    # Bright riverside settlement surrounded by floodwater
    vv[25:35, 25:35] = -4.5
    water[25:35, 25:35] = 0
    ocean = np.zeros((60, 60), dtype=bool)

    pockets = detect_urban_double_bounce_pockets(vv, water, ocean, vv_bright_threshold_db=-7.0, flood_buffer_px=5)
    assert pockets[25:35, 25:35].all()
    assert pockets[0:10, 0:10].sum() == 0


def test_compute_error_taxonomy_metrics_structure(tmp_path: Path) -> None:
    shape = (40, 40)
    pre_f = np.zeros(shape, dtype=np.uint8)
    pre_s = np.zeros(shape, dtype=np.uint8)
    pre_s[0:10, 0:10] = 1  # 100 px paddy ambiguity

    peak_raw = np.zeros(shape, dtype=np.uint8)
    peak_raw[0:20, 0:20] = 1
    peak_raw[30:35, 30:35] = 1  # 25 px steep shadow

    peak_clean = np.zeros(shape, dtype=np.uint8)
    peak_clean[0:20, 0:20] = 1

    peak_opt = np.ones(shape, dtype=np.uint8)
    peak_fus = np.ones(shape, dtype=np.uint8)
    vv = np.full(shape, -11.0, dtype=np.float32)
    slope = np.zeros(shape, dtype=np.float32)
    slope[30:35, 30:35] = 18.0
    ocean = np.zeros(shape, dtype=bool)

    metrics, masks = compute_error_taxonomy_metrics(
        pre_f, pre_s, peak_raw, peak_clean, peak_opt, peak_fus, vv, slope, ocean, pixel_area_km2=0.01
    )
    assert metrics["error_modes"]["irrigated_rice_paddy_sar_ambiguity"]["area_km2"] == pytest.approx(1.0)
    assert metrics["error_modes"]["steep_slope_shadow_and_speckle"]["slope_shadow_removed_km2"] == pytest.approx(0.25)
    assert set(masks.keys()) == {"paddy_ambiguity", "urban_double_bounce", "steep_shadow_and_speckle", "typhoon_cloud_fp"}

    # Verify plotting handles rasters smaller than patch_size and optional peak_new_flood / steep_shadow_mask
    s2_dummy = np.full((6, 40, 40), 0.2, dtype=np.float32)
    s1_dummy = np.stack([vv, vv - 6.0], axis=0)
    peak_new = ((peak_clean > 0) & (pre_s == 0)).astype(np.uint8)
    steep_mask = ((peak_raw > 0) & (slope >= 12.0)).astype(np.uint8)
    out_png = plot_error_analysis_panels(
        pre_s2=s2_dummy,
        peak_s1=s1_dummy,
        peak_s2=s2_dummy,
        peak_sar_raw=peak_raw,
        peak_sar_clean=peak_clean,
        peak_fusion_cloudy=peak_fus,
        error_masks=masks,
        out_path=tmp_path / "panels.png",
        patch_size=64,
        peak_new_flood=peak_new,
        steep_shadow_mask=steep_mask,
    )
    assert out_png.exists() and out_png.stat().st_size > 0
