"""Unit tests for Vietnam ingestion grid, dB conversion, GEE spec, handoff routing, and domain shift."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vietflood.ingestion.domain_shift import (
    calibrate_rtc_to_reference_db,
    compute_domain_shift_stats,
)
from vietflood.ingestion.gee_client import (
    build_gee_image_from_spec,
    build_gee_s1_grd_spec,
    build_gee_s2_sr_spec,
)
from vietflood.ingestion.handoff import (
    generate_handoff_packets_from_ingestion,
    load_handoff_packets,
    resolve_inference_modes,
    save_handoff_packets,
)
from vietflood.ingestion.planetary_computer import (
    _mosaic_items_band,
    _scale_s2_l2a_band,
    build_target_grid,
    compute_slope_degrees,
    linear_gamma0_to_db,
)
from vietflood.schemas import InferenceRoutingMode


def test_target_grid_metric_resolution_and_dimensions() -> None:
    grid = build_target_grid((106.73, 17.19, 106.87, 17.32), metric_crs="EPSG:32648", resolution_m=10.0)
    assert grid.crs == "EPSG:32648"
    assert grid.transform.a == pytest.approx(10.0)
    assert grid.transform.e == pytest.approx(-10.0)
    assert 1200 < grid.width < 2000
    assert 1200 < grid.height < 2000


def test_linear_gamma0_to_db_and_slope() -> None:
    lin = np.array([[0.1, 0.01], [0.0, np.nan]], dtype=np.float32)
    db = linear_gamma0_to_db(lin)
    assert np.isclose(db[0, 0], -10.0, atol=1e-4)
    assert np.isclose(db[0, 1], -20.0, atol=1e-4)
    assert np.isnan(db[1, 0]) and np.isnan(db[1, 1])

    # Planar ramp rising 10 m per 10 m pixel => 45 degree slope in interior
    ramp = np.tile(np.arange(10, dtype=np.float32) * 10.0, (10, 1))
    slope = compute_slope_degrees(ramp, resolution_m=10.0)
    assert np.isclose(slope[5, 5], 45.0, atol=0.5)


def test_mosaic_preserves_zero_elevation_when_disabled() -> None:
    grid = build_target_grid((106.73, 17.19, 106.731, 17.191), metric_crs="EPSG:32648", resolution_m=10.0)
    dem_tile = np.zeros((grid.height, grid.width), dtype=np.float32)
    dem_tile[:, : grid.width // 2] = 5.0

    mock_asset = MagicMock(href="fake://dem.tif")
    mock_item = MagicMock(assets={"data": mock_asset})

    with patch("vietflood.ingestion.planetary_computer._warp_asset_to_grid", return_value=dem_tile):
        dem_preserved = _mosaic_items_band([mock_item], "data", grid, treat_zero_as_nodata=False)
        dem_masked = _mosaic_items_band([mock_item], "data", grid, treat_zero_as_nodata=True)

    assert np.isfinite(dem_preserved).all()
    assert (dem_preserved[:, grid.width // 2 :] == 0.0).all()
    assert np.isnan(dem_masked[:, grid.width // 2 :]).all()


def test_scale_s2_l2a_band_handles_processing_baseline_offset() -> None:
    raw_dn = np.array([[2000.0, 5000.0]], dtype=np.float32)
    item_pb2 = MagicMock(properties={"s2:processing_baseline": "02.14"})
    item_pb4 = MagicMock(properties={"s2:processing_baseline": "04.00"})

    assert np.allclose(_scale_s2_l2a_band(raw_dn, [item_pb2]), [[0.2, 0.5]])
    assert np.allclose(_scale_s2_l2a_band(raw_dn, [item_pb4]), [[0.1, 0.4]])


def test_gee_spec_and_mocked_builder() -> None:
    s1_spec = build_gee_s1_grd_spec((106.64, 17.17, 106.88, 17.39), "2020-10-15", "2020-10-25")
    s2_spec = build_gee_s2_sr_spec((106.64, 17.17, 106.88, 17.39), "2020-10-15", "2020-10-25")
    assert s1_spec.collection == "COPERNICUS/S1_GRD"
    assert s1_spec.bands == ("VV", "VH")
    assert s2_spec.bands == ("B2", "B3", "B4", "B8", "B11", "B12")

    mock_ee = MagicMock()
    img = build_gee_image_from_spec(s1_spec, mock_ee)
    assert img is not None
    mock_ee.ImageCollection.assert_called_once_with("COPERNICUS/S1_GRD")


def test_domain_shift_and_calibration() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(-11.0, 3.0, size=5000).astype(np.float32)
    shifted = (ref + 2.0).astype(np.float32)

    stats = compute_domain_shift_stats(ref, shifted)
    assert stats["median_shift_db"] == pytest.approx(2.0, abs=0.15)
    assert stats["ks_statistic"] > 0.2

    q75, q25 = np.percentile(ref, [75, 25])
    cal = calibrate_rtc_to_reference_db(shifted, float(np.median(ref)), float(q75 - q25))
    cal_stats = compute_domain_shift_stats(ref, cal)
    assert abs(cal_stats["median_shift_db"]) < 0.1

    with pytest.raises(ValueError, match="empty finite array"):
        compute_domain_shift_stats(ref, np.array([np.nan], dtype=np.float32))


def test_handoff_generation_and_roundtrip(tmp_path: Path) -> None:
    meta = {
        "grid": {"bbox_wgs84": [106.64, 17.17, 106.88, 17.39]},
        "periods": {
            "pre_flood": {"s2_date": "2020-09-22", "s2_aoi_bright_cloud_pct": 12.0, "s2_item_ids": ["S2_PRE"]},
            "peak_flood": {"s2_date": "2020-10-22", "s2_aoi_bright_cloud_pct": 94.0, "s2_item_ids": ["S2_PEAK"]},
        },
    }
    pkts = generate_handoff_packets_from_ingestion(meta)
    p = save_handoff_packets(pkts, tmp_path / "handoff.json")
    loaded = load_handoff_packets(p)
    modes = resolve_inference_modes(loaded, cloud_threshold=0.40)
    assert modes["pre_flood"] == InferenceRoutingMode.SAR_OPTICAL_FUSION
    assert modes["peak_flood"] == InferenceRoutingMode.SAR_PRIORITY_FALLBACK
