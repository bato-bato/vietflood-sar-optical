"""Unit tests for inundation post-processing, coastal ocean masking, temporal decomposition, and OSM impact."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
import torch
import torch.nn as nn
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon

from vietflood.analytics.inundation import (
    build_coastal_ocean_mask,
    decompose_temporal_flood,
    postprocess_water_mask,
    predict_tiled_probabilities,
    vectorize_binary_mask,
)
from vietflood.analytics.osm_impact import compute_infrastructure_impact


class _ConstantLogitModel(nn.Module):
    def __init__(self, logit_val: float = 2.0) -> None:
        super().__init__()
        self.logit_val = logit_val

    def forward(self, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        return torch.full((s1.shape[0], 1, s1.shape[2], s1.shape[3]), self.logit_val, device=s1.device)


def test_predict_tiled_probabilities_blending_padding_and_nan_sanitization() -> None:
    model = _ConstantLogitModel(logit_val=2.0)
    expected_prob = float(torch.sigmoid(torch.tensor(2.0)).item())
    device = torch.device("cpu")

    # 1. Larger than tile_size (overlapping sliding windows + raised-cosine blending)
    s1_large = np.full((2, 90, 100), -14.0, dtype=np.float32)
    s2_large = np.full((6, 90, 100), 0.2, dtype=np.float32)
    s1_large[0, 10:15, 20:25] = np.nan
    s2_large[1, 30:35, 40:45] = np.inf
    probs_large = predict_tiled_probabilities(
        model, s1_large, s2_large, device=device, tile_size=64, stride=32  # type: ignore[arg-type]
    )
    assert probs_large.shape == (90, 100)
    assert probs_large.dtype == np.float32
    assert np.isfinite(probs_large).all()
    assert np.allclose(probs_large, expected_prob, atol=1e-5)

    # 2. Smaller than tile_size (reflect padding + cropping back to original shape)
    s1_small = np.full((2, 40, 50), -18.0, dtype=np.float32)
    s2_small = np.full((6, 40, 50), 0.1, dtype=np.float32)
    probs_small = predict_tiled_probabilities(
        model, s1_small, s2_small, device=device, tile_size=64, stride=32  # type: ignore[arg-type]
    )
    assert probs_small.shape == (40, 50)
    assert np.allclose(probs_small, expected_prob, atol=1e-5)


def test_coastal_ocean_mask_keeps_inland_lowlands() -> None:
    dem = np.full((20, 20), 5.0, dtype=np.float32)
    dem[:, 15:] = 0.0  # Connected ocean touching right border
    dem[5:10, 2:7] = 0.2  # Disconnected inland low-lying floodplain
    ocean = build_coastal_ocean_mask(dem, sea_level_m=0.5)
    assert ocean[:, 15:].all()
    assert not ocean[5:10, 2:7].any()

    # Configurable multi-edge coast support (e.g. Mekong Delta south/west coasts)
    dem_sw = np.full((20, 20), 5.0, dtype=np.float32)
    dem_sw[16:, :] = 0.0
    ocean_s = build_coastal_ocean_mask(dem_sw, sea_level_m=0.5, coast_edges=("south",))
    assert ocean_s[16:, :].all()
    assert not ocean_s[:16, :].any()

    with pytest.raises(ValueError, match="Invalid coast_edges"):
        build_coastal_ocean_mask(dem, coast_edges=("invalid_edge",))


def test_postprocess_removes_steep_slope_shadow_and_speckle() -> None:
    probs = np.zeros((40, 40), dtype=np.float32)
    probs[5:15, 5:15] = 0.9  # 100 px valid floodplain water
    probs[25:35, 25:35] = 0.9  # 100 px on steep hillside (radar shadow)
    probs[2, 2] = 0.95  # 1 px speckle

    ocean = np.zeros((40, 40), dtype=bool)
    slope = np.zeros((40, 40), dtype=np.float32)
    slope[25:35, 25:35] = 22.0

    clean, stats = postprocess_water_mask(probs, ocean, slope, slope_threshold_deg=12.0, min_component_pixels=10)
    assert stats["slope_shadow_removed_px"] == 100
    assert clean[5:15, 5:15].sum() == 100
    assert clean[25:35, 25:35].sum() == 0
    assert clean[2, 2] == 0


def test_temporal_decomposition_and_osm_impact() -> None:
    pre = np.zeros((20, 20), dtype=np.uint8)
    pre[0:5, 0:5] = 1  # 25 px permanent river

    peak = pre.copy()
    peak[5:15, 0:10] = 1  # 100 px newly flooded

    post = pre.copy()
    post[5:8, 0:10] = 1  # 30 px residual flood

    masks, areas = decompose_temporal_flood(pre, peak, post, pixel_area_km2=0.01)
    assert areas["permanent_water_km2"] == pytest.approx(0.25)
    assert areas["peak_new_flood_km2"] == pytest.approx(1.00)
    assert areas["post_residual_flood_km2"] == pytest.approx(0.30)
    assert areas["receded_flood_km2"] == pytest.approx(0.70)

    transform = from_origin(0.0, 2000.0, 100.0, 100.0)
    flood_gdf = vectorize_binary_mask(
        masks["peak_new_flood"], transform, "EPSG:32648", "peak_new_flood", min_area_m2=100.0, simplify_tolerance_m=0.0
    )
    assert not flood_gdf.empty

    roads = gpd.GeoDataFrame(
        [
            {"osm_id": 1, "highway": "primary", "road_group": "major_arterial", "name": "QL1A", "geometry": LineString([(0, 1000), (2000, 1000)])},
        ],
        crs="EPSG:32648",
    )
    buildings = gpd.GeoDataFrame(
        [
            {"osm_id": 10, "kind": "building", "name": "B1", "geometry": Polygon([(100, 1000), (200, 1000), (200, 1100), (100, 1100)])},
            {"osm_id": 11, "kind": "building", "name": "B2", "geometry": Polygon([(1800, 1800), (1900, 1800), (1900, 1900), (1800, 1900)])},
        ],
        crs="EPSG:32648",
    )
    summary, imp_roads, imp_settle = compute_infrastructure_impact(flood_gdf, roads, buildings)
    assert summary["impacted_roads_km"] == pytest.approx(1.0, abs=0.05)
    assert summary["impacted_osm_buildings"] == 1
    assert len(imp_roads) == 1
    assert len(imp_settle) == 1
