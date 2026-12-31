"""Tiled sliding-window inference, coastal ocean masking, and temporal flood decomposition.

Explicit Non-goal Reminder:
- Computes surface **inundation extent (km^2)** only; Copernicus DEM 30 m is used exclusively
  for connected-component coastal ocean exclusion and steep-slope (> 12 deg) radar-shadow
  filtering, NEVER for estimating water depth in flat Vietnamese floodplains.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
import torch
from rasterio.features import shapes
from rasterio.transform import Affine
from scipy.ndimage import binary_closing, binary_opening, label
from shapely.geometry import shape

from vietflood.data.sen1floods11 import normalize_s1_db
from vietflood.models.segmentation import FloodSegmentationModel


def _tile_blend_weight(tile_size: int) -> np.ndarray:
    """Smooth 2D raised-cosine weight map to avoid seam artifacts across sliding windows."""
    ramp = np.hanning(tile_size + 2)[1:-1].astype(np.float32)
    ramp = np.maximum(ramp, 0.05)
    return np.outer(ramp, ramp).astype(np.float32)


@torch.no_grad()
def predict_tiled_probabilities(
    model: FloodSegmentationModel,
    s1_db: np.ndarray,
    s2_6band: np.ndarray,
    device: torch.device,
    tile_size: int = 512,
    stride: int = 384,
) -> np.ndarray:
    """Run blended sliding-window inference over an arbitrary [H, W] raster."""
    model.eval()
    _, h, w = s1_db.shape
    s1_norm = normalize_s1_db(s1_db, add_diff_channel=True)
    s2_clean = np.nan_to_num(s2_6band.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    s2_clean = np.clip(s2_clean, 0.0, 1.0)

    pad_h = max(tile_size - h, 0)
    pad_w = max(tile_size - w, 0)
    if pad_h > 0 or pad_w > 0:
        s1_norm = np.pad(s1_norm, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        s2_clean = np.pad(s2_clean, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")

    _, hp, wp = s1_norm.shape
    prob_sum = np.zeros((hp, wp), dtype=np.float32)
    weight_sum = np.zeros((hp, wp), dtype=np.float32)
    blend = _tile_blend_weight(tile_size)

    ys = list(range(0, max(hp - tile_size, 0) + 1, stride))
    if ys[-1] != hp - tile_size:
        ys.append(hp - tile_size)
    xs = list(range(0, max(wp - tile_size, 0) + 1, stride))
    if xs[-1] != wp - tile_size:
        xs.append(wp - tile_size)

    for y0 in ys:
        for x0 in xs:
            t_s1 = torch.from_numpy(s1_norm[:, y0 : y0 + tile_size, x0 : x0 + tile_size]).unsqueeze(0).to(device)
            t_s2 = torch.from_numpy(s2_clean[:, y0 : y0 + tile_size, x0 : x0 + tile_size]).unsqueeze(0).to(device)
            logits = model(t_s1, t_s2)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy().astype(np.float32)
            prob_sum[y0 : y0 + tile_size, x0 : x0 + tile_size] += probs * blend
            weight_sum[y0 : y0 + tile_size, x0 : x0 + tile_size] += blend

    probs_full = prob_sum[:h, :w] / np.maximum(weight_sum[:h, :w], 1e-6)
    return np.clip(probs_full, 0.0, 1.0).astype(np.float32)


def build_coastal_ocean_mask(
    dem_m: np.ndarray,
    sea_level_m: float = 0.5,
    coast_edges: tuple[str, ...] = ("east",),
) -> np.ndarray:
    """Identify open coastal ocean pixels connected to specified raster sea boundary edge(s).

    Uses 4-connected component labeling seeded from low-elevation (`DEM <= sea_level_m`)
    pixels touching `coast_edges` (any subset of `"north"`, `"south"`, `"east"`, `"west"`)
    so disconnected inland low-lying river floodplains are NOT accidentally masked out.
    """
    valid_edges = {"north", "south", "east", "west"}
    invalid = set(coast_edges) - valid_edges
    if invalid:
        raise ValueError(f"Invalid coast_edges {invalid}; expected subset of {sorted(valid_edges)}")

    low = (~np.isfinite(dem_m)) | (dem_m <= sea_level_m)
    labeled, num = label(low)
    if num == 0:
        return np.zeros(dem_m.shape, dtype=bool)

    border_labels: set[int] = set()
    if "east" in coast_edges:
        border_labels.update(int(x) for x in np.unique(labeled[:, -1]))
    if "west" in coast_edges:
        border_labels.update(int(x) for x in np.unique(labeled[:, 0]))
    if "north" in coast_edges:
        border_labels.update(int(x) for x in np.unique(labeled[0, :]))
    if "south" in coast_edges:
        border_labels.update(int(x) for x in np.unique(labeled[-1, :]))
    border_labels.discard(0)
    if not border_labels:
        return np.zeros(dem_m.shape, dtype=bool)
    return np.isin(labeled, list(border_labels))


def postprocess_water_mask(
    prob_map: np.ndarray,
    ocean_mask: np.ndarray,
    slope_deg: np.ndarray,
    prob_threshold: float = 0.5,
    slope_threshold_deg: float = 12.0,
    min_component_pixels: int = 20,
) -> tuple[np.ndarray, dict[str, int]]:
    """Apply ocean exclusion, steep-slope radar-shadow masking, and speckle component filtering."""
    raw_inland = (prob_map >= prob_threshold) & (~ocean_mask)
    raw_px = int(raw_inland.sum())

    steep_shadow = raw_inland & (slope_deg >= slope_threshold_deg)
    after_slope = raw_inland & (~steep_shadow)
    slope_removed_px = int(steep_shadow.sum())

    # Mild morphological cleanup to suppress single-pixel SAR speckle
    cleaned = binary_opening(after_slope, structure=np.ones((3, 3), dtype=bool))
    cleaned = binary_closing(cleaned, structure=np.ones((3, 3), dtype=bool))

    # Remove tiny disconnected speckle fragments (< min_component_pixels)
    labeled, num = label(cleaned)
    if num > 0:
        counts = np.bincount(labeled.ravel())
        keep_ids = np.where(counts >= min_component_pixels)[0]
        keep_ids = keep_ids[keep_ids > 0]
        final_mask = np.isin(labeled, keep_ids)
    else:
        final_mask = np.zeros_like(cleaned, dtype=bool)

    speckle_removed_px = max(int(after_slope.sum()) - int(final_mask.sum()), 0)
    stats = {
        "raw_inland_water_px": raw_px,
        "slope_shadow_removed_px": slope_removed_px,
        "speckle_removed_px": speckle_removed_px,
        "final_inland_water_px": int(final_mask.sum()),
    }
    return final_mask.astype(np.uint8), stats


def decompose_temporal_flood(
    pre_water: np.ndarray,
    peak_water: np.ndarray,
    post_water: np.ndarray,
    pixel_area_km2: float = 1e-4,  # 10m x 10m = 100 m^2 = 0.0001 km^2
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Decompose pre/peak/post binary masks into permanent water vs newly inundated flood extent."""
    pre = pre_water.astype(bool)
    peak = peak_water.astype(bool)
    post = post_water.astype(bool)

    permanent_water = pre
    peak_new_flood = peak & (~pre)
    post_residual_flood = post & (~pre)
    receded_flood = peak_new_flood & (~post)

    masks = {
        "permanent_water": permanent_water.astype(np.uint8),
        "peak_total_water": peak.astype(np.uint8),
        "peak_new_flood": peak_new_flood.astype(np.uint8),
        "post_total_water": post.astype(np.uint8),
        "post_residual_flood": post_residual_flood.astype(np.uint8),
        "receded_flood": receded_flood.astype(np.uint8),
    }
    areas_km2 = {
        f"{k}_km2": round(float(v.sum()) * pixel_area_km2, 3)
        for k, v in masks.items()
    }
    return masks, areas_km2


def vectorize_binary_mask(
    mask: np.ndarray,
    transform: Affine,
    crs: str,
    class_label: str,
    min_area_m2: float = 2500.0,
    simplify_tolerance_m: float = 15.0,
) -> gpd.GeoDataFrame:
    """Convert binary raster mask into cleaned metric GeoDataFrame polygons."""
    records: list[dict[str, Any]] = []
    for geom_dict, val in shapes(mask.astype(np.uint8), mask=(mask > 0), transform=transform):
        if val != 1:
            continue
        geom = shape(geom_dict)
        if geom.area < min_area_m2:
            continue
        if simplify_tolerance_m > 0:
            geom = geom.simplify(simplify_tolerance_m, preserve_topology=True)
        if not geom.is_empty and geom.is_valid:
            records.append(
                {
                    "class": class_label,
                    "area_km2": round(float(geom.area) / 1e6, 5),
                    "geometry": geom,
                }
            )
    if not records:
        return gpd.GeoDataFrame({"class": [], "area_km2": [], "geometry": []}, crs=crs)
    return gpd.GeoDataFrame(records, crs=crs)


def save_mask_geotiff(
    path: str | Any,
    mask: np.ndarray,
    reference_tif: str | Any,
    dtype: str = "uint8",
) -> None:
    with rasterio.open(reference_tif) as src:
        profile = src.profile.copy()
    profile.update(count=1, dtype=dtype, nodata=None, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(mask.astype(dtype), 1)
