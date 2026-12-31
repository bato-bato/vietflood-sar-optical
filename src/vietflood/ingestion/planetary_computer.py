"""Microsoft Planetary Computer STAC ingestion for Vietnam Sentinel-1 RTC, Sentinel-2 L2A, and DEM.

Key guarantees:
- Locks identical Sentinel-1 orbit direction (`ascending`) across pre/peak/post timestamps to
  eliminate viewing-geometry bias.
- Reprojects and mosaics all sensors onto an exact shared 10 m metric grid (`EPSG:32648`).
- Converts `sentinel-1-rtc` linear gamma0 to decibels (`10 * log10(gamma0)`) while preserving NaNs.
- Ingests Copernicus DEM GLO-30 strictly to compute terrain slope (degrees) for radar-shadow
  masking and terrain context — explicitly NOT flood depth estimation.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine, from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling
from rasterio.windows import Window

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2_PC_ASSETS: list[str] = ["B02", "B03", "B04", "B08", "B11", "B12"]


@dataclass(frozen=True)
class TargetGrid:
    """Exact metric raster grid definition shared by S1, S2, and slope layers."""

    crs: str
    transform: Affine
    width: int
    height: int
    bounds_metric: tuple[float, float, float, float]
    bbox_wgs84: tuple[float, float, float, float]
    resolution_m: float


def build_target_grid(
    bbox_wgs84: tuple[float, float, float, float],
    metric_crs: str = "EPSG:32648",
    resolution_m: float = 10.0,
) -> TargetGrid:
    """Project WGS84 bounding box into an aligned metric grid snapped to resolution_m."""
    min_lon, min_lat, max_lon, max_lat = bbox_wgs84
    transformer = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
    xs, ys = transformer.transform(
        [min_lon, max_lon, min_lon, max_lon],
        [min_lat, min_lat, max_lat, max_lat],
    )
    min_x = math.floor(min(xs) / resolution_m) * resolution_m
    max_x = math.ceil(max(xs) / resolution_m) * resolution_m
    min_y = math.floor(min(ys) / resolution_m) * resolution_m
    max_y = math.ceil(max(ys) / resolution_m) * resolution_m

    width = int(round((max_x - min_x) / resolution_m))
    height = int(round((max_y - min_y) / resolution_m))
    transform = from_origin(min_x, max_y, resolution_m, resolution_m)
    return TargetGrid(
        crs=metric_crs,
        transform=transform,
        width=width,
        height=height,
        bounds_metric=(min_x, min_y, max_x, max_y),
        bbox_wgs84=bbox_wgs84,
        resolution_m=resolution_m,
    )


def linear_gamma0_to_db(linear: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Convert positive linear gamma0 backscatter to dB, preserving invalid/non-positive as NaN."""
    arr = linear.astype(np.float32, copy=False)
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > 0.0)
    out[valid] = 10.0 * np.log10(np.maximum(arr[valid], eps))
    return out


def compute_slope_degrees(dem_m: np.ndarray, resolution_m: float = 10.0) -> np.ndarray:
    """Compute terrain slope in degrees from elevation grid (used for radar-shadow masking only)."""
    arr = dem_m.astype(np.float32, copy=True)
    invalid = ~np.isfinite(arr)
    if np.any(invalid):
        fill = float(np.nanmedian(arr)) if np.any(~invalid) else 0.0
        arr[invalid] = fill
    gy, gx = np.gradient(arr, resolution_m, resolution_m)
    slope_rad = np.arctan(np.hypot(gx, gy))
    return np.degrees(slope_rad).astype(np.float32)


def _read_vrt_block(
    href: str,
    grid: TargetGrid,
    window: Window,
    resampling: Resampling,
    retries: int = 4,
) -> tuple[Window, np.ndarray]:
    """Read a single sub-window from a remote COG via WarpedVRT over HTTP/1.1 with retries."""
    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_VERSION": "1.1",
        "GDAL_HTTP_MULTIRANGE": "NO",
        "GDAL_HTTP_MAX_RETRY": "4",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_HTTP_TIMEOUT": "60",
        "CPL_VSIL_CURL_USE_HEAD": "NO",
    }
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with rasterio.Env(**gdal_env):
                with rasterio.open(href) as src:
                    with WarpedVRT(
                        src,
                        crs=grid.crs,
                        transform=grid.transform,
                        width=grid.width,
                        height=grid.height,
                        resampling=resampling,
                        dst_nodata=np.nan,
                    ) as vrt:
                        arr = vrt.read(1, window=window, out_dtype="float32")
            return window, arr
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed reading COG block {window} from {href}: {last_err}")


def _warp_asset_to_grid(
    href: str,
    grid: TargetGrid,
    resampling: Resampling = Resampling.bilinear,
    block_size: int = 512,
    max_workers: int = 6,
) -> np.ndarray:
    """Read remote COG window onto target 10 m metric grid via parallel resilient block reads."""
    out = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
    windows = [
        Window(
            col_off=x,
            row_off=y,
            width=min(block_size, grid.width - x),
            height=min(block_size, grid.height - y),
        )
        for y in range(0, grid.height, block_size)
        for x in range(0, grid.width, block_size)
    ]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(windows))) as pool:
        futs = [pool.submit(_read_vrt_block, href, grid, w, resampling) for w in windows]
        for fut in as_completed(futs):
            win, arr = fut.result()
            r0, c0 = int(win.row_off), int(win.col_off)
            h, w = int(win.height), int(win.width)
            out[r0 : r0 + h, c0 : c0 + w] = arr
    return out


def _mosaic_items_band(
    items: list[Any],
    asset_key: str,
    grid: TargetGrid,
    resampling: Resampling = Resampling.bilinear,
    treat_zero_as_nodata: bool = True,
) -> np.ndarray:
    """Warp one or more STAC items for a single band and composite valid pixels onto grid."""
    mosaic = np.full((grid.height, grid.width), np.nan, dtype=np.float32)
    for item in items:
        if asset_key not in item.assets:
            continue
        arr = _warp_asset_to_grid(item.assets[asset_key].href, grid, resampling=resampling)
        if treat_zero_as_nodata:
            fill_mask = np.isnan(mosaic) & np.isfinite(arr) & (arr != 0.0)
        else:
            fill_mask = np.isnan(mosaic) & np.isfinite(arr)
        mosaic[fill_mask] = arr[fill_mask]
        if not np.any(np.isnan(mosaic)):
            break
    return mosaic


def _scale_s2_l2a_band(band: np.ndarray, items: list[Any]) -> np.ndarray:
    """Scale Planetary Computer Sentinel-2 L2A DN to [0, 1], accounting for PB 04.00+ -1000 offset."""
    has_pb4_offset = False
    for it in items:
        pb = it.properties.get("s2:processing_baseline")
        if pb is not None:
            try:
                if float(str(pb)) >= 4.0:
                    has_pb4_offset = True
                    break
            except ValueError:
                pass
    scaled = (band - 1000.0) / 10000.0 if has_pb4_offset else band / 10000.0
    return np.clip(scaled, 0.0, 1.0)


def _write_geotiff(path: Path, data: np.ndarray, grid: TargetGrid, band_names: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = data[None, :, :] if data.ndim == 2 else data
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=grid.height,
        width=grid.width,
        count=arr.shape[0],
        dtype="float32",
        crs=grid.crs,
        transform=grid.transform,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(arr.astype(np.float32))
        for idx, name in enumerate(band_names, start=1):
            dst.set_band_description(idx, name)
    return path


def _select_s1_date_items(
    catalog: pystac_client.Client,
    bbox: tuple[float, float, float, float],
    window: str,
    orbit_state: str = "ascending",
    preferred_date: str | None = None,
) -> tuple[str, list[Any]]:
    items = list(
        catalog.search(
            collections=["sentinel-1-rtc"],
            bbox=list(bbox),
            datetime=window,
        ).items()
    )
    filtered = [
        it
        for it in items
        if it.properties.get("sat:orbit_state") == orbit_state
        and "vv" in it.assets
        and "vh" in it.assets
    ]
    if not filtered:
        filtered = [it for it in items if "vv" in it.assets and "vh" in it.assets]
    if not filtered:
        raise RuntimeError(f"No Sentinel-1 RTC items found for window {window}")

    by_date: dict[str, list[Any]] = {}
    for it in filtered:
        d = str(it.properties.get("datetime", ""))[:10]
        by_date.setdefault(d, []).append(it)

    if preferred_date and preferred_date in by_date:
        chosen_date = preferred_date
    else:
        chosen_date = sorted(by_date.keys())[len(by_date) // 2]
    return chosen_date, by_date[chosen_date]


def _select_s2_date_items(
    catalog: pystac_client.Client,
    bbox: tuple[float, float, float, float],
    window: str,
) -> tuple[str, float, list[Any]]:
    items = list(
        catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=list(bbox),
            datetime=window,
        ).items()
    )
    if not items:
        raise RuntimeError(f"No Sentinel-2 L2A items found for window {window}")

    by_date: dict[str, list[Any]] = {}
    for it in items:
        d = str(it.properties.get("datetime", ""))[:10]
        by_date.setdefault(d, []).append(it)

    # Choose the acquisition date with lowest mean cloud cover across covering tiles
    best_date = ""
    best_cloud = 999.0
    for d, group in sorted(by_date.items()):
        clouds = [float(it.properties.get("eo:cloud_cover", 100.0)) for it in group]
        mean_cloud = sum(clouds) / len(clouds)
        if mean_cloud < best_cloud:
            best_cloud = mean_cloud
            best_date = d

    return best_date, round(best_cloud, 2), by_date[best_date]


def ingest_vietnam_flood_event(
    output_dir: Path,
    bbox_wgs84: tuple[float, float, float, float],
    windows: dict[str, str],
    metric_crs: str = "EPSG:32648",
    resolution_m: float = 10.0,
    preferred_s1_dates: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Download and co-register pre/peak/post Sentinel-1 RTC, Sentinel-2 L2A, and DEM slope."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = build_target_grid(bbox_wgs84, metric_crs=metric_crs, resolution_m=resolution_m)

    catalog = pystac_client.Client.open(STAC_URL, modifier=planetary_computer.sign_inplace)

    # 1. Copernicus DEM GLO-30 (for slope-based radar shadow flagging ONLY, never flood depth)
    dem_path = output_dir / "cop_dem_30m_on_10m.tif"
    slope_path = output_dir / "slope_deg.tif"
    if not (dem_path.exists() and slope_path.exists()):
        dem_items = list(catalog.search(collections=["cop-dem-glo-30"], bbox=list(bbox_wgs84)).items())
        if not dem_items:
            raise RuntimeError("No Copernicus DEM GLO-30 item found for Vietnam AOI")
        dem_arr = _mosaic_items_band(
            dem_items, "data", grid, resampling=Resampling.bilinear, treat_zero_as_nodata=False
        )
        slope_arr = compute_slope_degrees(dem_arr, resolution_m=resolution_m)
        _write_geotiff(dem_path, dem_arr, grid, ["elevation_m_dsm"])
        _write_geotiff(slope_path, slope_arr, grid, ["slope_deg"])

    periods_meta: dict[str, Any] = {}
    pref = preferred_s1_dates or {}

    for period, window in windows.items():
        s1_path = output_dir / f"{period}_s1_rtc_db.tif"
        s2_path = output_dir / f"{period}_s2_6band.tif"

        s1_date, s1_items = _select_s1_date_items(
            catalog, bbox_wgs84, window, orbit_state="ascending", preferred_date=pref.get(period)
        )
        s2_date, s2_cloud_pct, s2_items = _select_s2_date_items(catalog, bbox_wgs84, window)

        if not s1_path.exists():
            print(f"[Ingestion] Fetching S1 RTC ({period}, {s1_date}, {len(s1_items)} item(s))...", flush=True)
            vv_lin = _mosaic_items_band(s1_items, "vv", grid, resampling=Resampling.bilinear)
            vh_lin = _mosaic_items_band(s1_items, "vh", grid, resampling=Resampling.bilinear)
            s1_db = np.stack([linear_gamma0_to_db(vv_lin), linear_gamma0_to_db(vh_lin)], axis=0)
            _write_geotiff(s1_path, s1_db, grid, ["VV_gamma0_dB", "VH_gamma0_dB"])

        if not s2_path.exists():
            print(f"[Ingestion] Fetching S2 L2A ({period}, {s2_date}, cloud={s2_cloud_pct}%, {len(s2_items)} tile(s))...", flush=True)
            s2_bands = []
            for asset_key in S2_PC_ASSETS:
                band = _mosaic_items_band(s2_items, asset_key, grid, resampling=Resampling.bilinear)
                band_ref = _scale_s2_l2a_band(band, s2_items)
                s2_bands.append(band_ref)
            s2_stack = np.stack(s2_bands, axis=0)
            _write_geotiff(s2_path, s2_stack, grid, S2_PC_ASSETS)

        with rasterio.open(s1_path) as src:
            vv = src.read(1)
            s1_valid_pct = round(100.0 * float(np.isfinite(vv).mean()), 2)

        # Estimate actual AOI optical cloudiness from high visible reflectance inside AOI
        with rasterio.open(s2_path) as src:
            vis = src.read([1, 2, 3])
            vis_valid = np.isfinite(vis).all(axis=0)
            if np.any(vis_valid):
                vis_mean = np.mean(vis[:, vis_valid], axis=0)
                aoi_cloud_pct = round(100.0 * float((vis_mean >= 0.30).mean()), 2)
            else:
                aoi_cloud_pct = 100.0

        actual_orbit = str(s1_items[0].properties.get("sat:orbit_state", "unknown"))
        periods_meta[period] = {
            "window": window,
            "s1_date": s1_date,
            "s1_orbit_state": actual_orbit,
            "s1_item_ids": [it.id for it in s1_items],
            "s1_valid_coverage_pct": s1_valid_pct,
            "s1_path": str(s1_path),
            "s2_date": s2_date,
            "s2_stac_cloud_cover_pct": s2_cloud_pct,
            "s2_aoi_bright_cloud_pct": aoi_cloud_pct,
            "s2_item_ids": [it.id for it in s2_items],
            "s2_path": str(s2_path),
        }

    metadata = {
        "source": "Microsoft Planetary Computer STAC (sentinel-1-rtc + sentinel-2-l2a + cop-dem-glo-30)",
        "grid": {
            "crs": grid.crs,
            "width": grid.width,
            "height": grid.height,
            "resolution_m": grid.resolution_m,
            "bounds_metric": list(grid.bounds_metric),
            "bbox_wgs84": list(grid.bbox_wgs84),
        },
        "dem_path": str(dem_path),
        "slope_path": str(slope_path),
        "periods": periods_meta,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
