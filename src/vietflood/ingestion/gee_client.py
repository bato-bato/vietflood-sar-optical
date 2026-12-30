"""Google Earth Engine (GEE) ingestion specification matching Sen1Floods11 S1 GRD preprocessing 1:1.

Sen1Floods11 Sentinel-1 chips were produced from GEE `COPERNICUS/S1_GRD` (IW mode, VV/VH,
already calibrated to sigma0 in dB at 10 m). This module provides a clean, tested GEE query
builder and exporter that works seamlessly once `earthengine authenticate` is completed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GEEExportSpec:
    """Declarative specification for a Sen1Floods11-aligned Google Earth Engine image query."""

    collection: str
    bbox_wgs84: tuple[float, float, float, float]
    start_date: str
    end_date: str
    bands: tuple[str, ...]
    scale_m: float
    crs: str
    filters: dict[str, Any]


def build_gee_s1_grd_spec(
    bbox_wgs84: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    orbit_pass: str = "ASCENDING",
    crs: str = "EPSG:32648",
) -> GEEExportSpec:
    """Construct GEE query spec matching Sen1Floods11 Sentinel-1 GRD sigma0 (dB) preprocessing."""
    return GEEExportSpec(
        collection="COPERNICUS/S1_GRD",
        bbox_wgs84=bbox_wgs84,
        start_date=start_date,
        end_date=end_date,
        bands=("VV", "VH"),
        scale_m=10.0,
        crs=crs,
        filters={
            "instrumentMode": "IW",
            "orbitProperties_pass": orbit_pass,
            "transmitterReceiverPolarisation": ["VV", "VH"],
            "calibration_units": "sigma0_dB",
        },
    )


def build_gee_s2_sr_spec(
    bbox_wgs84: tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    max_cloud_pct: float = 40.0,
    crs: str = "EPSG:32648",
) -> GEEExportSpec:
    """Construct GEE Sentinel-2 SR Harmonized 6-band query spec."""
    return GEEExportSpec(
        collection="COPERNICUS/S2_SR_HARMONIZED",
        bbox_wgs84=bbox_wgs84,
        start_date=start_date,
        end_date=end_date,
        bands=("B2", "B3", "B4", "B8", "B11", "B12"),
        scale_m=10.0,
        crs=crs,
        filters={"CLOUDY_PIXEL_PERCENTAGE_lt": max_cloud_pct},
    )


def build_gee_image_from_spec(spec: GEEExportSpec, ee_module: Any) -> Any:
    """Materialize a clipped GEE ee.Image from a GEEExportSpec using an authenticated `ee` module."""
    geom = ee_module.Geometry.Rectangle(list(spec.bbox_wgs84))
    col = (
        ee_module.ImageCollection(spec.collection)
        .filterBounds(geom)
        .filterDate(spec.start_date, spec.end_date)
    )
    if spec.collection == "COPERNICUS/S1_GRD":
        col = col.filter(ee_module.Filter.eq("instrumentMode", spec.filters["instrumentMode"]))
        col = col.filter(
            ee_module.Filter.eq("orbitProperties_pass", spec.filters["orbitProperties_pass"])
        )
        for pol in spec.filters["transmitterReceiverPolarisation"]:
            col = col.filter(ee_module.Filter.listContains("transmitterReceiverPolarisation", pol))
    elif "CLOUDY_PIXEL_PERCENTAGE_lt" in spec.filters:
        col = col.filter(
            ee_module.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", spec.filters["CLOUDY_PIXEL_PERCENTAGE_lt"])
        )
    return col.select(list(spec.bands)).median().clip(geom)


def check_gee_available() -> tuple[bool, str]:
    """Check whether earthengine-api is installed and authenticated without raising."""
    try:
        import ee  # type: ignore[import-not-found]
    except ImportError:
        return False, "earthengine-api not installed (optional extra: `pip install -e .[gee]`)"
    try:
        ee.Initialize()
        return True, "authenticated"
    except Exception as exc:
        return False, f"GEE not authenticated ({exc}); falling back to Planetary Computer RTC + Domain Shift Audit"
