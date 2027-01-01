"""Lightweight hydrological telemetry loader and summary analytics for Digital Twin readiness.

Kept strictly inside `vietflood.schemas` (Pydantic + stdlib only) so the Streamlit Digital
Shadow dashboard can validate and visualize river/rain gauge bundles without importing
heavy ML or GDAL dependencies (`torch`, `rasterio`, `geopandas`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vietflood.schemas.hydro_telemetry import AssimilationPayload, HydroStationMetadata


def load_assimilation_payload(path: Path) -> AssimilationPayload:
    """Read and strictly validate a hydrological telemetry JSON bundle against AssimilationPayload."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return AssimilationPayload.model_validate(raw)


def classify_alarm_level(water_level_m: float, station: HydroStationMetadata) -> str:
    """Classify a river stage observation against Vietnamese NCHMF Alarm Levels I / II / III."""
    if station.alarm_level_3_m is not None and water_level_m >= station.alarm_level_3_m:
        return "Above Alarm III"
    if station.alarm_level_2_m is not None and water_level_m >= station.alarm_level_2_m:
        return "Alarm II–III"
    if station.alarm_level_1_m is not None and water_level_m >= station.alarm_level_1_m:
        return "Alarm I–II"
    return "Below Alarm I"


def summarize_assimilation_bundle(payload: AssimilationPayload) -> dict[str, Any]:
    """Compute headline hydrological summary metrics for a validated AssimilationPayload."""
    station = payload.stations[0]
    river_obs = [o for o in payload.river_observations if o.quality_flag != "missing"]
    rain_obs = [o for o in payload.rain_observations if o.quality_flag != "missing"]

    if river_obs:
        peak_river = max(river_obs, key=lambda o: o.water_level_m)
        peak_stage_m: float | None = round(peak_river.water_level_m, 2)
        peak_stage_ts: str | None = peak_river.timestamp_utc.isoformat()
        peak_status = classify_alarm_level(peak_river.water_level_m, station)
        exceed_a3 = (
            round(peak_river.water_level_m - station.alarm_level_3_m, 2)
            if station.alarm_level_3_m is not None
            else None
        )
    else:
        peak_stage_m = None
        peak_stage_ts = None
        peak_status = "No River Observations"
        exceed_a3 = None

    peak_rain_24h = round(max((o.rainfall_mm_24h for o in rain_obs), default=0.0), 1)
    peak_rain_1h = round(max((o.rainfall_mm_1h for o in rain_obs), default=0.0), 1)

    return {
        "station_id": station.station_id,
        "station_name": station.station_name,
        "basin_name": station.basin_name,
        "alarm_level_1_m": station.alarm_level_1_m,
        "alarm_level_2_m": station.alarm_level_2_m,
        "alarm_level_3_m": station.alarm_level_3_m,
        "peak_water_level_m": peak_stage_m,
        "peak_water_timestamp_utc": peak_stage_ts,
        "exceedance_above_alarm3_m": exceed_a3,
        "peak_alarm_status": peak_status,
        "peak_rainfall_24h_mm": peak_rain_24h,
        "peak_rainfall_1h_mm": peak_rain_1h,
        "satellite_extent_km2": payload.satellite_extent_km2,
        "satellite_sensor_mode": payload.satellite_sensor_mode,
        "num_river_observations": len(river_obs),
        "num_rain_observations": len(rain_obs),
    }
