"""Hydrological Telemetry Assimilation Schema.

Defines the real-time ground telemetry required to evolve this Geospatial Digital
Shadow (one-way satellite observation) into a predictive Operational Digital Twin
capable of calibrating hydrodynamic/hydrological flood models.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class HydroStationMetadata(BaseModel):
    """Metadata for a physical meteorological or hydrological gauging station."""

    station_id: str = Field(..., min_length=2, description="Unique station identifier (e.g., NCHMF code)")
    station_name: str = Field(..., min_length=2)
    basin_name: str = Field(..., description="River basin name, e.g., Kien Giang - Nhat Le")
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    datum_m: float = Field(0.0, description="Vertical reference datum offset in meters (e.g., Hon Dau datum)")
    alarm_level_1_m: float | None = Field(default=None, ge=0.0)
    alarm_level_2_m: float | None = Field(default=None, ge=0.0)
    alarm_level_3_m: float | None = Field(default=None, ge=0.0)


class RainGaugeObservation(BaseModel):
    """Time-stamped rainfall telemetry from an automatic rain gauge (AWS)."""

    station_id: str
    timestamp_utc: datetime
    rainfall_mm_1h: float = Field(..., ge=0.0, le=500.0)
    rainfall_mm_24h: float = Field(..., ge=0.0, le=2000.0)
    quality_flag: Literal["good", "suspect", "missing"] = "good"


class RiverGaugeObservation(BaseModel):
    """Time-stamped river stage and optional discharge telemetry."""

    station_id: str
    timestamp_utc: datetime
    water_level_m: float = Field(..., ge=-5.0, le=50.0, description="Stage height relative to station datum")
    discharge_m3s: float | None = Field(default=None, ge=0.0, description="River discharge in m^3/s if rated")
    quality_flag: Literal["good", "suspect", "missing"] = "good"


class AssimilationPayload(BaseModel):
    """Full telemetry bundle required for closed-loop Digital Twin assimilation.

    Without live hydrological observations calibrating a hydraulic model, satellite-only
    mapping remains a Geospatial Digital Shadow (one-way observational update).
    """

    schema_version: str = Field("1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    aoi_name: str
    window_start_utc: datetime
    window_end_utc: datetime
    satellite_extent_km2: float = Field(..., ge=0.0)
    satellite_sensor_mode: Literal["sar_only", "optical_only", "sar_optical_fusion"]
    stations: list[HydroStationMetadata] = Field(..., min_length=1)
    rain_observations: list[RainGaugeObservation] = Field(default_factory=list)
    river_observations: list[RiverGaugeObservation] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_time_window_and_station_refs(self) -> AssimilationPayload:
        if self.window_end_utc <= self.window_start_utc:
            raise ValueError("window_end_utc must be strictly later than window_start_utc")
        known_ids = {s.station_id for s in self.stations}
        for obs in self.rain_observations:
            if obs.station_id not in known_ids:
                raise ValueError(f"Unknown rain gauge station_id: {obs.station_id}")
        for obs in self.river_observations:
            if obs.station_id not in known_ids:
                raise ValueError(f"Unknown river gauge station_id: {obs.station_id}")
        return self
