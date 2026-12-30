"""Typed configuration loader for VietFlood SAR-Optical."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str = "vietflood-sar-optical"
    seed: int = 42
    data_dir: Path = Path("data")
    raw_sen1floods11_dir: Path = Path("data/raw/sen1floods11")
    vietnam_data_dir: Path = Path("data/vietnam")
    checkpoints_dir: Path = Path("checkpoints")
    reports_dir: Path = Path("reports")
    outputs_dir: Path = Path("outputs/vietnam_case")


class Sen1Floods11Config(BaseModel):
    gcs_base_url: str = "https://storage.googleapis.com/sen1floods11/v1.1"
    invalid_label_value: int = -1
    s2_selected_band_indices: list[int] = Field(default_factory=lambda: [1, 2, 3, 7, 11, 12])
    s2_selected_band_names: list[str] = Field(
        default_factory=lambda: ["B02", "B03", "B04", "B08", "B11", "B12"]
    )
    s1_band_names: list[str] = Field(default_factory=lambda: ["VV", "VH"])
    s1_clip_db: tuple[float, float] = (-30.0, 5.0)
    s2_scale_factor: float = 10000.0
    s2_clip_reflectance: tuple[float, float] = (0.0, 1.0)


class CloudOcclusionConfig(BaseModel):
    coverages: list[float] = Field(default_factory=lambda: [0.0, 0.3, 0.6, 0.9])
    base_seed: int = 2026


class VietnamWindowsConfig(BaseModel):
    pre_flood: str
    peak_flood: str
    post_flood: str


class VietnamCaseConfig(BaseModel):
    name: str
    description: str
    bbox: tuple[float, float, float, float]
    metric_crs: str = "EPSG:32648"
    resolution_m: float = 10.0
    slope_shadow_threshold_deg: float = 12.0
    optical_cloud_fallback_threshold: float = 0.40
    windows: VietnamWindowsConfig


class AppConfig(BaseModel):
    project: ProjectConfig
    sen1floods11: Sen1Floods11Config
    cloud_occlusion: CloudOcclusionConfig
    vietnam_case: VietnamCaseConfig


def load_config(path: str | Path = "configs/default.yaml") -> AppConfig:
    """Load and validate YAML configuration into an AppConfig model."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)
    return AppConfig.model_validate(raw)
