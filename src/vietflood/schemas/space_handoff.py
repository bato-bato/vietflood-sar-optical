"""Space-to-Ground Handoff Schema.

Shared contract between the sister repository `cubesat-onboard-edge-ai` (Space Segment)
and `vietflood-sar-optical` (Ground Segment). When an onboard CubeSat Edge AI screener
flags an optical capture as heavily clouded or discards it before downlink, this payload
triggers SAR-priority flood inference on the ground segment.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class InferenceRoutingMode(StrEnum):
    """Ground-segment inference mode selected based on onboard cloud screening."""

    SAR_OPTICAL_FUSION = "sar_optical_fusion"
    SAR_PRIORITY_FALLBACK = "sar_priority_fallback"


class SpaceToGroundHandoff(BaseModel):
    """Metadata packet emitted by onboard CubeSat cloud screening for ground tasking."""

    schema_version: str = Field("1.0.0", pattern=r"^\d+\.\d+\.\d+$")
    scene_id: str = Field(..., min_length=1)
    satellite_id: str = Field("CUBESAT-3U-SIM", min_length=1)
    acquisition_time_utc: datetime
    aoi_bbox_wgs84: tuple[float, float, float, float] = Field(
        ..., description="[min_lon, min_lat, max_lon, max_lat] in EPSG:4326"
    )
    predicted_cloud_fraction: float = Field(..., ge=0.0, le=1.0)
    onboard_decision: str = Field(
        ..., pattern=r"^(downlink_priority|downlink_standard|discard_cloudy)$"
    )
    optical_downlinked: bool = Field(
        ..., description="False if discarded onboard due to heavy cloud cover"
    )
    edge_model_precision: str = Field("int8", pattern=r"^(fp32|fp16|int8|heuristic)$")

    def recommend_ground_mode(self, cloud_threshold: float = 0.40) -> InferenceRoutingMode:
        """Select SAR-priority fallback if optical frame was dropped or exceeds cloud limit."""
        if (not self.optical_downlinked) or self.onboard_decision == "discard_cloudy":
            return InferenceRoutingMode.SAR_PRIORITY_FALLBACK
        if self.predicted_cloud_fraction >= cloud_threshold:
            return InferenceRoutingMode.SAR_PRIORITY_FALLBACK
        return InferenceRoutingMode.SAR_OPTICAL_FUSION
