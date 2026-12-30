"""Pydantic schemas for telemetry assimilation and space-to-ground handoff."""

from vietflood.schemas.hydro_telemetry import (
    AssimilationPayload,
    HydroStationMetadata,
    RainGaugeObservation,
    RiverGaugeObservation,
)
from vietflood.schemas.space_handoff import (
    InferenceRoutingMode,
    SpaceToGroundHandoff,
)

__all__ = [
    "AssimilationPayload",
    "HydroStationMetadata",
    "InferenceRoutingMode",
    "RainGaugeObservation",
    "RiverGaugeObservation",
    "SpaceToGroundHandoff",
]
