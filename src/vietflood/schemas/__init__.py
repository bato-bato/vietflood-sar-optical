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
from vietflood.schemas.telemetry_assimilation import (
    classify_alarm_level,
    load_assimilation_payload,
    summarize_assimilation_bundle,
)

__all__ = [
    "AssimilationPayload",
    "HydroStationMetadata",
    "InferenceRoutingMode",
    "RainGaugeObservation",
    "RiverGaugeObservation",
    "SpaceToGroundHandoff",
    "classify_alarm_level",
    "load_assimilation_payload",
    "summarize_assimilation_bundle",
]
