"""Vietnam Earth Observation ingestion, GEE alignment, Space-to-Ground handoff, and Domain Shift Audit."""

from vietflood.ingestion.domain_shift import (
    calibrate_rtc_to_reference_db,
    compute_domain_shift_stats,
)
from vietflood.ingestion.gee_client import (
    GEEExportSpec,
    build_gee_s1_grd_spec,
    build_gee_s2_sr_spec,
)
from vietflood.ingestion.handoff import (
    load_handoff_packets,
    resolve_inference_modes,
    save_handoff_packets,
)
from vietflood.ingestion.planetary_computer import (
    TargetGrid,
    build_target_grid,
    ingest_vietnam_flood_event,
    linear_gamma0_to_db,
)

__all__ = [
    "GEEExportSpec",
    "TargetGrid",
    "build_gee_s1_grd_spec",
    "build_gee_s2_sr_spec",
    "build_target_grid",
    "calibrate_rtc_to_reference_db",
    "compute_domain_shift_stats",
    "ingest_vietnam_flood_event",
    "linear_gamma0_to_db",
    "load_handoff_packets",
    "resolve_inference_modes",
    "save_handoff_packets",
]
