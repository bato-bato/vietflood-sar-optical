"""Space-to-Ground Handoff consumer connecting `cubesat-onboard-edge-ai` to ground flood inference."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vietflood.schemas import InferenceRoutingMode, SpaceToGroundHandoff


def generate_handoff_packets_from_ingestion(
    ingestion_metadata: dict[str, Any],
    cloud_discard_threshold: float = 0.70,
) -> dict[str, SpaceToGroundHandoff]:
    """Simulate onboard CubeSat Edge AI handoff metadata matching real Vietnam cloud fractions."""
    bbox = tuple(float(v) for v in ingestion_metadata["grid"]["bbox_wgs84"])
    packets: dict[str, SpaceToGroundHandoff] = {}
    for period, info in ingestion_metadata["periods"].items():
        # Use measured AOI optical cloud fraction (0..1)
        cloud_frac = round(min(max(float(info["s2_aoi_bright_cloud_pct"]) / 100.0, 0.0), 1.0), 4)
        if cloud_frac >= cloud_discard_threshold:
            decision = "discard_cloudy"
            downlinked = False
        elif cloud_frac <= 0.25:
            decision = "downlink_priority"
            downlinked = True
        else:
            decision = "downlink_standard"
            downlinked = True

        dt = datetime.fromisoformat(f"{info['s2_date']}T03:18:00+00:00").astimezone(UTC)
        packets[period] = SpaceToGroundHandoff(
            scene_id=f"{period}_{info['s2_item_ids'][0]}",
            satellite_id="VINSPACE-3U-EDGE-SIM",
            acquisition_time_utc=dt,
            aoi_bbox_wgs84=(bbox[0], bbox[1], bbox[2], bbox[3]),
            predicted_cloud_fraction=cloud_frac,
            onboard_decision=decision,
            optical_downlinked=downlinked,
            edge_model_precision="int8",
        )
    return packets


def save_handoff_packets(packets: dict[str, SpaceToGroundHandoff], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = {k: v.model_dump(mode="json") for k, v in packets.items()}
    path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
    return path


def load_handoff_packets(path: Path) -> dict[str, SpaceToGroundHandoff]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: SpaceToGroundHandoff.model_validate(v) for k, v in raw.items()}


def resolve_inference_modes(
    packets: dict[str, SpaceToGroundHandoff],
    cloud_threshold: float = 0.40,
) -> dict[str, InferenceRoutingMode]:
    """Determine whether each acquisition runs SAR+Optical Fusion or SAR-Priority Fallback."""
    return {
        period: pkt.recommend_ground_mode(cloud_threshold=cloud_threshold)
        for period, pkt in packets.items()
    }
