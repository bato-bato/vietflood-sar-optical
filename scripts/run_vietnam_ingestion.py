"""CLI script for Issue #5: Vietnam EO ingestion, Space-to-Ground handoff, and Domain Shift Audit."""

from __future__ import annotations

import json
from pathlib import Path

from vietflood.config import load_config
from vietflood.ingestion.domain_shift import run_domain_shift_audit
from vietflood.ingestion.gee_client import check_gee_available
from vietflood.ingestion.handoff import (
    generate_handoff_packets_from_ingestion,
    resolve_inference_modes,
    save_handoff_packets,
)
from vietflood.ingestion.planetary_computer import ingest_vietnam_flood_event


def main() -> None:
    cfg = load_config("configs/default.yaml")
    gee_ok, gee_msg = check_gee_available()
    print(f"GEE status: {gee_ok} ({gee_msg})")

    vn_dir = Path(cfg.project.vietnam_data_dir) / cfg.vietnam_case.name
    metadata = ingest_vietnam_flood_event(
        output_dir=vn_dir,
        bbox_wgs84=cfg.vietnam_case.bbox,
        windows={
            "pre_flood": cfg.vietnam_case.windows.pre_flood,
            "peak_flood": cfg.vietnam_case.windows.peak_flood,
            "post_flood": cfg.vietnam_case.windows.post_flood,
        },
        metric_crs=cfg.vietnam_case.metric_crs,
        resolution_m=cfg.vietnam_case.resolution_m,
        preferred_s1_dates={
            "pre_flood": "2020-09-24",
            "peak_flood": "2020-10-18",
            "post_flood": "2020-11-23",
        },
    )

    handoff_packets = generate_handoff_packets_from_ingestion(metadata)
    handoff_path = Path(cfg.project.outputs_dir) / "space_to_ground_handoff.json"
    save_handoff_packets(handoff_packets, handoff_path)
    modes = resolve_inference_modes(
        handoff_packets, cloud_threshold=cfg.vietnam_case.optical_cloud_fallback_threshold
    )
    print("Resolved Space-to-Ground inference modes:", {k: str(v) for k, v in modes.items()})

    audit = run_domain_shift_audit(
        sen1floods11_root=Path(cfg.project.raw_sen1floods11_dir),
        vietnam_metadata=metadata,
        reports_dir=Path(cfg.project.reports_dir),
    )
    print("Inland (DEM > 1 m) Domain shift vs Sen1Floods11 All (VV median shift dB):")
    for p in ("pre_flood", "peak_flood", "post_flood"):
        st = audit["vs_sen1floods11_all_inland"][p]["VV"]
        print(
            f"  {p:11s}: ref={st['ref_median_db']:.2f} dB, vn_inland={st['target_median_db']:.2f} dB, "
            f"shift={st['median_shift_db']:+.2f} dB, p05={st['target_p05_db']:.2f} dB, KS={st['ks_statistic']:.4f}"
        )
    print(json.dumps(metadata["grid"], indent=2))


if __name__ == "__main__":
    main()
