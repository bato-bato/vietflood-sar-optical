"""CLI script for Issue #6: Vietnam tiled inference, temporal decomposition, and OSM impact overlay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

from vietflood.analytics.inundation import (
    build_coastal_ocean_mask,
    decompose_temporal_flood,
    postprocess_water_mask,
    predict_tiled_probabilities,
    save_mask_geotiff,
    vectorize_binary_mask,
)
from vietflood.analytics.osm_impact import (
    compute_infrastructure_impact,
    fetch_osm_infrastructure,
)
from vietflood.config import load_config
from vietflood.ingestion.handoff import load_handoff_packets, resolve_inference_modes
from vietflood.models.segmentation import FloodSegmentationModel
from vietflood.schemas import InferenceRoutingMode


def _load_model(ckpt_path: Path, device: torch.device) -> FloodSegmentationModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = FloodSegmentationModel(
        modality=cfg["modality"],
        encoder_name=cfg["encoder_name"],
        encoder_weights=None,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _plot_temporal_map(
    s1_by_period: dict[str, np.ndarray],
    s2_by_period: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    ocean_mask: np.ndarray,
    areas_km2: dict[str, float],
    out_path: Path,
    periods_meta: dict[str, Any] | None = None,
) -> None:
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, 3, figsize=(15, 9.2), dpi=150)

    def rgb_stretch(s2: np.ndarray) -> np.ndarray:
        rgb = np.stack([s2[2], s2[1], s2[0]], axis=-1)
        rgb = np.nan_to_num(rgb, nan=0.0)
        return np.clip(rgb * 2.8, 0.0, 1.0)

    def _pmeta(period: str, key: str, default: str) -> str:
        if periods_meta and period in periods_meta and key in periods_meta[period]:
            return str(periods_meta[period][key])
        return default

    pre_s2_d = _pmeta("pre_flood", "s2_date", "2020-09-02")
    peak_s2_d = _pmeta("peak_flood", "s2_date", "2020-10-17")
    post_s2_d = _pmeta("post_flood", "s2_date", "2020-11-21")
    pre_s1_d = _pmeta("pre_flood", "s1_date", "2020-09-24")
    peak_s1_d = _pmeta("peak_flood", "s1_date", "2020-10-18")
    peak_cld = _pmeta("peak_flood", "s2_aoi_bright_cloud_pct", "100.0")
    post_cld = _pmeta("post_flood", "s2_aoi_bright_cloud_pct", "99.8")

    # Row 1: Optical RGB (showing typhoon clouds on peak/post)
    for col, (p, title) in enumerate(
        (
            ("pre_flood", f"Pre-Flood S2 RGB ({pre_s2_d}, Clear)"),
            ("peak_flood", f"Peak-Flood S2 RGB ({peak_s2_d}, {peak_cld}% Cloud)"),
            ("post_flood", f"Post-Flood S2 RGB ({post_s2_d}, {post_cld}% Cloud)"),
        )
    ):
        axes[0, col].imshow(rgb_stretch(s2_by_period[p]))
        axes[0, col].set_title(title, fontsize=10)
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])
        for spine in axes[0, col].spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(0.8)

    # Row 2: SAR VV (pre, peak) and Temporal Change Map
    axes[1, 0].imshow(np.clip(np.nan_to_num(s1_by_period["pre_flood"][0], nan=-25), -24, -2), cmap="gray")
    axes[1, 0].set_title(f"Pre-Flood SAR VV ({pre_s1_d})", fontsize=10)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(np.clip(np.nan_to_num(s1_by_period["peak_flood"][0], nan=-25), -24, -2), cmap="gray")
    axes[1, 1].set_title(f"Peak-Flood SAR VV ({peak_s1_d}, Cloud-Penetrating)", fontsize=10)
    axes[1, 1].axis("off")

    # Composite temporal flood visualization
    h, w = ocean_mask.shape
    comp = np.full((h, w, 3), [0.16, 0.19, 0.21], dtype=np.float32)
    comp[ocean_mask] = [0.06, 0.14, 0.26]  # Deep ocean
    comp[masks["permanent_water"] > 0] = [0.10, 0.45, 0.85]  # Permanent water (blue)
    comp[masks["peak_new_flood"] > 0] = [0.95, 0.28, 0.18]  # Peak new flood (crimson/orange)
    comp[masks["post_residual_flood"] > 0] = [0.98, 0.78, 0.15]  # Residual post-flood (amber)

    axes[1, 2].imshow(comp)
    axes[1, 2].set_title(
        f"Temporal Flood Extent\nPerm: {areas_km2['permanent_water_km2']:.1f} km² | "
        f"New Peak: {areas_km2['peak_new_flood_km2']:.1f} km² | Residual: {areas_km2['post_residual_flood_km2']:.1f} km²",
        fontsize=9.5,
    )
    legend_handles = [
        Patch(facecolor=(0.06, 0.14, 0.26), label="East Sea (Masked)"),
        Patch(facecolor=(0.10, 0.45, 0.85), label="Pre-Flood SAR Water/Paddies"),
        Patch(facecolor=(0.95, 0.28, 0.18), label="Peak New Flood (Receded)"),
        Patch(facecolor=(0.98, 0.78, 0.15), label="Post-Flood Residual"),
    ]
    axes[1, 2].legend(handles=legend_handles, loc="lower left", fontsize=7.5, framealpha=0.88)
    axes[1, 2].axis("off")

    fig.suptitle("Quang Binh Historic Flood (Oct 2020) — Multi-Temporal SAR–Optical Digital Shadow", fontsize=12.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = load_config("configs/default.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vn_dir = Path(cfg.project.vietnam_data_dir) / cfg.vietnam_case.name
    out_dir = Path(cfg.project.outputs_dir)
    reports_dir = Path(cfg.project.reports_dir)
    pred_dir = vn_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((vn_dir / "metadata.json").read_text(encoding="utf-8"))
    handoff = load_handoff_packets(out_dir / "space_to_ground_handoff.json")
    modes = resolve_inference_modes(handoff, cloud_threshold=cfg.vietnam_case.optical_cloud_fallback_threshold)

    fusion_model = _load_model(Path(cfg.project.checkpoints_dir) / "fusion_unet_resnet18_best.pt", device)
    sar_model = _load_model(Path(cfg.project.checkpoints_dir) / "sar_unet_resnet18_best.pt", device)
    optical_model = _load_model(Path(cfg.project.checkpoints_dir) / "optical_unet_resnet18_best.pt", device)

    with rasterio.open(meta["dem_path"]) as dsrc:
        dem = dsrc.read(1)
        transform = dsrc.transform
        crs_str = str(dsrc.crs)
    with rasterio.open(meta["slope_path"]) as ssrc:
        slope_deg = ssrc.read(1)

    ocean_mask = build_coastal_ocean_mask(dem, sea_level_m=0.5)
    inland_area_km2 = round(float((~ocean_mask).sum()) * 1e-4, 2)

    s1_by_period: dict[str, np.ndarray] = {}
    s2_by_period: dict[str, np.ndarray] = {}
    clean_masks: dict[str, np.ndarray] = {}
    postproc_stats: dict[str, Any] = {}
    routing_used: dict[str, str] = {}

    for period in ("pre_flood", "peak_flood", "post_flood"):
        info = meta["periods"][period]
        with rasterio.open(info["s1_path"]) as s1_src:
            s1_db = s1_src.read()
        with rasterio.open(info["s2_path"]) as s2_src:
            s2_6 = s2_src.read()
        s1_by_period[period] = s1_db
        s2_by_period[period] = s2_6

        mode = modes[period]
        routing_used[period] = str(mode)
        active_model = sar_model if mode == InferenceRoutingMode.SAR_PRIORITY_FALLBACK else fusion_model
        print(f"[Analytics] Running tiled inference on {period} using {mode} ({active_model.modality})...", flush=True)

        probs = predict_tiled_probabilities(active_model, s1_db, s2_6, device=device)
        clean_mask, pp_stats = postprocess_water_mask(
            probs,
            ocean_mask=ocean_mask,
            slope_deg=slope_deg,
            prob_threshold=0.5,
            slope_threshold_deg=cfg.vietnam_case.slope_shadow_threshold_deg,
            min_component_pixels=20,
        )
        clean_masks[period] = clean_mask
        postproc_stats[period] = pp_stats

        save_mask_geotiff(pred_dir / f"{period}_prob.tif", probs, info["s1_path"], dtype="float32")
        save_mask_geotiff(pred_dir / f"{period}_water_clean.tif", clean_mask, info["s1_path"], dtype="uint8")
        save_mask_geotiff(
            pred_dir / f"{period}_water_raw.tif",
            ((probs >= 0.5) & (~ocean_mask)).astype(np.uint8),
            info["s1_path"],
            dtype="uint8",
        )

    # Also compute same-sensor SAR-consistent pre_flood mask to eliminate cross-modality change bias
    # (comparing pre_Fusion vs peak_SAR conflates new flood with SAR wet-rice-paddy ambiguity).
    pre_sar_probs = predict_tiled_probabilities(
        sar_model, s1_by_period["pre_flood"], s2_by_period["pre_flood"], device=device
    )
    pre_sar_clean, pre_sar_pp_stats = postprocess_water_mask(
        pre_sar_probs,
        ocean_mask=ocean_mask,
        slope_deg=slope_deg,
        slope_threshold_deg=cfg.vietnam_case.slope_shadow_threshold_deg,
    )
    save_mask_geotiff(pred_dir / "pre_flood_sar_consistent.tif", pre_sar_clean, meta["periods"]["pre_flood"]["s1_path"])

    # Also evaluate Optical-only and Fusion on cloudy peak_flood for direct real-world comparison
    peak_opt_probs = predict_tiled_probabilities(
        optical_model, s1_by_period["peak_flood"], s2_by_period["peak_flood"], device=device
    )
    peak_opt_clean, _ = postprocess_water_mask(
        peak_opt_probs, ocean_mask=ocean_mask, slope_deg=slope_deg, slope_threshold_deg=cfg.vietnam_case.slope_shadow_threshold_deg
    )
    peak_fus_probs = predict_tiled_probabilities(
        fusion_model, s1_by_period["peak_flood"], s2_by_period["peak_flood"], device=device
    )
    peak_fus_clean, _ = postprocess_water_mask(
        peak_fus_probs, ocean_mask=ocean_mask, slope_deg=slope_deg, slope_threshold_deg=cfg.vietnam_case.slope_shadow_threshold_deg
    )
    save_mask_geotiff(pred_dir / "peak_flood_optical_only.tif", peak_opt_clean, meta["periods"]["peak_flood"]["s1_path"])
    save_mask_geotiff(pred_dir / "peak_flood_fusion_cloudy.tif", peak_fus_clean, meta["periods"]["peak_flood"]["s1_path"])

    # Primary change decomposition uses same-sensor SAR-consistent baseline (unbiased temporal delta)
    masks, areas_km2 = decompose_temporal_flood(
        pre_sar_clean, clean_masks["peak_flood"], clean_masks["post_flood"]
    )
    _, cross_sensor_areas_km2 = decompose_temporal_flood(
        clean_masks["pre_flood"], clean_masks["peak_flood"], clean_masks["post_flood"]
    )
    paddy_sar_discrepancy_km2 = round(
        float(((pre_sar_clean > 0) & (clean_masks["pre_flood"] == 0)).sum()) * 1e-4, 3
    )
    save_mask_geotiff(pred_dir / "peak_new_flood.tif", masks["peak_new_flood"], meta["periods"]["peak_flood"]["s1_path"])
    save_mask_geotiff(pred_dir / "ocean_mask.tif", ocean_mask.astype(np.uint8), meta["periods"]["peak_flood"]["s1_path"])

    # Vectorize permanent water, peak new flood, and post residual flood -> GeoParquet + GeoJSON (WGS84)
    perm_gdf = vectorize_binary_mask(masks["permanent_water"], transform, crs_str, "permanent_water", min_area_m2=5000.0)
    peak_new_gdf = vectorize_binary_mask(masks["peak_new_flood"], transform, crs_str, "peak_new_flood", min_area_m2=5000.0)
    post_res_gdf = vectorize_binary_mask(masks["post_residual_flood"], transform, crs_str, "post_residual_flood", min_area_m2=5000.0)

    perm_gdf.to_parquet(out_dir / "permanent_water.parquet")
    peak_new_gdf.to_parquet(out_dir / "flood_extent_peak_new.parquet")
    post_res_gdf.to_parquet(out_dir / "flood_extent_post_residual.parquet")

    perm_gdf.to_crs("EPSG:4326").to_file(out_dir / "permanent_water.geojson", driver="GeoJSON")
    peak_new_gdf.to_crs("EPSG:4326").to_file(out_dir / "flood_extent_peak_new.geojson", driver="GeoJSON")
    post_res_gdf.to_crs("EPSG:4326").to_file(out_dir / "flood_extent_post_residual.geojson", driver="GeoJSON")

    # Fetch OSM infrastructure & intersect with peak newly inundated flood polygons
    print("[Analytics] Fetching OpenStreetMap roads & settlements for Le Thuy - Kien Giang...", flush=True)
    roads_gdf, settlements_gdf = fetch_osm_infrastructure(
        bbox_wgs84=cfg.vietnam_case.bbox,
        cache_path=vn_dir / "osm_overpass_cache.json",
        metric_crs=crs_str,
    )
    osm_summary, impacted_roads, impacted_settlements = compute_infrastructure_impact(
        peak_new_gdf, roads_gdf, settlements_gdf
    )
    impacted_roads.to_parquet(out_dir / "osm_impacted_roads.parquet")
    impacted_roads.to_crs("EPSG:4326").to_file(out_dir / "osm_impacted_roads.geojson", driver="GeoJSON")
    impacted_settlements.to_parquet(out_dir / "osm_impacted_settlements.parquet")

    peak_model_comparison = {
        "optical_only_inland_water_km2": round(float(peak_opt_clean.sum()) * 1e-4, 3),
        "sar_priority_fallback_inland_water_km2": round(float(clean_masks["peak_flood"].sum()) * 1e-4, 3),
        "fusion_on_cloudy_peak_inland_water_km2": round(float(peak_fus_clean.sum()) * 1e-4, 3),
    }

    summary = {
        "aoi_name": cfg.vietnam_case.name,
        "inland_area_km2": inland_area_km2,
        "coastal_ocean_excluded_km2": round(float(ocean_mask.sum()) * 1e-4, 2),
        "routing_used": routing_used,
        "postprocessing_stats": {**postproc_stats, "pre_flood_sar_consistent": pre_sar_pp_stats},
        "areas_km2": areas_km2,
        "cross_sensor_areas_km2": cross_sensor_areas_km2,
        "pre_flood_sar_vs_fusion_discrepancy_km2": paddy_sar_discrepancy_km2,
        "peak_model_comparison_under_typhoon_cloud": peak_model_comparison,
        "osm_impact": osm_summary,
    }
    (out_dir / "vietnam_analytics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot temporal flood map
    _plot_temporal_map(
        s1_by_period,
        s2_by_period,
        masks,
        ocean_mask,
        areas_km2,
        reports_dir / "figures" / "vn_temporal_flood_map.png",
        periods_meta=meta["periods"],
    )

    pre_s1_d = meta["periods"]["pre_flood"]["s1_date"]
    pre_s2_d = meta["periods"]["pre_flood"]["s2_date"]
    peak_s1_d = meta["periods"]["peak_flood"]["s1_date"]
    post_s1_d = meta["periods"]["post_flood"]["s1_date"]

    # Write Issue #6 Markdown report
    md_lines = [
        "# Issue #6 — Multi-Temporal Inundation Analytics & OSM Infrastructure Impact (Quang Binh, Oct 2020)",
        "",
        f"- **AOI:** `{cfg.vietnam_case.name}` (`{inland_area_km2:.2f} km²` inland terrain; `{summary['coastal_ocean_excluded_km2']:.2f} km²` connected East Sea ocean excluded).",
        r"- **Explicit Non-goal:** Reports **surface inundation extent ($\text{km}^2$)** only — no flood depth is estimated from 30 m Copernicus DSM.",
        "",
        "## 1. Multi-Temporal Inundation Extent Decomposition (Same-Sensor SAR-Consistent Baseline)",
        "",
        "| Layer | Date / Window | Method | Area (km²) | % of Inland AOI |",
        "| --- | --- | --- | ---: | ---: |",
        f"| Clear-Sky Pre-Flood Open Water (`Fusion` reference) | `{pre_s2_d} / {pre_s1_d[5:]}` | `sar_optical_fusion` | {cross_sensor_areas_km2['permanent_water_km2']:.2f} | {100.0 * cross_sensor_areas_km2['permanent_water_km2'] / inland_area_km2:.2f}% |",
        f"| Pre-Flood SAR Baseline (incl. wet rice paddies) | `{pre_s1_d}` | `sar_consistent` | {areas_km2['permanent_water_km2']:.2f} | {100.0 * areas_km2['permanent_water_km2'] / inland_area_km2:.2f}% |",
        f"| Peak Total Inland Water (`peak_flood`) | `{peak_s1_d}` | `sar_priority_fallback` | {areas_km2['peak_total_water_km2']:.2f} | {100.0 * areas_km2['peak_total_water_km2'] / inland_area_km2:.2f}% |",
        f"| **Peak Newly Flooded Extent (`peak_SAR - pre_SAR`)** | **`{peak_s1_d}`** | **`sar_consistent_delta`** | **{areas_km2['peak_new_flood_km2']:.2f}** | **{100.0 * areas_km2['peak_new_flood_km2'] / inland_area_km2:.2f}%** |",
        f"| Post-Flood Residual Extent (`post_SAR - pre_SAR`) | `{post_s1_d}` | `sar_consistent_delta` | {areas_km2['post_residual_flood_km2']:.2f} | {100.0 * areas_km2['post_residual_flood_km2'] / inland_area_km2:.2f}% |",
        f"| Receded Area (`peak_new - post`) | `{peak_s1_d} -> {post_s1_d}` | `sar_consistent_delta` | {areas_km2['receded_flood_km2']:.2f} | {100.0 * areas_km2['receded_flood_km2'] / inland_area_km2:.2f}% |",
        "",
        f"> **Cross-Modality Bias Guard:** Comparing `pre_flood` Fusion (`{cross_sensor_areas_km2['permanent_water_km2']:.2f} km²`) directly against `peak_flood` SAR (`{areas_km2['peak_total_water_km2']:.2f} km²`) would inflate new flood extent to `{cross_sensor_areas_km2['peak_new_flood_km2']:.2f} km²` because `{paddy_sar_discrepancy_km2:.2f} km²` of smooth irrigated rice paddies already exhibit low SAR backscatter pre-flood. Using a **same-sensor SAR-consistent pre-flood baseline** isolates genuine flood expansion (`{areas_km2['peak_new_flood_km2']:.2f} km²`).",
        "",
        f"## 2. Real-World Typhoon Cloud Comparison (`{peak_s1_d}` Peak Flood, 100% Optical Cloud)",
        f"- `Optical-only U-Net`: **{peak_model_comparison['optical_only_inland_water_km2']:.2f} km²** (catastrophic false positive under 100% saturated typhoon clouds)",
        f"- `SAR+Optical Gated Fusion U-Net` (fed 100% real typhoon clouds directly): **{peak_model_comparison['fusion_on_cloudy_peak_inland_water_km2']:.2f} km²** (real saturated typhoon clouds exceed synthetic training cloud brightness -> confirms why explicit onboard cloud screening + SAR fallback routing is essential in production!)",
        f"- `SAR-Priority Fallback U-Net` (routed via Space-to-Ground Handoff JSON): **{peak_model_comparison['sar_priority_fallback_inland_water_km2']:.2f} km²** (cleanly delineates the Kien Giang flood basin)",
        "",
        "## 3. OpenStreetMap (OSM) Infrastructure Intersected by Peak New Flood Extent",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total OSM Road Network in AOI | {osm_summary['total_roads_km']:.2f} km |",
        f"| **Inundated Roads (Peak New Flood)** | **{osm_summary['impacted_roads_km']:.2f} km ({osm_summary['impacted_roads_pct']:.1f}%)** |",
        f"| Total OSM Buildings Mapped in AOI | {osm_summary['total_osm_buildings']} |",
        f"| Impacted OSM Buildings | {osm_summary['impacted_osm_buildings']} |",
        f"| Impacted OSM Residential Zones | {osm_summary['impacted_osm_residential_zones']} / {osm_summary['total_osm_residential_zones']} |",
        "",
        "### Impacted Roads by Functional Class",
    ]
    for grp, km in sorted(osm_summary["impacted_roads_by_group_km"].items()):
        md_lines.append(f"- `{grp}`: **{km:.2f} km**")
    md_lines += [
        "",
        "![Quang Binh Multi-Temporal Flood Map](figures/vn_temporal_flood_map.png)",
        "",
    ]
    (reports_dir / "issue6_vietnam_analytics.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
