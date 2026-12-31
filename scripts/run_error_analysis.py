"""CLI script for Issue #7: Real-world Vietnam SAR/Optical error taxonomy & mitigation report."""

from __future__ import annotations

import json
from pathlib import Path

import rasterio

from vietflood.analytics.error_analysis import (
    compute_error_taxonomy_metrics,
    plot_error_analysis_panels,
)
from vietflood.config import load_config


def main() -> None:
    cfg = load_config("configs/default.yaml")
    vn_dir = Path(cfg.project.vietnam_data_dir) / cfg.vietnam_case.name
    pred_dir = vn_dir / "predictions"
    reports_dir = Path(cfg.project.reports_dir)
    meta = json.loads((vn_dir / "metadata.json").read_text(encoding="utf-8"))

    with rasterio.open(meta["periods"]["pre_flood"]["s2_path"]) as f:
        pre_s2 = f.read()
    with rasterio.open(meta["periods"]["peak_flood"]["s1_path"]) as f:
        peak_s1 = f.read()
    with rasterio.open(meta["periods"]["peak_flood"]["s2_path"]) as f:
        peak_s2 = f.read()
    with rasterio.open(meta["slope_path"]) as f:
        slope_deg = f.read(1)

    with rasterio.open(pred_dir / "ocean_mask.tif") as f:
        ocean_mask = f.read(1).astype(bool)
    with rasterio.open(pred_dir / "pre_flood_water_clean.tif") as f:
        pre_fusion = f.read(1)
    with rasterio.open(pred_dir / "pre_flood_sar_consistent.tif") as f:
        pre_sar = f.read(1)
    with rasterio.open(pred_dir / "peak_flood_water_raw.tif") as f:
        peak_sar_raw = f.read(1)
    with rasterio.open(pred_dir / "peak_flood_water_clean.tif") as f:
        peak_sar_clean = f.read(1)
    with rasterio.open(pred_dir / "peak_flood_optical_only.tif") as f:
        peak_optical = f.read(1)
    with rasterio.open(pred_dir / "peak_flood_fusion_cloudy.tif") as f:
        peak_fusion_cloudy = f.read(1)

    metrics, error_masks = compute_error_taxonomy_metrics(
        pre_fusion=pre_fusion,
        pre_sar=pre_sar,
        peak_sar_raw=peak_sar_raw,
        peak_sar_clean=peak_sar_clean,
        peak_optical=peak_optical,
        peak_fusion_cloudy=peak_fusion_cloudy,
        peak_vv_db=peak_s1[0],
        slope_deg=slope_deg,
        ocean_mask=ocean_mask,
        slope_threshold_deg=cfg.vietnam_case.slope_shadow_threshold_deg,
    )

    peak_new_flood = ((peak_sar_clean > 0) & (pre_sar == 0) & (~ocean_mask)).astype("uint8")
    peak_new_km2 = float(peak_new_flood.sum()) * 1e-4
    steep_shadow_mask = (
        (peak_sar_raw > 0)
        & (slope_deg >= cfg.vietnam_case.slope_shadow_threshold_deg)
        & (~ocean_mask)
    ).astype("uint8")

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "issue7_error_analysis.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    plot_error_analysis_panels(
        pre_s2=pre_s2,
        peak_s1=peak_s1,
        peak_s2=peak_s2,
        peak_sar_raw=peak_sar_raw,
        peak_sar_clean=peak_sar_clean,
        peak_fusion_cloudy=peak_fusion_cloudy,
        error_masks=error_masks,
        out_path=reports_dir / "figures" / "vn_error_analysis_panels.png",
        peak_new_flood=peak_new_flood,
        steep_shadow_mask=steep_shadow_mask,
    )

    em = metrics["error_modes"]
    lines = [
        "# Issue #7 — Vietnam Case-Study Error Analysis (Quang Binh Historic Flood, Oct 2020)",
        "",
        "Rather than cherry-picking clean outputs, this audit systematically inspects **4 dominant SAR/Optical failure modes** observed on the real Oct 2020 Le Thuy – Kien Giang flood stack.",
        "",
        "## 1. Quantitative Error Taxonomy Summary",
        "",
        "| Failure Mode | Measured Extent | Physical Mechanism | Tested / Recommended Mitigation |",
        "| --- | ---: | --- | --- |",
        f"| **1. Irrigated Rice-Paddy SAR Ambiguity** | **{em['irrigated_rice_paddy_sar_ambiguity']['area_km2']:.2f} km²** (`{em['irrigated_rice_paddy_sar_ambiguity']['pct_of_inland']:.1f}%` inland) | Shallow standing water in harvested/irrigated rice paddies creates specular dark backscatter even pre-flood. | Same-sensor SAR-consistent pre-flood baseline subtraction isolates genuine flood expansion (`{peak_new_km2:.2f} km²`). |",
        f"| **2. Urban / Village Double-Bounce** | **{em['urban_double_bounce_flood_adjacent']['area_km2']:.2f} km²** (`{em['urban_double_bounce_flood_adjacent']['pct_of_inland']:.1f}%` inland) | Corner reflections from riverside houses & trees yield bright `VV >= -7 dB`, masking street-level inundation (false negatives). | Flag bright pockets surrounded by floodwater for future InSAR coherence loss or ground-gauge assimilation. |",
        f"| **3. Steep-Slope Shadow & SAR Speckle** | **{em['steep_slope_shadow_and_speckle']['total_postproc_removed_km2']:.3f} km²** (`{em['steep_slope_shadow_and_speckle']['slope_shadow_removed_km2']:.3f} km²` slope `> 12°`) | Radar shadow on steep slopes and single-pixel speckle mimic dark water surfaces. | Copernicus DEM slope mask (`> 12°`) + 3×3 morphological opening/closing + 20 px minimum component filter. |",
        f"| **4. Saturated Typhoon Cloud OOD Collapse** | **Optical FP: `{em['saturated_typhoon_cloud_ood_collapse']['optical_only_false_positive_km2']:.2f} km²`** · **Raw Fusion FP: `{em['saturated_typhoon_cloud_ood_collapse']['raw_fusion_false_positive_km2']:.2f} km²`** | Real thick typhoon clouds saturate all 6 Sentinel-2 bands (`reflectance ≈ 1.0`), out-of-distribution relative to synthetic cloud augmentation (`0.34–0.80`). | **Space-to-Ground Handoff** (`cubesat-onboard-edge-ai`) explicitly routes `cloud >= 40%` scenes to `SAR_PRIORITY_FALLBACK`. |",
        "",
        "## 2. Key Architectural Takeaway for Production EO Systems",
        "- Synthetic cloud augmentation gave our Gated Fusion U-Net **`97.2%` retention** on OOD Bolivia synthetic clouds (`Issue #4`), **yet failed catastrophically** (`+91 km²` false flood over dry coastal sand dunes) on **100% saturated real typhoon clouds** in Quang Binh.",
        "- Coupling an explicit onboard/upstream cloud screener (**Space-to-Ground Handoff**) with a dedicated **SAR-only fallback model** prevents silent OOD optical corruption in operational tropical flood monitoring.",
        "",
        "![Quang Binh Real-World SAR/Optical Error Analysis Panels](figures/vn_error_analysis_panels.png)",
        "",
    ]
    (reports_dir / "issue7_error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
