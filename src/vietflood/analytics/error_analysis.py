"""Real-world SAR/Optical error taxonomy and failure-mode diagnostics for Vietnam floods.

Analyzes 4 physically distinct remote-sensing failure modes on the Oct 2020 Quang Binh case:
1. Seasonally irrigated rice-paddy radar ambiguity (pre-flood SAR vs clear-sky Fusion).
2. Urban / village double-bounce hiding street-level flooding inside settlements.
3. Steep-slope terrain radar shadow (> 12 deg) & SAR speckle mitigation.
4. Out-of-distribution saturated typhoon clouds (100% real optical cloud vs synthetic cloud aug).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter


def find_top_window(
    binary_indicator: np.ndarray,
    patch_size: int = 256,
) -> tuple[int, int]:
    """Return top-left (y0, x0) of the patch_size x patch_size window maximizing indicator density."""
    h, w = binary_indicator.shape
    ps = min(patch_size, h, w)
    density = uniform_filter(binary_indicator.astype(np.float32), size=ps, mode="constant")
    half = ps // 2
    valid_slice = density[half : h - (ps - half) + 1, half : w - (ps - half) + 1]
    if valid_slice.size == 0:
        return 0, 0
    cy_rel, cx_rel = np.unravel_index(int(np.argmax(valid_slice)), valid_slice.shape)
    y0 = int(np.clip(cy_rel, 0, h - ps))
    x0 = int(np.clip(cx_rel, 0, w - ps))
    return y0, x0


def detect_urban_double_bounce_pockets(
    peak_vv_db: np.ndarray,
    peak_water_mask: np.ndarray,
    ocean_mask: np.ndarray,
    vv_bright_threshold_db: float = -7.0,
    flood_buffer_px: int = 12,
) -> np.ndarray:
    """Identify bright SAR double-bounce village/urban pixels tightly surrounded by floodwater.

    These high-backscatter pockets represent potential false negatives where radar corner
    reflections from buildings/trees mask street-level inundation beneath the canopy/roofs.
    """
    bright_urban = np.isfinite(peak_vv_db) & (peak_vv_db >= vv_bright_threshold_db) & (~ocean_mask)
    near_flood = binary_dilation(peak_water_mask.astype(bool), iterations=flood_buffer_px)
    return (bright_urban & near_flood & (~peak_water_mask.astype(bool))).astype(np.uint8)


def compute_error_taxonomy_metrics(
    pre_fusion: np.ndarray,
    pre_sar: np.ndarray,
    peak_sar_raw: np.ndarray,
    peak_sar_clean: np.ndarray,
    peak_optical: np.ndarray,
    peak_fusion_cloudy: np.ndarray,
    peak_vv_db: np.ndarray,
    slope_deg: np.ndarray,
    ocean_mask: np.ndarray,
    slope_threshold_deg: float = 12.0,
    pixel_area_km2: float = 1e-4,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute quantitative metrics and spatial masks for all 4 Vietnam error modes."""
    inland = ~ocean_mask
    inland_km2 = float(inland.sum()) * pixel_area_km2

    # 1. Irrigated rice-paddy radar ambiguity: SAR calls water pre-flood, clear Fusion calls land
    paddy_ambiguity = ((pre_sar > 0) & (pre_fusion == 0) & inland).astype(np.uint8)

    # 2. Urban double-bounce pockets adjacent to peak floodwater
    urban_double_bounce = detect_urban_double_bounce_pockets(
        peak_vv_db, peak_sar_clean, ocean_mask, vv_bright_threshold_db=-7.0, flood_buffer_px=12
    )

    # 3. Steep terrain radar shadow & speckle removed by post-processing
    steep_shadow_fp = ((peak_sar_raw > 0) & (slope_deg >= slope_threshold_deg) & inland).astype(np.uint8)
    postproc_removed = ((peak_sar_raw > 0) & (peak_sar_clean == 0) & inland).astype(np.uint8)

    # 4. Saturated real typhoon cloud false positives (where Optical/Fusion predict water on dry land)
    typhoon_opt_fp = ((peak_optical > 0) & (peak_sar_clean == 0) & inland).astype(np.uint8)
    typhoon_fus_fp = ((peak_fusion_cloudy > 0) & (peak_sar_clean == 0) & inland).astype(np.uint8)

    metrics = {
        "inland_area_km2": round(inland_km2, 2),
        "error_modes": {
            "irrigated_rice_paddy_sar_ambiguity": {
                "area_km2": round(float(paddy_ambiguity.sum()) * pixel_area_km2, 3),
                "pct_of_inland": round(100.0 * float(paddy_ambiguity.sum()) / max(float(inland.sum()), 1.0), 2),
                "mitigation": "Same-sensor SAR-consistent pre-flood baseline subtraction isolates genuine flood expansion.",
            },
            "urban_double_bounce_flood_adjacent": {
                "area_km2": round(float(urban_double_bounce.sum()) * pixel_area_km2, 3),
                "pct_of_inland": round(100.0 * float(urban_double_bounce.sum()) / max(float(inland.sum()), 1.0), 2),
                "mitigation": "Flag high-VV (> -7 dB) riverside settlements for interferometric coherence (InSAR) or ground-gauge verification.",
            },
            "steep_slope_shadow_and_speckle": {
                "slope_shadow_removed_km2": round(float(steep_shadow_fp.sum()) * pixel_area_km2, 4),
                "total_postproc_removed_km2": round(float(postproc_removed.sum()) * pixel_area_km2, 4),
                "raw_peak_water_km2": round(float((peak_sar_raw > 0).sum()) * pixel_area_km2, 3),
                "clean_peak_water_km2": round(float((peak_sar_clean > 0).sum()) * pixel_area_km2, 3),
                "mitigation": f"Copernicus DEM slope mask (> {slope_threshold_deg:.0f} deg) + morphological opening/closing + min-component filter.",
            },
            "saturated_typhoon_cloud_ood_collapse": {
                "optical_only_false_positive_km2": round(float(typhoon_opt_fp.sum()) * pixel_area_km2, 2),
                "raw_fusion_false_positive_km2": round(float(typhoon_fus_fp.sum()) * pixel_area_km2, 2),
                "mitigation": "Enforce explicit onboard cloud screening + Space-to-Ground Handoff routing to SAR_PRIORITY_FALLBACK when cloud >= 40%.",
            },
        },
    }
    error_masks = {
        "paddy_ambiguity": paddy_ambiguity,
        "urban_double_bounce": urban_double_bounce,
        "steep_shadow_and_speckle": postproc_removed,
        "typhoon_cloud_fp": typhoon_fus_fp,
    }
    return metrics, error_masks


def plot_error_analysis_panels(
    pre_s2: np.ndarray,
    peak_s1: np.ndarray,
    peak_s2: np.ndarray,
    peak_sar_raw: np.ndarray,
    peak_sar_clean: np.ndarray,
    peak_fusion_cloudy: np.ndarray,
    error_masks: dict[str, np.ndarray],
    out_path: Path,
    patch_size: int = 256,
    peak_new_flood: np.ndarray | None = None,
    steep_shadow_mask: np.ndarray | None = None,
) -> Path:
    """Plot 4x4 side-by-side annotated failure-mode crops from the real Quang Binh flood."""
    fig, axes = plt.subplots(4, 4, figsize=(15, 14), dpi=150)

    def rgb_crop(s2: np.ndarray, y0: int, x0: int) -> np.ndarray:
        sub = s2[:, y0 : y0 + patch_size, x0 : x0 + patch_size]
        rgb = np.stack([sub[2], sub[1], sub[0]], axis=-1)
        return np.clip(np.nan_to_num(rgb, nan=0.0) * 2.8, 0.0, 1.0)

    def vv_crop(s1: np.ndarray, y0: int, x0: int) -> np.ndarray:
        return np.clip(np.nan_to_num(s1[0, y0 : y0 + patch_size, x0 : x0 + patch_size], nan=-25), -24, -2)

    paddy_col3_title = (
        "Mitigated Peak New Flood\n(SAR-Consistent Delta)"
        if peak_new_flood is not None
        else "Clean Peak SAR Mask\n(Total Inland Water)"
    )
    shadow_hotspot_mask = (
        steep_shadow_mask
        if (steep_shadow_mask is not None and np.any(steep_shadow_mask > 0))
        else error_masks["steep_shadow_and_speckle"]
    )

    rows = [
        (
            "1. Irrigated Rice-Paddy\nSAR Ambiguity (Pre-Flood)",
            error_masks["paddy_ambiguity"],
            error_masks["paddy_ambiguity"],
            "Pre-Flood S2 RGB (Clear)",
            "Peak SAR VV (dB)",
            "Pre-Flood SAR Ambiguity\n(Yellow=SAR-only Paddy)",
            paddy_col3_title,
            "paddy",
        ),
        (
            "2. Urban Double-Bounce\n(Riverside Settlements)",
            error_masks["urban_double_bounce"],
            error_masks["urban_double_bounce"],
            "Pre-Flood S2 RGB (Villages)",
            "Peak SAR VV (Bright=Buildings)",
            "Flood Mask (Blue) +\nBright Village Risk (Red)",
            "Clean Peak SAR Mask",
            "urban",
        ),
        (
            "3. Terrain Slope Shadow &\nSAR Speckle Removal",
            shadow_hotspot_mask,
            error_masks["steep_shadow_and_speckle"],
            "Pre-Flood S2 RGB (Terrain)",
            "Peak SAR VV (dB)",
            "Raw SAR Mask\n(Before Slope/Speckle Filter)",
            "Removed Artifacts (Red)\non Clean Mask (Blue)",
            "shadow",
        ),
        (
            "4. Saturated Typhoon Cloud\nOOD Collapse (Oct 17-18)",
            error_masks["typhoon_cloud_fp"],
            error_masks["typhoon_cloud_fp"],
            "Peak S2 RGB (100% Cloud)",
            "Peak SAR VV (Cloud-Free)",
            "Raw Fusion on 100% Cloud\n(False Flood Over Dry Land)",
            "Handoff SAR-Fallback\n(Cleanly Separates Dunes)",
            "cloud",
        ),
    ]

    for r_idx, (row_label, hotspot_mask, ind_mask, t0, t1, t2, t3, mode) in enumerate(rows):
        y0, x0 = find_top_window(hotspot_mask, patch_size=patch_size)
        p_raw = peak_sar_raw[y0 : y0 + patch_size, x0 : x0 + patch_size]
        p_cln = peak_sar_clean[y0 : y0 + patch_size, x0 : x0 + patch_size]
        p_fus = peak_fusion_cloudy[y0 : y0 + patch_size, x0 : x0 + patch_size]
        p_err = ind_mask[y0 : y0 + patch_size, x0 : x0 + patch_size]
        crop_h, crop_w = p_cln.shape

        img0 = rgb_crop(peak_s2 if mode == "cloud" else pre_s2, y0, x0)
        axes[r_idx, 0].imshow(img0)
        axes[r_idx, 0].set_title(t0, fontsize=9)
        axes[r_idx, 0].set_ylabel(row_label, fontsize=9.5, fontweight="bold")

        axes[r_idx, 1].imshow(vv_crop(peak_s1, y0, x0), cmap="gray")
        axes[r_idx, 1].set_title(t1, fontsize=9)

        if mode == "paddy":
            vis2 = np.zeros((crop_h, crop_w, 3), dtype=np.float32)
            vis2[p_cln > 0] = [0.15, 0.45, 0.85]
            vis2[p_err > 0] = [0.98, 0.80, 0.15]
            axes[r_idx, 2].imshow(vis2)
            p_paddy_out = (
                peak_new_flood[y0 : y0 + patch_size, x0 : x0 + patch_size]
                if peak_new_flood is not None
                else p_cln
            )
            axes[r_idx, 3].imshow(p_paddy_out, cmap="Blues", vmin=0, vmax=1)
        elif mode == "urban":
            vis2 = np.zeros((crop_h, crop_w, 3), dtype=np.float32)
            vis2[p_cln > 0] = [0.15, 0.45, 0.85]
            vis2[p_err > 0] = [0.95, 0.22, 0.18]
            axes[r_idx, 2].imshow(vis2)
            axes[r_idx, 3].imshow(p_cln, cmap="Blues", vmin=0, vmax=1)
        elif mode == "shadow":
            axes[r_idx, 2].imshow(p_raw, cmap="Blues", vmin=0, vmax=1)
            vis3 = np.zeros((crop_h, crop_w, 3), dtype=np.float32)
            vis3[p_cln > 0] = [0.15, 0.45, 0.85]
            vis3[p_err > 0] = [0.95, 0.22, 0.18]
            axes[r_idx, 3].imshow(vis3)
        else:
            axes[r_idx, 2].imshow(p_fus, cmap="Reds", vmin=0, vmax=1)
            axes[r_idx, 3].imshow(p_cln, cmap="Blues", vmin=0, vmax=1)

        axes[r_idx, 2].set_title(t2, fontsize=9)
        axes[r_idx, 3].set_title(t3, fontsize=9)
        for c in range(4):
            axes[r_idx, c].set_xticks([])
            axes[r_idx, c].set_yticks([])

    fig.suptitle("Issue #7 — Quang Binh (Oct 2020) Real-World SAR/Optical Error Analysis (256x256 Crops)", fontsize=12.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
