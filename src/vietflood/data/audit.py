"""Dataset audit utilities for Sen1Floods11 hand-labeled splits.

Quantifies:
- Exact pixel counts/ratios of land (0), water (1), and invalid/cloud-masked (-1).
- Sentinel-1 VV/VH dB distributions (overall + water vs land separation + NaN ratios).
- Sentinel-2 band reflectance distributions (all 13 bands + selected 6 bands).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from vietflood.data.sen1floods11 import (
    S2_ALL_BAND_NAMES,
    S2_SCALE_FACTOR,
    S2_SELECTED_INDICES,
    ChipPaths,
    load_split_chips,
    read_chip_raw,
)


def _summarize_sample(values: np.ndarray, total_count: int, nan_count: int) -> dict[str, float]:
    if values.size == 0:
        return {
            "nan_pct": 100.0,
            "min": float("nan"),
            "p01": float("nan"),
            "p05": float("nan"),
            "median": float("nan"),
            "mean": float("nan"),
            "std": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
        }
    return {
        "nan_pct": round(100.0 * nan_count / max(total_count, 1), 4),
        "min": round(float(np.min(values)), 4),
        "p01": round(float(np.percentile(values, 1)), 4),
        "p05": round(float(np.percentile(values, 5)), 4),
        "median": round(float(np.median(values)), 4),
        "mean": round(float(np.mean(values)), 4),
        "std": round(float(np.std(values)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
        "p99": round(float(np.percentile(values, 99)), 4),
        "max": round(float(np.max(values)), 4),
    }


def audit_chips(
    chips_by_split: dict[str, list[ChipPaths]],
    subsample_stride: int = 8,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute comprehensive label & sensor statistics across all splits."""
    split_stats: dict[str, Any] = {}
    event_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"chips": 0, "land": 0, "water": 0, "invalid": 0}
    )

    s1_samples: dict[str, list[np.ndarray]] = {"VV": [], "VH": []}
    s1_water: dict[str, list[np.ndarray]] = {"VV": [], "VH": []}
    s1_land: dict[str, list[np.ndarray]] = {"VV": [], "VH": []}
    s1_nan_counts = {"VV": 0, "VH": 0}
    s1_total_counts = {"VV": 0, "VH": 0}
    s1_water_nan_counts = {"VV": 0, "VH": 0}
    s1_water_total_counts = {"VV": 0, "VH": 0}
    s1_land_nan_counts = {"VV": 0, "VH": 0}
    s1_land_total_counts = {"VV": 0, "VH": 0}

    s2_samples: dict[str, list[np.ndarray]] = {b: [] for b in S2_ALL_BAND_NAMES}
    s2_nan_counts: dict[str, int] = {b: 0 for b in S2_ALL_BAND_NAMES}
    s2_total_counts: dict[str, int] = {b: 0 for b in S2_ALL_BAND_NAMES}

    for split_name, chips in chips_by_split.items():
        land_px = 0
        water_px = 0
        invalid_px = 0
        chips_with_invalid = 0
        chips_with_water = 0

        for chip in chips:
            s1, s2, lbl = read_chip_raw(chip)
            c_land = int(np.sum(lbl == 0))
            c_water = int(np.sum(lbl == 1))
            c_invalid = int(np.sum(lbl == -1))

            land_px += c_land
            water_px += c_water
            invalid_px += c_invalid
            if c_invalid > 0:
                chips_with_invalid += 1
            if c_water > 0:
                chips_with_water += 1

            ev = event_counts[chip.event]
            ev["chips"] += 1
            ev["land"] += c_land
            ev["water"] += c_water
            ev["invalid"] += c_invalid

            # Subsample pixels spatially for exact-quantile estimation within low RAM
            lbl_sub = lbl[::subsample_stride, ::subsample_stride]
            water_mask_full = lbl == 1
            land_mask_full = lbl == 0
            for idx, pol in enumerate(("VV", "VH")):
                band = s1[idx]
                band_nan = ~np.isfinite(band)
                s1_total_counts[pol] += int(band.size)
                s1_nan_counts[pol] += int(np.sum(band_nan))
                s1_water_total_counts[pol] += c_water
                s1_water_nan_counts[pol] += int(np.sum(band_nan & water_mask_full))
                s1_land_total_counts[pol] += c_land
                s1_land_nan_counts[pol] += int(np.sum(band_nan & land_mask_full))

                b_sub = band[::subsample_stride, ::subsample_stride]
                finite = np.isfinite(b_sub)
                s1_samples[pol].append(b_sub[finite])
                s1_water[pol].append(b_sub[finite & (lbl_sub == 1)])
                s1_land[pol].append(b_sub[finite & (lbl_sub == 0)])

            for b_idx, b_name in enumerate(S2_ALL_BAND_NAMES):
                if b_idx >= s2.shape[0]:
                    continue
                band = s2[b_idx]
                s2_total_counts[b_name] += int(band.size)
                s2_nan_counts[b_name] += int(np.sum(~np.isfinite(band)))
                b_sub = band[::subsample_stride, ::subsample_stride]
                finite = np.isfinite(b_sub)
                s2_samples[b_name].append(b_sub[finite] / S2_SCALE_FACTOR)

        total_px = land_px + water_px + invalid_px
        valid_px = land_px + water_px
        split_stats[split_name] = {
            "num_chips": len(chips),
            "chips_with_invalid_mask": chips_with_invalid,
            "chips_with_water": chips_with_water,
            "pixels_total": total_px,
            "pixels_land": land_px,
            "pixels_water": water_px,
            "pixels_invalid": invalid_px,
            "land_pct": round(100.0 * land_px / max(total_px, 1), 3),
            "water_pct": round(100.0 * water_px / max(total_px, 1), 3),
            "invalid_cloud_pct": round(100.0 * invalid_px / max(total_px, 1), 3),
            "water_pct_of_valid": round(100.0 * water_px / max(valid_px, 1), 3),
        }

    event_summary: dict[str, Any] = {}
    for ev_name, counts in sorted(event_counts.items()):
        tot = counts["land"] + counts["water"] + counts["invalid"]
        val = counts["land"] + counts["water"]
        event_summary[ev_name] = {
            "num_chips": counts["chips"],
            "land_pct": round(100.0 * counts["land"] / max(tot, 1), 2),
            "water_pct": round(100.0 * counts["water"] / max(tot, 1), 2),
            "invalid_cloud_pct": round(100.0 * counts["invalid"] / max(tot, 1), 2),
            "water_pct_of_valid": round(100.0 * counts["water"] / max(val, 1), 2),
        }

    plot_arrays: dict[str, np.ndarray] = {}
    s1_summary: dict[str, Any] = {}
    for pol in ("VV", "VH"):
        all_v = np.concatenate(s1_samples[pol]) if s1_samples[pol] else np.array([], dtype=np.float32)
        wat_v = np.concatenate(s1_water[pol]) if s1_water[pol] else np.array([], dtype=np.float32)
        lnd_v = np.concatenate(s1_land[pol]) if s1_land[pol] else np.array([], dtype=np.float32)
        plot_arrays[f"s1_{pol}_all"] = all_v
        plot_arrays[f"s1_{pol}_water"] = wat_v
        plot_arrays[f"s1_{pol}_land"] = lnd_v
        s1_summary[pol] = {
            "overall": _summarize_sample(all_v, s1_total_counts[pol], s1_nan_counts[pol]),
            "water_pixels": _summarize_sample(
                wat_v, s1_water_total_counts[pol], s1_water_nan_counts[pol]
            ),
            "land_pixels": _summarize_sample(
                lnd_v, s1_land_total_counts[pol], s1_land_nan_counts[pol]
            ),
        }

    s2_summary: dict[str, Any] = {}
    for b_idx, b_name in enumerate(S2_ALL_BAND_NAMES):
        vals = np.concatenate(s2_samples[b_name]) if s2_samples[b_name] else np.array([], dtype=np.float32)
        s2_summary[b_name] = {
            "selected_for_model": b_idx in S2_SELECTED_INDICES,
            **_summarize_sample(vals, s2_total_counts[b_name], s2_nan_counts[b_name]),
        }

    report = {
        "splits": split_stats,
        "events": event_summary,
        "sentinel1_db_stats": s1_summary,
        "sentinel2_reflectance_stats": s2_summary,
    }
    return report, plot_arrays


def plot_audit_figures(
    report: dict[str, Any],
    plot_arrays: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """Save 3-panel audit figure: split label composition, event invalid ratios, S1 dB water vs land."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    # Panel 1: Split pixel breakdown
    splits = list(report["splits"].keys())
    land = [report["splits"][s]["land_pct"] for s in splits]
    water = [report["splits"][s]["water_pct"] for s in splits]
    inv = [report["splits"][s]["invalid_cloud_pct"] for s in splits]
    x = np.arange(len(splits))
    axes[0].bar(x, land, label="Land (0)", color="#8c9ba5")
    axes[0].bar(x, water, bottom=land, label="Water (1)", color="#1f77b4")
    axes[0].bar(x, inv, bottom=np.array(land) + np.array(water), label="Invalid/Cloud (-1)", color="#d62728")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{s}\n(n={report['splits'][s]['num_chips']})" for s in splits])
    axes[0].set_ylabel("Pixel Percentage (%)")
    axes[0].set_title("Sen1Floods11 Label Distribution by Split")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Sentinel-1 VV dB water vs land
    vv_w = np.clip(plot_arrays["s1_VV_water"], -32, 5)
    vv_l = np.clip(plot_arrays["s1_VV_land"], -32, 5)
    axes[1].hist(vv_l, bins=70, density=True, alpha=0.55, color="#7f7f7f", label="Land (0)")
    axes[1].hist(vv_w, bins=70, density=True, alpha=0.65, color="#1f77b4", label="Water (1)")
    axes[1].set_xlabel("Sentinel-1 VV Backscatter (dB, GEE GRD σ⁰)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("S1 VV (dB): Water vs Land Separation")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel 3: Sentinel-1 VH dB water vs land
    vh_w = np.clip(plot_arrays["s1_VH_water"], -35, 0)
    vh_l = np.clip(plot_arrays["s1_VH_land"], -35, 0)
    axes[2].hist(vh_l, bins=70, density=True, alpha=0.55, color="#7f7f7f", label="Land (0)")
    axes[2].hist(vh_w, bins=70, density=True, alpha=0.65, color="#17becf", label="Water (1)")
    axes[2].set_xlabel("Sentinel-1 VH Backscatter (dB, GEE GRD σ⁰)")
    axes[2].set_ylabel("Density")
    axes[2].set_title("S1 VH (dB): Water vs Land Separation")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_audit_markdown(report: dict[str, Any], output_md: Path) -> Path:
    """Write human-readable Markdown audit report for Issue #2."""
    output_md.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Issue #2 — Sen1Floods11 Label & Sensor Preprocessing Audit",
        "",
        "## 1. Split-Level Pixel Composition (`0` Land / `1` Water / `-1` Invalid & Cloud-Masked)",
        "",
        "| Split | Chips | Chips w/ `-1` | Land (0) % | Water (1) % | Invalid/Cloud (-1) % | Water % of Valid |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s, st in report["splits"].items():
        lines.append(
            f"| `{s}` | {st['num_chips']} | {st['chips_with_invalid_mask']} | "
            f"{st['land_pct']:.2f}% | {st['water_pct']:.2f}% | "
            f"**{st['invalid_cloud_pct']:.2f}%** | {st['water_pct_of_valid']:.2f}% |"
        )

    lines += [
        "",
        "### Key Audit Finding on Under-Cloud Evaluation",
        "- A substantial fraction of pixels across all splits are masked as `-1` (cloud/no-data/ambiguous hand labels) and **must be excluded** from both loss and evaluation metrics.",
        "- Because cloudy pixels are predominantly excluded from hand-labeled ground truth (`-1`), comparing Optical vs. SAR under clouds cannot rely naively on raw Sen1Floods11 masks. This motivates our **Synthetic Cloud Occlusion Benchmark (Issue #3)** over valid (`0`/`1`) clear-sky pixels.",
        "",
        "## 2. Event-Level Breakdown",
        "",
        "| Event | Chips | Land % | Water % | Invalid/Cloud (-1) % | Water % of Valid |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ev, st in report["events"].items():
        lines.append(
            f"| `{ev}` | {st['num_chips']} | {st['land_pct']:.2f}% | {st['water_pct']:.2f}% | "
            f"{st['invalid_cloud_pct']:.2f}% | {st['water_pct_of_valid']:.2f}% |"
        )

    lines += [
        "",
        "## 3. Sentinel-1 Backscatter Calibration Profile (GEE IW GRD `sigma0` in dB, 10 m)",
        "",
        "| Polarization | Subset | NaN % | p05 (dB) | Median (dB) | Mean ± Std (dB) | p95 (dB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pol in ("VV", "VH"):
        for subset_key, label in (
            ("overall", "All Valid"),
            ("water_pixels", "Water (`1`)"),
            ("land_pixels", "Land (`0`)"),
        ):
            st = report["sentinel1_db_stats"][pol][subset_key]
            lines.append(
                f"| `{pol}` | {label} | {st['nan_pct']:.3f}% | {st['p05']:.2f} | "
                f"{st['median']:.2f} | {st['mean']:.2f} ± {st['std']:.2f} | {st['p95']:.2f} |"
            )

    lines += [
        "",
        "> **Domain Shift Prevention Note:** Sen1Floods11 Sentinel-1 chips are already calibrated in **decibels (dB)** (`sigma0` via Google Earth Engine). Raw `sentinel-1-grd` digital numbers from other catalogs (e.g., uncalibrated Planetary Computer GRD) must NOT be fed directly into models trained here without equivalent radiometric calibration and dB conversion (audited explicitly in Issue #5).",
        "",
        "## 4. Sentinel-2 Selected 6-Band Reflectance Summary (Scaled by `/ 10000`)",
        "",
        "| Band | Used | NaN % | p05 | Median | Mean ± Std | p95 |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b_name, st in report["sentinel2_reflectance_stats"].items():
        if not st["selected_for_model"]:
            continue
        lines.append(
            f"| `{b_name}` | Yes | {st['nan_pct']:.3f}% | {st['p05']:.4f} | "
            f"{st['median']:.4f} | {st['mean']:.4f} ± {st['std']:.4f} | {st['p95']:.4f} |"
        )

    lines += [
        "",
        "![Sen1Floods11 Audit Distributions](figures/sen1floods11_audit_distributions.png)",
        "",
    ]
    output_md.write_text("\n".join(lines), encoding="utf-8")
    return output_md


def run_full_audit(data_root: Path, reports_dir: Path) -> dict[str, Any]:
    """Run complete audit across all downloaded Sen1Floods11 splits and write artifacts."""
    chips_by_split = {
        split: load_split_chips(data_root, split)
        for split in ("train", "valid", "test", "bolivia")
    }
    report, plot_arrays = audit_chips(chips_by_split)
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "issue2_data_audit.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_audit_figures(report, plot_arrays, reports_dir / "figures" / "sen1floods11_audit_distributions.png")
    write_audit_markdown(report, reports_dir / "issue2_data_audit.md")
    return report
