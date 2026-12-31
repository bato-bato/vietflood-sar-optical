"""Run rule-based SAR/Optical baselines and Synthetic Cloud Occlusion Benchmark (Issue #3)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from vietflood.config import load_config
from vietflood.data.sen1floods11 import (
    ChipPaths,
    load_split_chips,
    normalize_s2_reflectance,
    read_chip_raw,
)
from vietflood.eval.cloud_occlusion import apply_synthetic_cloud_occlusion
from vietflood.eval.metrics import BinarySegmentationMeter
from vietflood.models.baselines import (
    predict_cloud_aware_rule_fusion,
    predict_mndwi,
    predict_ndwi,
    predict_sar_otsu,
    predict_sar_threshold,
)


def _chip_seed(chip_id: str, coverage: float, base_seed: int) -> int:
    key = f"{chip_id}:{coverage:.2f}:{base_seed}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def _mask_s1_nan_pixels(s1_raw: np.ndarray, lbl: np.ndarray) -> np.ndarray:
    """Align valid-pixel mask with DL evaluation by marking all-NaN SAR pixels as invalid (-1)."""
    s1_all_nan = ~np.isfinite(s1_raw).any(axis=0)
    if np.any(s1_all_nan):
        lbl = lbl.copy()
        lbl[s1_all_nan] = -1
    return lbl


def tune_thresholds_on_valid(valid_chips: list[ChipPaths]) -> dict[str, float]:
    """Grid-search SAR VV/VH and optical NDWI/MNDWI thresholds strictly on validation split."""
    cached = []
    for chip in valid_chips:
        s1_raw, s2_raw, lbl = read_chip_raw(chip)
        lbl = _mask_s1_nan_pixels(s1_raw, lbl)
        s2_6 = normalize_s2_reflectance(s2_raw)
        cached.append((s1_raw, s2_6, lbl))

    best_sar = (-15.0, -22.0, -1.0)
    for vv_t in (-13.0, -14.0, -15.0, -16.0):
        for vh_t in (-20.0, -21.0, -22.0, -23.0, -24.0):
            meter = BinarySegmentationMeter()
            for s1_raw, _, lbl in cached:
                meter.update(predict_sar_threshold(s1_raw, vv_t, vh_t), lbl)
            iou = float(meter.compute()["water_iou"])
            if iou > best_sar[2]:
                best_sar = (vv_t, vh_t, iou)

    best_ndwi = (0.0, -1.0)
    for t in (-0.15, -0.05, 0.0, 0.05, 0.10, 0.15):
        meter = BinarySegmentationMeter()
        for _, s2_6, lbl in cached:
            meter.update(predict_ndwi(s2_6, threshold=t), lbl)
        iou = float(meter.compute()["water_iou"])
        if iou > best_ndwi[1]:
            best_ndwi = (t, iou)

    best_mndwi = (0.0, -1.0)
    for t in (-0.15, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20):
        meter = BinarySegmentationMeter()
        for _, s2_6, lbl in cached:
            meter.update(predict_mndwi(s2_6, threshold=t), lbl)
        iou = float(meter.compute()["water_iou"])
        if iou > best_mndwi[1]:
            best_mndwi = (t, iou)

    return {
        "sar_vv_db": best_sar[0],
        "sar_vh_db": best_sar[1],
        "sar_valid_iou": best_sar[2],
        "ndwi_thresh": best_ndwi[0],
        "ndwi_valid_iou": best_ndwi[1],
        "mndwi_thresh": best_mndwi[0],
        "mndwi_valid_iou": best_mndwi[1],
    }


def evaluate_baselines_on_split(
    chips: list[ChipPaths],
    tuned: dict[str, float],
    coverages: list[float],
    base_seed: int,
) -> dict[str, dict[str, Any]]:
    """Evaluate all rule-based baselines across Synthetic Cloud Occlusion coverages."""
    methods = ["sar_otsu", "sar_calibrated", "optical_ndwi", "optical_mndwi", "rule_cloud_fusion"]
    results: dict[str, dict[str, Any]] = {m: {} for m in methods}

    for cov in coverages:
        meters = {m: BinarySegmentationMeter() for m in methods}
        for chip in chips:
            s1_raw, s2_raw, lbl = read_chip_raw(chip)
            lbl = _mask_s1_nan_pixels(s1_raw, lbl)
            s2_6 = normalize_s2_reflectance(s2_raw)
            s2_occ, _ = apply_synthetic_cloud_occlusion(
                s2_6, coverage=cov, seed=_chip_seed(chip.chip_id, cov, base_seed)
            )
            meters["sar_otsu"].update(predict_sar_otsu(s1_raw), lbl)
            meters["sar_calibrated"].update(
                predict_sar_threshold(s1_raw, tuned["sar_vv_db"], tuned["sar_vh_db"]), lbl
            )
            meters["optical_ndwi"].update(
                predict_ndwi(s2_occ, threshold=tuned["ndwi_thresh"]), lbl
            )
            meters["optical_mndwi"].update(
                predict_mndwi(s2_occ, threshold=tuned["mndwi_thresh"]), lbl
            )
            meters["rule_cloud_fusion"].update(
                predict_cloud_aware_rule_fusion(
                    s1_raw,
                    s2_occ,
                    mndwi_thresh=tuned["mndwi_thresh"],
                    vv_thresh_db=tuned["sar_vv_db"],
                    vh_thresh_db=tuned["sar_vh_db"],
                ),
                lbl,
            )

        cov_key = f"{int(round(cov * 100))}%"
        for m in methods:
            results[m][cov_key] = meters[m].compute()

    return results


def plot_baseline_occlusion(report: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150, sharey=True)
    cov_labels = ["0%", "30%", "60%", "90%"]
    cov_vals = [0, 30, 60, 90]
    styles = {
        "optical_mndwi": ("Optical MNDWI (Rule)", "#ff7f0e", "o-"),
        "optical_ndwi": ("Optical NDWI (Rule)", "#d62728", "s--"),
        "sar_otsu": ("SAR Otsu VV (Rule)", "#2ca02c", "^-"),
        "sar_calibrated": ("SAR Calibrated VV+VH (Rule)", "#1f77b4", "D-"),
        "rule_cloud_fusion": ("Rule Cloud-Aware Fusion", "#9467bd", "P-"),
    }

    for ax, split_name, title in (
        (axes[0], "test", "Sen1Floods11 Test Split (n=90)"),
        (axes[1], "bolivia", "Independent OOD Bolivia Split (n=15)"),
    ):
        for method, (label, color, fmt) in styles.items():
            ious = [report["splits"][split_name][method][c]["water_iou"] for c in cov_labels]
            ax.plot(cov_vals, ious, fmt, color=color, linewidth=2.0, markersize=6, label=label)
        ax.set_title(title)
        ax.set_xlabel("Synthetic Optical Cloud Occlusion (%)")
        ax.set_xticks(cov_vals)
        ax.set_ylim(0.0, 0.85)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")

    axes[0].set_ylabel("Water IoU (Strict Valid Pixels, -1 Ignored)")
    fig.suptitle("Issue #3 — Rule-Based Baselines under Synthetic Cloud Occlusion", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_baseline_markdown(report: dict[str, Any], out_md: Path) -> Path:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    tuned = report["tuned_on_valid"]
    lines = [
        "# Issue #3 — Rule-Based SAR/Optical Baselines & Synthetic Cloud Occlusion Benchmark",
        "",
        "## 1. Validation-Tuned Rule Thresholds (Zero Test/Bolivia Leakage)",
        f"- **SAR Calibrated (`VV < {tuned['sar_vv_db']} dB` & `VH < {tuned['sar_vh_db']} dB`):** Valid Water IoU = `{tuned['sar_valid_iou']:.4f}`",
        f"- **Optical NDWI (`> {tuned['ndwi_thresh']}`):** Valid Water IoU = `{tuned['ndwi_valid_iou']:.4f}`",
        f"- **Optical MNDWI (`> {tuned['mndwi_thresh']}`):** Valid Water IoU = `{tuned['mndwi_valid_iou']:.4f}`",
        "",
        "## 2. Independent OOD Bolivia Split — Water IoU across Cloud Occlusion (`0% -> 90%`)",
        "",
        "| Baseline | 0% Cloud | 30% Cloud | 60% Cloud | 90% Cloud | 0% F1 | 90% F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split_key, _title in (
        ("bolivia", "Bolivia"),
        ("test", "Test"),
    ):
        if split_key == "test":
            lines += [
                "",
                "## 3. Sen1Floods11 Test Split (`n=90`) — Water IoU across Cloud Occlusion (`0% -> 90%`)",
                "",
                "| Baseline | 0% Cloud | 30% Cloud | 60% Cloud | 90% Cloud | 0% F1 | 90% F1 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        sp = report["splits"][split_key]
        for method in ("optical_mndwi", "optical_ndwi", "sar_otsu", "sar_calibrated", "rule_cloud_fusion"):
            m = sp[method]
            lines.append(
                f"| `{method}` | {m['0%']['water_iou']:.4f} | {m['30%']['water_iou']:.4f} | "
                f"{m['60%']['water_iou']:.4f} | {m['90%']['water_iou']:.4f} | "
                f"{m['0%']['f1']:.4f} | {m['90%']['f1']:.4f} |"
            )

    lines += [
        "",
        "![Rule-Based Cloud Occlusion Benchmark](figures/baseline_cloud_occlusion.png)",
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def main() -> None:
    cfg = load_config("configs/default.yaml")
    root = Path(cfg.project.raw_sen1floods11_dir)
    reports_dir = Path(cfg.project.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    valid_chips = load_split_chips(root, "valid")
    test_chips = load_split_chips(root, "test")
    bolivia_chips = load_split_chips(root, "bolivia")

    tuned = tune_thresholds_on_valid(valid_chips)
    report = {
        "tuned_on_valid": tuned,
        "coverages": cfg.cloud_occlusion.coverages,
        "splits": {
            "test": evaluate_baselines_on_split(
                test_chips, tuned, cfg.cloud_occlusion.coverages, cfg.cloud_occlusion.base_seed
            ),
            "bolivia": evaluate_baselines_on_split(
                bolivia_chips, tuned, cfg.cloud_occlusion.coverages, cfg.cloud_occlusion.base_seed
            ),
        },
    }

    (reports_dir / "issue3_baselines.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_baseline_occlusion(report, reports_dir / "figures" / "baseline_cloud_occlusion.png")
    write_baseline_markdown(report, reports_dir / "issue3_baselines.md")
    print(json.dumps(tuned, indent=2))
    print("Bolivia 0% vs 90% IoU:")
    for method, res in report["splits"]["bolivia"].items():
        print(f"  {method:20s}: 0%={res['0%']['water_iou']:.4f} -> 90%={res['90%']['water_iou']:.4f}")


if __name__ == "__main__":
    main()
