"""Evaluate trained Optical, SAR, and Fusion models across 0%-90% Synthetic Cloud Occlusion."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from vietflood.config import load_config
from vietflood.data.sen1floods11 import (
    ChipPaths,
    load_split_chips,
    normalize_s1_db,
    normalize_s2_reflectance,
    read_chip_raw,
)
from vietflood.eval.cloud_occlusion import apply_synthetic_cloud_occlusion
from vietflood.eval.metrics import BinarySegmentationMeter
from vietflood.models.segmentation import FloodSegmentationModel


def _chip_seed(chip_id: str, coverage: float, base_seed: int) -> int:
    key = f"{chip_id}:{coverage:.2f}:{base_seed}".encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def load_trained_model(ckpt_path: Path, device: torch.device) -> tuple[FloodSegmentationModel, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = FloodSegmentationModel(
        modality=cfg["modality"],
        encoder_name=cfg["encoder_name"],
        encoder_weights=None,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def benchmark_inference_ms(model: FloodSegmentationModel, device: torch.device, runs: int = 25) -> float:
    s1 = torch.randn(1, 3, 512, 512, device=device)
    s2 = torch.randn(1, 6, 512, 512, device=device)
    for _ in range(5):
        _ = model(s1, s2)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(s1, s2)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round(1000.0 * (time.perf_counter() - t0) / runs, 2)


@torch.no_grad()
def evaluate_models_on_split(
    models: dict[str, FloodSegmentationModel],
    chips: list[ChipPaths],
    coverages: list[float],
    base_seed: int,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {name: {} for name in models}
    for cov in coverages:
        meters = {name: BinarySegmentationMeter() for name in models}
        for chip in chips:
            s1_raw, s2_raw, lbl = read_chip_raw(chip)
            s1_norm = normalize_s1_db(s1_raw, add_diff_channel=True)
            s2_norm = normalize_s2_reflectance(s2_raw)
            s1_all_nan = ~np.isfinite(s1_raw).any(axis=0)
            if np.any(s1_all_nan):
                lbl = lbl.copy()
                lbl[s1_all_nan] = -1

            s2_occ, _ = apply_synthetic_cloud_occlusion(
                s2_norm, coverage=cov, seed=_chip_seed(chip.chip_id, cov, base_seed)
            )
            t_s1 = torch.from_numpy(s1_norm).unsqueeze(0).to(device)
            t_s2 = torch.from_numpy(s2_occ).unsqueeze(0).to(device)

            for name, model in models.items():
                logits = model(t_s1, t_s2)
                pred = (torch.sigmoid(logits).squeeze().cpu().numpy() >= 0.5).astype(np.uint8)
                meters[name].update(pred, lbl)

        cov_key = f"{int(round(cov * 100))}%"
        for name in models:
            results[name][cov_key] = meters[name].compute()
    return results


def plot_robustness_curve(
    dl_report: dict[str, Any],
    baseline_report: dict[str, Any] | None,
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150, sharey=True)
    cov_labels = ["0%", "30%", "60%", "90%"]
    cov_vals = [0, 30, 60, 90]

    dl_styles = {
        "optical_unet_resnet18": ("Optical-only U-Net", "#e6550d", "o-"),
        "sar_unet_resnet18": ("SAR-only U-Net", "#3182bd", "s-"),
        "fusion_unet_resnet18": ("SAR+Optical Gated Fusion U-Net", "#2ca02c", "D-"),
    }

    for ax, split_name, title in (
        (axes[0], "test", "Sen1Floods11 Test Split (n=90)"),
        (axes[1], "bolivia", "Independent OOD Bolivia Split (n=15)"),
    ):
        for name, (label, color, fmt) in dl_styles.items():
            ious = [dl_report["splits"][split_name][name][c]["water_iou"] for c in cov_labels]
            ax.plot(cov_vals, ious, fmt, color=color, linewidth=2.5, markersize=7, label=label)

        if baseline_report is not None:
            for b_key, b_label, b_color in (
                ("optical_ndwi", "Baseline: Optical NDWI", "#ffbb78"),
                ("sar_otsu", "Baseline: SAR Otsu", "#9ecae1"),
                ("rule_cloud_fusion", "Baseline: Rule Cloud Fusion", "#c5b0d5"),
            ):
                ious = [baseline_report["splits"][split_name][b_key][c]["water_iou"] for c in cov_labels]
                ax.plot(cov_vals, ious, "--", color=b_color, linewidth=1.6, label=b_label)

        ax.set_title(title)
        ax.set_xlabel("Synthetic Optical Cloud Occlusion (%)")
        ax.set_xticks(cov_vals)
        ax.set_ylim(0.0, 0.95)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")

    axes[0].set_ylabel("Water IoU (Strict Valid Pixels, -1 Ignored)")
    fig.suptitle("Issue #4 — Multimodal SAR+Optical Resilience Under Cloud Occlusion (0% -> 90%)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


@torch.no_grad()
def plot_bolivia_visual_examples(
    models: dict[str, FloodSegmentationModel],
    bolivia_chips: list[ChipPaths],
    base_seed: int,
    device: torch.device,
    out_path: Path,
) -> Path:
    """Plot a Bolivia OOD flood chip under 0% vs 90% cloud occlusion across all 3 DL models."""
    # Pick chip with high valid water content for informative visualization
    best_chip = bolivia_chips[0]
    best_water = -1
    for chip in bolivia_chips:
        _, _, lbl = read_chip_raw(chip)
        w = int(np.sum(lbl == 1))
        if w > best_water:
            best_water = w
            best_chip = chip

    s1_raw, s2_raw, lbl = read_chip_raw(best_chip)
    s1_norm = normalize_s1_db(s1_raw, add_diff_channel=True)
    s2_norm = normalize_s2_reflectance(s2_raw)
    s2_90, _ = apply_synthetic_cloud_occlusion(
        s2_norm, coverage=0.9, seed=_chip_seed(best_chip.chip_id, 0.9, base_seed)
    )

    t_s1 = torch.from_numpy(s1_norm).unsqueeze(0).to(device)

    preds_by_cov: dict[str, dict[str, np.ndarray]] = {}
    for cov_tag, s2_in in (("0%", s2_norm), ("90%", s2_90)):
        t_s2 = torch.from_numpy(s2_in).unsqueeze(0).to(device)
        preds_by_cov[cov_tag] = {}
        for name, model in models.items():
            logits = model(t_s1, t_s2)
            preds_by_cov[cov_tag][name] = (
                torch.sigmoid(logits).squeeze().cpu().numpy() >= 0.5
            ).astype(np.uint8)

    fig, axes = plt.subplots(2, 5, figsize=(16, 6.8), dpi=150)

    def to_rgb(s2_6: np.ndarray) -> np.ndarray:
        rgb = np.stack([s2_6[2], s2_6[1], s2_6[0]], axis=-1)
        return np.clip(rgb * 2.8, 0.0, 1.0)

    gt_vis = np.zeros((*lbl.shape, 3), dtype=np.float32)
    gt_vis[lbl == 0] = [0.22, 0.25, 0.28]
    gt_vis[lbl == 1] = [0.12, 0.56, 0.95]
    gt_vis[lbl == -1] = [0.85, 0.20, 0.20]

    for row, (cov_tag, s2_img) in enumerate((("0%", s2_norm), ("90%", s2_90))):
        axes[row, 0].imshow(to_rgb(s2_img))
        axes[row, 0].set_title(f"Optical RGB ({cov_tag} Cloud)")
        axes[row, 1].imshow(np.clip(s1_raw[0], -25, 0), cmap="gray")
        axes[row, 1].set_title("SAR VV (dB) [Cloud-free]")
        axes[row, 2].imshow(gt_vis)
        axes[row, 2].set_title("Ground Truth (Blue=Water, Red=-1)")
        axes[row, 3].imshow(preds_by_cov[cov_tag]["optical_unet_resnet18"], cmap="Blues", vmin=0, vmax=1)
        axes[row, 3].set_title(f"Optical-only U-Net ({cov_tag})")
        axes[row, 4].imshow(preds_by_cov[cov_tag]["fusion_unet_resnet18"], cmap="Blues", vmin=0, vmax=1)
        axes[row, 4].set_title(f"SAR+Optical Fusion ({cov_tag})")
        for c in range(5):
            axes[row, c].axis("off")

    fig.suptitle(f"OOD Bolivia Example ({best_chip.chip_id}): Clear Sky (0%) vs Heavy Cloud Occlusion (90%)", fontsize=12)
    fig.tight_layout(h_pad=1.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_benchmark_markdown(report: dict[str, Any], out_md: Path) -> Path:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Issue #4 — Deep Learning Ablation & Cloud Occlusion Robustness Benchmark",
        "",
        "## 1. Model Complexity & Inference Latency (`512x512` Chip)",
        "",
        "| Model | Modality | Encoder | Params (M) | Best Valid IoU | Inference Latency (ms, GPU) |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for name, meta in report["models"].items():
        lines.append(
            f"| `{name}` | `{meta['modality']}` | `{meta['encoder_name']}` | "
            f"{meta['params'] / 1e6:.2f}M | {meta['best_val_water_iou']:.4f} | {meta['latency_ms_512']:.2f} ms |"
        )

    for split_key, heading in (
        ("bolivia", "2. Independent OOD Bolivia Split (`n=15`) — Water IoU & F1 (`0% -> 90%` Cloud)"),
        ("test", "3. Sen1Floods11 Test Split (`n=90`) — Water IoU & F1 (`0% -> 90%` Cloud)"),
    ):
        lines += [
            "",
            f"## {heading}",
            "",
            "| Model | 0% Cloud IoU | 30% Cloud IoU | 60% Cloud IoU | 90% Cloud IoU | 0% F1 | 90% F1 | IoU Retention (90%/0%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        sp = report["splits"][split_key]
        for name in ("optical_unet_resnet18", "sar_unet_resnet18", "fusion_unet_resnet18"):
            m = sp[name]
            iou0 = m["0%"]["water_iou"]
            iou90 = m["90%"]["water_iou"]
            ret = 100.0 * iou90 / max(iou0, 1e-6)
            lines.append(
                f"| `{name}` | {iou0:.4f} | {m['30%']['water_iou']:.4f} | "
                f"{m['60%']['water_iou']:.4f} | {iou90:.4f} | "
                f"{m['0%']['f1']:.4f} | {m['90%']['f1']:.4f} | **{ret:.1f}%** |"
            )

    lines += [
        "",
        "![Cloud Occlusion Robustness Curve](figures/cloud_occlusion_robustness.png)",
        "",
        "![Bolivia OOD Visual Comparison](figures/bolivia_predictions.png)",
        "",
    ]
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md


def main() -> None:
    cfg = load_config("configs/default.yaml")
    root = Path(cfg.project.raw_sen1floods11_dir)
    ckpt_dir = Path(cfg.project.checkpoints_dir)
    reports_dir = Path(cfg.project.reports_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_names = ["optical_unet_resnet18", "sar_unet_resnet18", "fusion_unet_resnet18"]
    models: dict[str, FloodSegmentationModel] = {}
    models_meta: dict[str, Any] = {}

    for name in model_names:
        model, ckpt = load_trained_model(ckpt_dir / f"{name}_best.pt", device)
        models[name] = model
        models_meta[name] = {
            "modality": ckpt["config"]["modality"],
            "encoder_name": ckpt["config"]["encoder_name"],
            "params": model.count_parameters(),
            "best_epoch": ckpt["epoch"],
            "best_val_water_iou": float(ckpt["val_metrics"]["water_iou"]),
            "latency_ms_512": benchmark_inference_ms(model, device),
            "device": str(device),
        }

    test_chips = load_split_chips(root, "test")
    bolivia_chips = load_split_chips(root, "bolivia")

    report = {
        "models": models_meta,
        "coverages": cfg.cloud_occlusion.coverages,
        "splits": {
            "test": evaluate_models_on_split(
                models, test_chips, cfg.cloud_occlusion.coverages, cfg.cloud_occlusion.base_seed, device
            ),
            "bolivia": evaluate_models_on_split(
                models, bolivia_chips, cfg.cloud_occlusion.coverages, cfg.cloud_occlusion.base_seed, device
            ),
        },
    }

    (reports_dir / "issue4_model_benchmarks.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    baseline_path = reports_dir / "issue3_baselines.json"
    baseline_report = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None
    plot_robustness_curve(report, baseline_report, reports_dir / "figures" / "cloud_occlusion_robustness.png")
    plot_bolivia_visual_examples(
        models, bolivia_chips, cfg.cloud_occlusion.base_seed, device, reports_dir / "figures" / "bolivia_predictions.png"
    )
    write_benchmark_markdown(report, reports_dir / "issue4_model_benchmarks.md")

    print("Bolivia OOD Water IoU (0% -> 90% Cloud):")
    for name in model_names:
        r = report["splits"]["bolivia"][name]
        print(
            f"  {name:24s}: 0%={r['0%']['water_iou']:.4f} | 30%={r['30%']['water_iou']:.4f} | "
            f"60%={r['60%']['water_iou']:.4f} | 90%={r['90%']['water_iou']:.4f}"
        )


if __name__ == "__main__":
    main()
