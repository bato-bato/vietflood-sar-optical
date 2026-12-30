"""Train Optical-only, SAR-only, and Multimodal SAR+Optical Fusion flood models (Issue #4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vietflood.training.trainer import load_experiment_config, train_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sen1Floods11 segmentation experiments.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[
            "configs/exp_optical.yaml",
            "configs/exp_sar.yaml",
            "configs/exp_fusion.yaml",
        ],
    )
    args = parser.parse_args()

    summaries = []
    for cfg_path in args.configs:
        cfg = load_experiment_config(Path(cfg_path))
        print(f"=== Starting experiment: {cfg.name} ({cfg.modality}) ===")
        summary = train_experiment(cfg)
        summaries.append(
            {
                k: summary[k]
                for k in ("name", "modality", "params", "best_epoch", "best_val_water_iou", "elapsed_seconds")
            }
        )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
