"""CLI script to download Sen1Floods11 v1.1 hand-labeled splits from public GCS."""

from __future__ import annotations

import json
from pathlib import Path

from vietflood.config import load_config
from vietflood.data.sen1floods11 import download_sen1floods11_handlabeled


def main() -> None:
    cfg = load_config("configs/default.yaml")
    summary = download_sen1floods11_handlabeled(
        data_root=Path(cfg.project.raw_sen1floods11_dir),
        base_url=cfg.sen1floods11.gcs_base_url,
        max_workers=12,
    )
    print(json.dumps(summary, indent=2))
    if summary["failed_count"] > 0:
        raise SystemExit(f"Download finished with {summary['failed_count']} failures.")


if __name__ == "__main__":
    main()
