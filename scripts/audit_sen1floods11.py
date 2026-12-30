"""CLI script to audit Sen1Floods11 hand-labeled splits and generate Issue #2 reports."""

from __future__ import annotations

import json
from pathlib import Path

from vietflood.config import load_config
from vietflood.data.audit import run_full_audit


def main() -> None:
    cfg = load_config("configs/default.yaml")
    report = run_full_audit(
        data_root=Path(cfg.project.raw_sen1floods11_dir),
        reports_dir=Path(cfg.project.reports_dir),
    )
    print(json.dumps(report["splits"], indent=2))
    print("Audit written to reports/issue2_data_audit.{json,md}")


if __name__ == "__main__":
    main()
