"""Unit tests for configuration loading."""

from pathlib import Path

from vietflood.config import load_config


def test_load_default_config() -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.project.name == "vietflood-sar-optical"
    assert cfg.sen1floods11.invalid_label_value == -1
    assert len(cfg.sen1floods11.s2_selected_band_indices) == 6
    assert cfg.cloud_occlusion.coverages == [0.0, 0.3, 0.6, 0.9]
    assert len(cfg.vietnam_case.bbox) == 4
