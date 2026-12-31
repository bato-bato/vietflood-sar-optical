"""Unit tests for Sen1Floods11 data normalization, -1 label masking, and audit logic."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from vietflood.data.audit import audit_chips
from vietflood.data.sen1floods11 import (
    ChipPaths,
    Sen1Floods11Dataset,
    normalize_s1_db,
    normalize_s2_reflectance,
)


def _write_dummy_tif(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 1 if data.ndim == 2 else data.shape[0]
    h, w = data.shape[-2], data.shape[-1]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=count,
        dtype=data.dtype,
        crs="EPSG:4326",
        transform=from_origin(106.5, 17.5, 0.0001, 0.0001),
    ) as dst:
        if data.ndim == 2:
            dst.write(data, 1)
        else:
            dst.write(data)


def test_normalize_s1_and_s2_sanitizes_nans() -> None:
    s1 = np.array(
        [[[-20.0, np.nan], [-5.0, 10.0]], [[-25.0, -18.0], [np.inf, -10.0]]],
        dtype=np.float32,
    )
    out_s1 = normalize_s1_db(s1, add_diff_channel=True)
    assert out_s1.shape == (3, 2, 2)
    assert np.isfinite(out_s1).all()
    assert out_s1.min() >= 0.0 and out_s1.max() <= 1.0

    s2 = np.full((13, 4, 4), 2500.0, dtype=np.float32)
    s2[1, 0, 0] = np.nan
    out_s2 = normalize_s2_reflectance(s2)
    assert out_s2.shape == (6, 4, 4)
    assert np.isfinite(out_s2).all()
    assert out_s2[0, 0, 0] == 0.0
    assert np.isclose(out_s2[0, 1, 1], 0.25)

    # Already-scaled reflectance with mild >2.0 bright glint must NOT be divided by 10000
    s2_scaled = np.full((6, 4, 4), 0.3, dtype=np.float32)
    s2_scaled[0, 0, 0] = 2.5
    out_glint = normalize_s2_reflectance(s2_scaled)
    assert np.isclose(out_glint[0, 1, 1], 0.3)
    assert np.isclose(out_glint[0, 0, 0], 1.0)


def test_dataset_preserves_invalid_labels_and_audit_counts(tmp_path: Path) -> None:
    s1 = np.full((2, 16, 16), -12.0, dtype=np.float32)
    s1[:, 0:4, 0:4] = -22.0
    s1[:, 15, 15] = np.nan  # all-NaN SAR pixel must become -1

    s2 = np.full((13, 16, 16), 1500.0, dtype=np.float32)
    lbl = np.zeros((16, 16), dtype=np.int16)
    lbl[0:4, 0:4] = 1
    lbl[12:16, 0:4] = -1

    chip = ChipPaths(
        chip_id="TestEvent_1",
        event="TestEvent",
        split="test",
        s1_path=tmp_path / "S1Hand" / "TestEvent_1_S1Hand.tif",
        s2_path=tmp_path / "S2Hand" / "TestEvent_1_S2Hand.tif",
        label_path=tmp_path / "LabelHand" / "TestEvent_1_LabelHand.tif",
    )
    _write_dummy_tif(chip.s1_path, s1)
    _write_dummy_tif(chip.s2_path, s2)
    _write_dummy_tif(chip.label_path, lbl)

    ds = Sen1Floods11Dataset([chip], augment=False)
    sample = ds[0]
    assert sample["s1"].shape == (3, 16, 16)
    assert sample["s2"].shape == (6, 16, 16)
    assert int(sample["label"][12, 0]) == -1
    assert int(sample["label"][15, 15]) == -1
    assert int(sample["label"][0, 0]) == 1

    report, _ = audit_chips({"test": [chip]}, subsample_stride=1)
    assert report["splits"]["test"]["pixels_water"] == 16
    assert report["splits"]["test"]["pixels_invalid"] == 16
    assert report["splits"]["test"]["pixels_land"] == 256 - 32
    assert report["sentinel1_db_stats"]["VV"]["land_pixels"]["nan_pct"] > 0.0
    assert report["sentinel1_db_stats"]["VV"]["water_pixels"]["nan_pct"] == 0.0

    from vietflood.training.trainer import DiskCachedSen1Floods11Dataset

    cache_dir = tmp_path / "cache"
    cached_ds = DiskCachedSen1Floods11Dataset([chip], cache_dir=cache_dir, crop_size=8, augment=True)
    cached_sample = cached_ds[0]
    assert cached_sample["s1"].shape == (3, 8, 8)
    assert (cache_dir / f"{chip.chip_id}.npz").exists()
    assert not list(cache_dir.glob("*.tmp.npz"))
