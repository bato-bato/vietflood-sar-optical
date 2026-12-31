"""Sen1Floods11 v1.1 downloader and PyTorch dataset loader.

Strict guarantees:
- Sentinel-1 inputs are GEE IW GRD calibrated VV/VH backscatter in dB at 10 m.
- Sentinel-2 6-band subset uses [B02, B03, B04, B08, B11, B12] (0-based indices [1, 2, 3, 7, 11, 12]).
- Hand-labeled masks preserve `-1` (invalid / cloud-masked) verbatim so losses and metrics
  strictly ignore invalid pixels.
"""

from __future__ import annotations

import csv
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import requests
import torch
from torch.utils.data import Dataset

GCS_BASE_URL = "https://storage.googleapis.com/sen1floods11/v1.1"

SPLIT_CSV_PATHS: dict[str, str] = {
    "train": "splits/flood_handlabeled/flood_train_data.csv",
    "valid": "splits/flood_handlabeled/flood_valid_data.csv",
    "test": "splits/flood_handlabeled/flood_test_data.csv",
    "bolivia": "splits/flood_handlabeled/flood_bolivia_data.csv",
}

S2_ALL_BAND_NAMES: list[str] = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
]

# 0-based indices inside Sen1Floods11 13-band S2Hand GeoTIFFs
S2_SELECTED_INDICES: list[int] = [1, 2, 3, 7, 11, 12]
S2_SELECTED_NAMES: list[str] = ["B02", "B03", "B04", "B08", "B11", "B12"]

S1_CLIP_DB: tuple[float, float] = (-30.0, 5.0)
S2_SCALE_FACTOR: float = 10000.0


@dataclass(frozen=True)
class ChipPaths:
    """Resolved local paths for a single Sen1Floods11 hand-labeled chip."""

    chip_id: str
    event: str
    split: str
    s1_path: Path
    s2_path: Path
    label_path: Path


def _download_file(url: str, dst: Path, timeout: int = 60, retries: int = 3) -> tuple[str, bool, str]:
    """Download a single URL to disk with retries; skip if already present and non-empty."""
    if dst.exists() and dst.stat().st_size > 0:
        return (str(dst.name), True, "cached")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dst)
            return (str(dst.name), True, "downloaded")
        except Exception as exc:
            last_err = str(exc)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(1.5 * attempt)
    return (str(dst.name), False, last_err)


def parse_split_csv(csv_path: Path, data_root: Path, split: str) -> list[ChipPaths]:
    """Parse a Sen1Floods11 split CSV into ChipPaths objects."""
    chips: list[ChipPaths] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 2:
                continue
            s1_name = row[0].strip()
            lbl_name = row[1].strip()
            if not s1_name.endswith(".tif"):
                continue
            chip_id = s1_name.replace("_S1Hand.tif", "")
            event = chip_id.split("_")[0]
            s2_name = f"{chip_id}_S2Hand.tif"
            chips.append(
                ChipPaths(
                    chip_id=chip_id,
                    event=event,
                    split=split,
                    s1_path=data_root / "S1Hand" / s1_name,
                    s2_path=data_root / "S2Hand" / s2_name,
                    label_path=data_root / "LabelHand" / lbl_name,
                )
            )
    return chips


def download_sen1floods11_handlabeled(
    data_root: Path,
    splits: tuple[str, ...] = ("train", "valid", "test", "bolivia"),
    base_url: str = GCS_BASE_URL,
    max_workers: int = 12,
) -> dict[str, Any]:
    """Download all Sen1Floods11 hand-labeled split CSVs and S1/S2/Label GeoTIFFs."""
    data_root = Path(data_root)
    splits_dir = data_root / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    all_tasks: list[tuple[str, Path]] = []
    seen_targets: set[Path] = set()
    chips_by_split: dict[str, int] = {}

    for split in splits:
        rel_csv = SPLIT_CSV_PATHS[split]
        csv_url = f"{base_url}/{rel_csv}"
        csv_dst = splits_dir / Path(rel_csv).name
        _, ok, msg = _download_file(csv_url, csv_dst)
        if not ok:
            raise RuntimeError(f"Failed downloading split CSV {csv_url}: {msg}")

        chips = parse_split_csv(csv_dst, data_root, split)
        chips_by_split[split] = len(chips)

        for chip in chips:
            for folder, local_path in (
                ("S1Hand", chip.s1_path),
                ("S2Hand", chip.s2_path),
                ("LabelHand", chip.label_path),
            ):
                if local_path not in seen_targets:
                    seen_targets.add(local_path)
                    url = f"{base_url}/data/flood_events/HandLabeled/{folder}/{local_path.name}"
                    all_tasks.append((url, local_path))

    downloaded = 0
    cached = 0
    failed: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_download_file, url, dst): (url, dst) for url, dst in all_tasks}
        for fut in as_completed(futures):
            name, ok, status = fut.result()
            if not ok:
                failed.append((name, status))
            elif status == "downloaded":
                downloaded += 1
            else:
                cached += 1

    return {
        "data_root": str(data_root),
        "chips_by_split": chips_by_split,
        "total_files": len(all_tasks),
        "downloaded": downloaded,
        "cached": cached,
        "failed_count": len(failed),
        "failed_examples": failed[:10],
    }


def load_split_chips(data_root: Path, split: str) -> list[ChipPaths]:
    """Load ChipPaths list for a downloaded split, keeping only chips with all 3 files."""
    data_root = Path(data_root)
    csv_name = Path(SPLIT_CSV_PATHS[split]).name
    csv_path = data_root / "splits" / csv_name
    if not csv_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")
    chips = parse_split_csv(csv_path, data_root, split)
    return [c for c in chips if c.s1_path.exists() and c.s2_path.exists() and c.label_path.exists()]


def normalize_s1_db(
    s1_raw: np.ndarray,
    clip_db: tuple[float, float] = S1_CLIP_DB,
    add_diff_channel: bool = True,
) -> np.ndarray:
    """Sanitize and scale 2-band Sentinel-1 (VV, VH in dB) to [0, 1] (+ optional VV-VH diff)."""
    arr = s1_raw.astype(np.float32, copy=True)
    lo, hi = clip_db
    invalid = ~np.isfinite(arr)
    if np.any(invalid):
        arr[invalid] = lo
    arr = np.clip(arr, lo, hi)
    norm = (arr - lo) / (hi - lo)
    if not add_diff_channel:
        return norm
    # VV - VH in dB typically lies in [-5, 20] dB
    diff = np.clip(arr[0:1] - arr[1:2], -5.0, 20.0)
    diff_norm = (diff + 5.0) / 25.0
    return np.concatenate([norm, diff_norm], axis=0).astype(np.float32)


def normalize_s2_reflectance(
    s2_raw: np.ndarray,
    selected_indices: list[int] | None = None,
    scale_factor: float = S2_SCALE_FACTOR,
) -> np.ndarray:
    """Select Sentinel-2 bands, sanitize NaN/Inf, scale to [0, 1] surface/TOA reflectance."""
    indices = S2_SELECTED_INDICES if selected_indices is None else selected_indices
    if s2_raw.shape[0] >= max(indices) + 1:
        arr = s2_raw[indices].astype(np.float32, copy=True)
    else:
        arr = s2_raw.astype(np.float32, copy=True)
    invalid = ~np.isfinite(arr)
    if np.any(invalid):
        arr[invalid] = 0.0
    # Handle either raw DN (~0-10000) or already-scaled reflectance (~0-1, occasionally >1 on glint)
    if arr.size > 0 and float(np.max(arr)) > 10.0:
        arr = arr / scale_factor
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def read_chip_raw(chip: ChipPaths) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read raw (S1 [2,H,W], S2 [13,H,W], Label [H,W]) arrays from disk."""
    with rasterio.open(chip.s1_path) as src:
        s1 = src.read().astype(np.float32)
    with rasterio.open(chip.s2_path) as src:
        s2 = src.read().astype(np.float32)
    with rasterio.open(chip.label_path) as src:
        label = src.read(1).astype(np.int64)
    return s1, s2, label


class Sen1Floods11Dataset(Dataset):
    """PyTorch Dataset yielding normalized SAR, 6-band Optical, and masked labels (-1 preserved)."""

    def __init__(
        self,
        chips: list[ChipPaths],
        augment: bool = False,
        cloud_aug_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.chips = chips
        self.augment = augment
        self.cloud_aug_prob = cloud_aug_prob
        self.seed = seed
        self._rng: np.random.Generator | None = None
        self._rng_worker_id: int | None = None

    def _get_rng(self) -> np.random.Generator:
        worker = torch.utils.data.get_worker_info()
        wid = -1 if worker is None else worker.id
        if self._rng is None or self._rng_worker_id != wid:
            self._rng_worker_id = wid
            self._rng = np.random.default_rng(self.seed + max(wid, 0) * 1009)
        return self._rng

    def __len__(self) -> int:
        return len(self.chips)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        chip = self.chips[idx]
        s1_raw, s2_raw, label = read_chip_raw(chip)
        s1 = normalize_s1_db(s1_raw, add_diff_channel=True)
        s2 = normalize_s2_reflectance(s2_raw)

        # Preserve strict masking: mark any pixel where both S1 polarizations are NaN as invalid (-1)
        s1_all_nan = ~np.isfinite(s1_raw).any(axis=0)
        if np.any(s1_all_nan):
            label = label.copy()
            label[s1_all_nan] = -1

        if self.augment:
            rng = self._get_rng()
            if rng.random() < 0.5:
                s1 = np.flip(s1, axis=2).copy()
                s2 = np.flip(s2, axis=2).copy()
                label = np.flip(label, axis=1).copy()
            if rng.random() < 0.5:
                s1 = np.flip(s1, axis=1).copy()
                s2 = np.flip(s2, axis=1).copy()
                label = np.flip(label, axis=0).copy()
            k = int(rng.integers(0, 4))
            if k > 0:
                s1 = np.rot90(s1, k=k, axes=(1, 2)).copy()
                s2 = np.rot90(s2, k=k, axes=(1, 2)).copy()
                label = np.rot90(label, k=k, axes=(0, 1)).copy()

            # Synthetic cloud occlusion / optical modality dropout during multimodal training
            if self.cloud_aug_prob > 0.0 and rng.random() < self.cloud_aug_prob:
                from vietflood.eval.cloud_occlusion import apply_synthetic_cloud_occlusion

                cov = float(rng.uniform(0.25, 1.0))
                s2, _ = apply_synthetic_cloud_occlusion(
                    s2, coverage=cov, seed=int(rng.integers(0, 1_000_000))
                )

        return {
            "chip_id": chip.chip_id,
            "event": chip.event,
            "s1": torch.from_numpy(s1),
            "s2": torch.from_numpy(s2),
            "label": torch.from_numpy(label.astype(np.int64)),
        }
