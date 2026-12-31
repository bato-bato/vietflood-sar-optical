"""FP32-safe PyTorch training loop with strict -1 masking, water-biased cropping, and NaN guard.

Note: Consumer Turing GPUs without Tensor Cores (e.g., GTX 1650) can produce NaNs under
FP16 autocast in segmentation losses. This trainer defaults to FP32 (`use_amp=False`) and
enforces a fail-fast non-finite loss check on every step.
"""

from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from pydantic import BaseModel
from torch.utils.data import DataLoader, Dataset

from vietflood.data.sen1floods11 import (
    ChipPaths,
    load_split_chips,
    normalize_s1_db,
    normalize_s2_reflectance,
    read_chip_raw,
)
from vietflood.eval.cloud_occlusion import apply_synthetic_cloud_occlusion
from vietflood.eval.metrics import BinarySegmentationMeter
from vietflood.models.segmentation import FloodSegmentationModel, MaskedBCEDiceLoss, Modality


class ExperimentConfig(BaseModel):
    name: str
    modality: Modality
    encoder_name: str = "resnet18"
    encoder_weights: str | None = "imagenet"
    epochs: int = 24
    batch_size: int = 8
    val_batch_size: int = 4
    crop_size: int = 256
    grad_accum_steps: int = 1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    pos_weight: float = 2.0
    cloud_aug_prob: float = 0.0
    optical_dropout_prob: float = 0.0
    use_amp: bool = False
    seed: int = 42
    data_root: Path = Path("data/raw/sen1floods11")
    processed_cache_dir: Path = Path("data/processed/sen1floods11_npy")
    checkpoints_dir: Path = Path("checkpoints")


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        return ExperimentConfig.model_validate(yaml.safe_load(f))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_preprocessed_disk_cache(chips: list[ChipPaths], cache_dir: Path) -> None:
    """Save lightweight float16/int8 .npz tensors on disk once to eliminate slow GeoTIFF I/O & RAM bloat."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for chip in chips:
        out = cache_dir / f"{chip.chip_id}.npz"
        if out.exists() and out.stat().st_size > 0:
            continue
        s1_raw, s2_raw, lbl = read_chip_raw(chip)
        s1 = normalize_s1_db(s1_raw, add_diff_channel=True).astype(np.float16)
        s2 = normalize_s2_reflectance(s2_raw).astype(np.float16)
        s1_all_nan = ~np.isfinite(s1_raw).any(axis=0)
        if np.any(s1_all_nan):
            lbl = lbl.copy()
            lbl[s1_all_nan] = -1
        tmp = cache_dir / f"{chip.chip_id}.tmp.npz"
        with tmp.open("wb") as f:
            np.savez(f, s1=s1, s2=s2, label=lbl.astype(np.int8))
        tmp.replace(out)


class DiskCachedSen1Floods11Dataset(Dataset):
    """Memory-safe disk-cached dataset supporting water-aware random crops and synthetic cloud aug."""

    def __init__(
        self,
        chips: list[ChipPaths],
        cache_dir: Path,
        crop_size: int | None = 256,
        augment: bool = False,
        cloud_aug_prob: float = 0.0,
        optical_dropout_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.chips = chips
        self.cache_dir = Path(cache_dir)
        self.crop_size = crop_size
        self.augment = augment
        self.cloud_aug_prob = cloud_aug_prob
        self.optical_dropout_prob = optical_dropout_prob
        self.seed = seed
        self._rng: np.random.Generator | None = None
        self._rng_worker_id: int | None = None
        ensure_preprocessed_disk_cache(chips, self.cache_dir)

    def _get_rng(self) -> np.random.Generator:
        worker = torch.utils.data.get_worker_info()
        wid = -1 if worker is None else worker.id
        if self._rng is None or self._rng_worker_id != wid:
            self._rng_worker_id = wid
            self._rng = np.random.default_rng(self.seed + max(wid, 0) * 1009)
        return self._rng

    def __len__(self) -> int:
        return len(self.chips)

    def _random_crop(
        self, s1: np.ndarray, s2: np.ndarray, lbl: np.ndarray, size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = lbl.shape
        if h <= size and w <= size:
            return s1, s2, lbl
        rng = self._get_rng()
        # Bias 60% of crops toward water pixels when available to counter class imbalance
        if rng.random() < 0.60:
            ys, xs = np.where(lbl == 1)
            if ys.size > 0:
                pick = int(rng.integers(0, ys.size))
                cy, cx = int(ys[pick]), int(xs[pick])
                y0 = int(np.clip(cy - size // 2 + int(rng.integers(-size // 4, size // 4 + 1)), 0, h - size))
                x0 = int(np.clip(cx - size // 2 + int(rng.integers(-size // 4, size // 4 + 1)), 0, w - size))
                return (
                    s1[:, y0 : y0 + size, x0 : x0 + size].copy(),
                    s2[:, y0 : y0 + size, x0 : x0 + size].copy(),
                    lbl[y0 : y0 + size, x0 : x0 + size].copy(),
                )
        y0 = int(rng.integers(0, h - size + 1))
        x0 = int(rng.integers(0, w - size + 1))
        return (
            s1[:, y0 : y0 + size, x0 : x0 + size].copy(),
            s2[:, y0 : y0 + size, x0 : x0 + size].copy(),
            lbl[y0 : y0 + size, x0 : x0 + size].copy(),
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        chip = self.chips[idx]
        with np.load(self.cache_dir / f"{chip.chip_id}.npz") as npz:
            s1 = npz["s1"].astype(np.float32)
            s2 = npz["s2"].astype(np.float32)
            lbl = npz["label"].astype(np.int64)

        if self.crop_size is not None and self.augment:
            s1, s2, lbl = self._random_crop(s1, s2, lbl, self.crop_size)

        if self.augment:
            rng = self._get_rng()
            if rng.random() < 0.5:
                s1 = np.flip(s1, axis=2).copy()
                s2 = np.flip(s2, axis=2).copy()
                lbl = np.flip(lbl, axis=1).copy()
            if rng.random() < 0.5:
                s1 = np.flip(s1, axis=1).copy()
                s2 = np.flip(s2, axis=1).copy()
                lbl = np.flip(lbl, axis=0).copy()
            k = int(rng.integers(0, 4))
            if k > 0:
                s1 = np.rot90(s1, k=k, axes=(1, 2)).copy()
                s2 = np.rot90(s2, k=k, axes=(1, 2)).copy()
                lbl = np.rot90(lbl, k=k, axes=(0, 1)).copy()

            if self.optical_dropout_prob > 0.0 and rng.random() < self.optical_dropout_prob:
                s2, _ = apply_synthetic_cloud_occlusion(
                    s2, coverage=1.0, seed=int(rng.integers(0, 1_000_000))
                )
            elif self.cloud_aug_prob > 0.0 and rng.random() < self.cloud_aug_prob:
                cov = float(rng.uniform(0.20, 0.95))
                s2, _ = apply_synthetic_cloud_occlusion(
                    s2, coverage=cov, seed=int(rng.integers(0, 1_000_000))
                )

        return {
            "chip_id": chip.chip_id,
            "s1": torch.from_numpy(s1),
            "s2": torch.from_numpy(s2),
            "label": torch.from_numpy(lbl),
        }


@torch.no_grad()
def evaluate_loader(
    model: FloodSegmentationModel,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    model.eval()
    meter = BinarySegmentationMeter()
    for batch in loader:
        s1 = batch["s1"].to(device, non_blocking=True)
        s2 = batch["s2"].to(device, non_blocking=True)
        lbl = batch["label"].numpy()
        logits = model(s1, s2)
        preds = (torch.sigmoid(logits).squeeze(1) >= threshold).cpu().numpy().astype(np.uint8)
        meter.update(preds, lbl)
    return meter.compute()


def train_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    """Train a single modality experiment and save the best validation Water IoU checkpoint."""
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.use_amp and device.type == "cuda"

    train_chips = load_split_chips(cfg.data_root, "train")
    valid_chips = load_split_chips(cfg.data_root, "valid")

    train_ds = DiskCachedSen1Floods11Dataset(
        train_chips,
        cache_dir=cfg.processed_cache_dir,
        crop_size=cfg.crop_size,
        augment=True,
        cloud_aug_prob=cfg.cloud_aug_prob,
        optical_dropout_prob=cfg.optical_dropout_prob,
        seed=cfg.seed,
    )
    valid_ds = DiskCachedSen1Floods11Dataset(
        valid_chips,
        cache_dir=cfg.processed_cache_dir,
        crop_size=None,  # Full 512x512 validation
        augment=False,
        seed=cfg.seed,
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, drop_last=False
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=cfg.val_batch_size, shuffle=False, num_workers=0
    )

    model = FloodSegmentationModel(
        modality=cfg.modality,
        encoder_name=cfg.encoder_name,
        encoder_weights=cfg.encoder_weights,
    ).to(device)

    criterion = MaskedBCEDiceLoss(invalid_label=-1, pos_weight=cfg.pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cfg.checkpoints_dir / f"{cfg.name}_best.pt"

    best_iou = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            s1 = batch["s1"].to(device, non_blocking=True)
            s2 = batch["s2"].to(device, non_blocking=True)
            lbl = batch["label"].to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast(device_type=device.type):
                    logits = model(s1, s2)
                    loss = criterion(logits, lbl) / cfg.grad_accum_steps
            else:
                logits = model(s1, s2)
                loss = criterion(logits, lbl) / cfg.grad_accum_steps

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss ({loss.item()}) at {cfg.name} epoch {epoch} step {step_idx}")

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item()) * cfg.grad_accum_steps
            steps += 1

            if step_idx % cfg.grad_accum_steps == 0 or step_idx == len(train_loader):
                if use_amp:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        val_metrics = evaluate_loader(model, valid_loader, device)
        val_iou = float(val_metrics["water_iou"])
        avg_loss = running_loss / max(steps, 1)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_water_iou": val_iou,
                "val_f1": float(val_metrics["f1"]),
                "lr": round(float(scheduler.get_last_lr()[0]), 6),
            }
        )

        if val_iou > best_iou:
            best_iou = val_iou
            best_epoch = epoch
            torch.save(
                {
                    "config": cfg.model_dump(mode="json"),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )

        if epoch == 1 or epoch % 4 == 0 or epoch == cfg.epochs:
            elapsed_now = time.perf_counter() - t_start
            print(
                f"[{cfg.name}] Ep {epoch:02d}/{cfg.epochs} ({elapsed_now:5.1f}s) | "
                f"loss={avg_loss:.4f} | val_iou={val_iou:.4f} | best={best_iou:.4f} (ep {best_epoch})",
                flush=True,
            )

    elapsed_s = round(time.perf_counter() - t_start, 1)
    summary = {
        "name": cfg.name,
        "modality": cfg.modality,
        "encoder_name": cfg.encoder_name,
        "params": model.count_parameters(),
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_water_iou": round(best_iou, 4),
        "elapsed_seconds": elapsed_s,
        "checkpoint": str(ckpt_path),
        "history": history,
    }
    (cfg.checkpoints_dir / f"{cfg.name}_train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    del model, optimizer, scheduler, train_loader, valid_loader, train_ds, valid_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary
