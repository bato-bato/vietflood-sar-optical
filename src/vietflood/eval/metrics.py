"""Masked binary segmentation metrics strictly ignoring `-1` invalid/cloud pixels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BinarySegmentationMeter:
    """Global pixel-level confusion matrix accumulator ignoring invalid_label (-1)."""

    invalid_label: int = -1
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    ignored_pixels: int = 0

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        """Accumulate binary predictions (0/1 or bool) against target (0, 1, or -1)."""
        if pred.shape != target.shape:
            raise ValueError(f"Shape mismatch: pred {pred.shape} vs target {target.shape}")
        valid = target != self.invalid_label
        self.ignored_pixels += int(np.sum(~valid))
        if not np.any(valid):
            return
        p = pred[valid].astype(bool)
        t = target[valid] == 1
        self.tp += int(np.sum(p & t))
        self.fp += int(np.sum(p & ~t))
        self.fn += int(np.sum(~p & t))
        self.tn += int(np.sum(~p & ~t))

    def compute(self) -> dict[str, float | int]:
        """Compute Water IoU, F1, Precision, Recall, and Overall Accuracy."""
        eps = 1e-12
        iou_denom = self.tp + self.fp + self.fn
        water_iou = float(self.tp / iou_denom) if iou_denom > 0 else 0.0
        precision = float(self.tp / (self.tp + self.fp + eps)) if (self.tp + self.fp) > 0 else 0.0
        recall = float(self.tp / (self.tp + self.fn + eps)) if (self.tp + self.fn) > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall + eps))
            if (precision + recall) > 0
            else 0.0
        )
        valid_pixels = self.tp + self.fp + self.fn + self.tn
        oa = float((self.tp + self.tn) / valid_pixels) if valid_pixels > 0 else 0.0
        return {
            "water_iou": round(water_iou, 4),
            "f1": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "overall_accuracy": round(oa, 4),
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "valid_pixels": valid_pixels,
            "ignored_pixels": self.ignored_pixels,
        }
