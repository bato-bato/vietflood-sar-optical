"""Synthetic Cloud Occlusion Benchmark for fair Optical vs SAR+Optical evaluation.

Because Sen1Floods11 hand labels mask cloudy pixels as `-1` (invalid), raw evaluation
cannot directly measure how well SAR rescues flood detection under tropical clouds.
This module overlays spatially correlated synthetic clouds (with realistic bright
Sentinel-2 spectral signatures across B02/B03/B04/B08/B11/B12) at controlled coverage
levels (0%, 30%, 60%, 90%) onto optical bands while leaving SAR bands untouched.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

# Physically realistic opaque cloud reflectance profile for [B02, B03, B04, B08, B11, B12]
CLOUD_BAND_MEAN = np.array([0.78, 0.77, 0.76, 0.80, 0.44, 0.34], dtype=np.float32)
CLOUD_BAND_STD = np.array([0.07, 0.07, 0.07, 0.06, 0.06, 0.05], dtype=np.float32)


def generate_synthetic_cloud_mask(
    height: int,
    width: int,
    coverage: float,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a deterministic spatially correlated cloud mask and soft opacity field.

    Returns:
        mask: bool array [H, W] where True indicates occluded cloud pixel.
        alpha: float32 array [H, W] in [0, 1] representing cloud optical thickness.
    """
    if not (0.0 <= coverage <= 1.0):
        raise ValueError(f"coverage must be in [0, 1], got {coverage}")
    if coverage == 0.0:
        return np.zeros((height, width), dtype=bool), np.zeros((height, width), dtype=np.float32)
    if coverage == 1.0:
        return np.ones((height, width), dtype=bool), np.ones((height, width), dtype=np.float32)

    rng = np.random.default_rng(seed)
    # Multi-scale Gaussian-filtered noise mimics cumulus/stratus cloud spatial structure
    base = rng.standard_normal((height, width)).astype(np.float32)
    field = (
        0.55 * gaussian_filter(base, sigma=max(height / 10.0, 4.0))
        + 0.30 * gaussian_filter(rng.standard_normal((height, width)).astype(np.float32), sigma=max(height / 24.0, 2.0))
        + 0.15 * gaussian_filter(rng.standard_normal((height, width)).astype(np.float32), sigma=max(height / 64.0, 1.0))
    )
    field = (field - field.min()) / max(float(field.max() - field.min()), 1e-8)

    threshold = float(np.quantile(field, 1.0 - coverage))
    mask = field >= threshold

    # Soft optical opacity ramps smoothly from cloud edges (0.70) to dense cores (1.0)
    alpha = np.zeros((height, width), dtype=np.float32)
    if np.any(mask):
        denom = max(float(field.max() - threshold), 1e-6)
        core = np.clip((field - threshold) / denom, 0.0, 1.0)
        alpha[mask] = (0.70 + 0.30 * core[mask]).astype(np.float32)
    return mask, alpha


def apply_synthetic_cloud_occlusion(
    s2_6band: np.ndarray,
    coverage: float,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay realistic bright clouds onto a normalized 6-band Sentinel-2 tensor [6, H, W].

    Returns:
        occluded_s2: float32 [6, H, W] clipped to [0, 1]
        cloud_mask: bool [H, W]
    """
    if s2_6band.ndim != 3 or s2_6band.shape[0] != 6:
        raise ValueError(f"Expected s2_6band shape [6, H, W], got {s2_6band.shape}")
    out = s2_6band.astype(np.float32, copy=True)
    _, h, w = out.shape
    mask, alpha = generate_synthetic_cloud_mask(h, w, coverage=coverage, seed=seed)
    if coverage == 0.0:
        return out, mask

    rng = np.random.default_rng(seed + 17)
    texture = gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), sigma=3.0)
    texture = texture / max(float(np.std(texture)), 1e-6)

    cloud_rgb = (
        CLOUD_BAND_MEAN[:, None, None]
        + CLOUD_BAND_STD[:, None, None] * np.clip(texture[None, :, :], -2.0, 2.0) * 0.5
    )
    cloud_rgb = np.clip(cloud_rgb, 0.15, 0.98)

    # Blend surface reflectance with opaque cloud signature inside cloud mask
    alpha_3d = alpha[None, :, :]
    out = (1.0 - alpha_3d) * out + alpha_3d * cloud_rgb
    return np.clip(out, 0.0, 1.0).astype(np.float32), mask
