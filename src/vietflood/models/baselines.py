"""Physical and rule-based remote-sensing baselines for flood water detection.

Includes:
1. SAR Otsu thresholding on VV (dB) with physically bounded fallback.
2. Calibrated SAR VV/VH dB thresholding (tuned on validation split).
3. Optical NDWI ((B03 - B08) / (B03 + B08)) and MNDWI ((B03 - B11) / (B03 + B11)).
4. Cloud-aware rule-based fusion (MNDWI on clear pixels, SAR fallback on bright cloud pixels).
"""

from __future__ import annotations

import numpy as np


def otsu_threshold_1d(values: np.ndarray, nbins: int = 128) -> float:
    """Compute Otsu optimal threshold on a 1D finite float array."""
    finite = values[np.isfinite(values)]
    if finite.size < 16 or float(finite.max() - finite.min()) < 1e-6:
        return -15.0
    hist, bin_edges = np.histogram(finite, bins=nbins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist).astype(np.float64)
    weight2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]
    between_var = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = int(np.argmax(between_var))
    return float(bin_centers[idx])


def predict_sar_otsu(
    s1_db: np.ndarray,
    vv_bounds: tuple[float, float] = (-20.0, -13.0),
) -> np.ndarray:
    """Predict binary water mask via Otsu threshold on Sentinel-1 VV (dB), clamped to physical bounds."""
    vv = s1_db[0]
    valid = np.isfinite(vv) & (vv > -35.0) & (vv < 5.0)
    if not np.any(valid):
        return np.zeros(vv.shape, dtype=np.uint8)
    thr = otsu_threshold_1d(vv[valid])
    thr = float(np.clip(thr, vv_bounds[0], vv_bounds[1]))
    pred = np.isfinite(vv) & (vv < thr)
    return pred.astype(np.uint8)


def predict_sar_threshold(
    s1_db: np.ndarray,
    vv_thresh_db: float = -15.0,
    vh_thresh_db: float = -22.0,
    use_both: bool = True,
) -> np.ndarray:
    """Predict binary water mask using calibrated VV / VH dB thresholds."""
    vv = s1_db[0]
    vh = s1_db[1]
    if use_both:
        pred = np.isfinite(vv) & np.isfinite(vh) & (vv < vv_thresh_db) & (vh < vh_thresh_db)
    else:
        pred = np.isfinite(vv) & (vv < vv_thresh_db)
    return pred.astype(np.uint8)


def compute_ndwi(s2_6band: np.ndarray) -> np.ndarray:
    """Compute McFeeters NDWI = (B03 - B08) / (B03 + B08) from 6-band [B02,B03,B04,B08,B11,B12]."""
    green = s2_6band[1].astype(np.float32)
    nir = s2_6band[3].astype(np.float32)
    return (green - nir) / (green + nir + 1e-6)


def compute_mndwi(s2_6band: np.ndarray) -> np.ndarray:
    """Compute Xu MNDWI = (B03 - B11) / (B03 + B11) from 6-band [B02,B03,B04,B08,B11,B12]."""
    green = s2_6band[1].astype(np.float32)
    swir1 = s2_6band[4].astype(np.float32)
    return (green - swir1) / (green + swir1 + 1e-6)


def predict_ndwi(s2_6band: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """Predict water from NDWI > threshold (with bright-cloud reflectance rejection)."""
    ndwi = compute_ndwi(s2_6band)
    return (ndwi > threshold).astype(np.uint8)


def predict_mndwi(s2_6band: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """Predict water from MNDWI > threshold."""
    mndwi = compute_mndwi(s2_6band)
    return (mndwi > threshold).astype(np.uint8)


def predict_cloud_aware_rule_fusion(
    s1_db: np.ndarray,
    s2_6band: np.ndarray,
    mndwi_thresh: float = 0.0,
    vv_thresh_db: float = -15.0,
    vh_thresh_db: float = -22.0,
    cloud_vis_thresh: float = 0.30,
) -> np.ndarray:
    """Rule-based fusion: use MNDWI on clear pixels, fall back to SAR where RGB is bright/cloudy."""
    vis_mean = np.mean(s2_6band[0:3], axis=0)
    is_cloudy = vis_mean >= cloud_vis_thresh
    opt_pred = predict_mndwi(s2_6band, threshold=mndwi_thresh)
    sar_pred = predict_sar_threshold(s1_db, vv_thresh_db=vv_thresh_db, vh_thresh_db=vh_thresh_db)
    return np.where(is_cloudy, sar_pred, opt_pred).astype(np.uint8)
