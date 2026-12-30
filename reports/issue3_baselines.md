# Issue #3 — Rule-Based SAR/Optical Baselines & Synthetic Cloud Occlusion Benchmark

## 1. Validation-Tuned Rule Thresholds (Zero Test/Bolivia Leakage)
- **SAR Calibrated (`VV < -15.0 dB` & `VH < -22.0 dB`):** Valid Water IoU = `0.4874`
- **Optical NDWI (`> -0.05`):** Valid Water IoU = `0.7103`
- **Optical MNDWI (`> 0.15`):** Valid Water IoU = `0.7446`

## 2. Independent OOD Bolivia Split — Water IoU across Cloud Occlusion (`0% -> 90%`)

| Baseline | 0% Cloud | 30% Cloud | 60% Cloud | 90% Cloud | 0% F1 | 90% F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `optical_mndwi` | 0.7026 | 0.3390 | 0.2241 | 0.1709 | 0.8253 | 0.2918 |
| `optical_ndwi` | 0.8157 | 0.4727 | 0.3296 | 0.2297 | 0.8985 | 0.3736 |
| `sar_otsu` | 0.6014 | 0.6014 | 0.6014 | 0.6014 | 0.7511 | 0.7511 |
| `sar_calibrated` | 0.5279 | 0.5279 | 0.5279 | 0.5279 | 0.6910 | 0.6910 |
| `rule_cloud_fusion` | 0.7027 | 0.6546 | 0.6062 | 0.5569 | 0.8254 | 0.7154 |

## 3. Sen1Floods11 Test Split (`n=90`) — Water IoU across Cloud Occlusion (`0% -> 90%`)

| Baseline | 0% Cloud | 30% Cloud | 60% Cloud | 90% Cloud | 0% F1 | 90% F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `optical_mndwi` | 0.7732 | 0.2854 | 0.1816 | 0.1353 | 0.8721 | 0.2384 |
| `optical_ndwi` | 0.7759 | 0.3832 | 0.2537 | 0.1787 | 0.8738 | 0.3033 |
| `sar_otsu` | 0.3503 | 0.3503 | 0.3503 | 0.3503 | 0.5189 | 0.5189 |
| `sar_calibrated` | 0.4788 | 0.4788 | 0.4788 | 0.4788 | 0.6476 | 0.6476 |
| `rule_cloud_fusion` | 0.7732 | 0.6837 | 0.6019 | 0.5093 | 0.8721 | 0.6749 |

![Rule-Based Cloud Occlusion Benchmark](figures/baseline_cloud_occlusion.png)
