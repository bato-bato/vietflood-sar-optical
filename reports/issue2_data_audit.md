# Issue #2 — Sen1Floods11 Label & Sensor Preprocessing Audit

## 1. Split-Level Pixel Composition (`0` Land / `1` Water / `-1` Invalid & Cloud-Masked)

| Split | Chips | Chips w/ `-1` | Land (0) % | Water (1) % | Invalid/Cloud (-1) % | Water % of Valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 252 | 205 | 78.50% | 8.25% | **13.26%** | 9.51% |
| `valid` | 89 | 70 | 77.40% | 9.59% | **13.01%** | 11.03% |
| `test` | 90 | 74 | 76.09% | 10.88% | **13.04%** | 12.51% |
| `bolivia` | 15 | 14 | 61.37% | 11.57% | **27.07%** | 15.86% |

### Key Audit Finding on Under-Cloud Evaluation
- A substantial fraction of pixels across all splits are masked as `-1` (cloud/no-data/ambiguous hand labels) and **must be excluded** from both loss and evaluation metrics.
- Because cloudy pixels are predominantly excluded from hand-labeled ground truth (`-1`), comparing Optical vs. SAR under clouds cannot rely naively on raw Sen1Floods11 masks. This motivates our **Synthetic Cloud Occlusion Benchmark (Issue #3)** over valid (`0`/`1`) clear-sky pixels.

## 2. Event-Level Breakdown

| Event | Chips | Land % | Water % | Invalid/Cloud (-1) % | Water % of Valid |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Bolivia` | 15 | 61.36% | 11.57% | 27.07% | 15.86% |
| `Ghana` | 53 | 62.02% | 4.16% | 33.83% | 6.28% |
| `India` | 68 | 73.62% | 10.41% | 15.97% | 12.39% |
| `Mekong` | 30 | 68.80% | 21.87% | 9.32% | 24.12% |
| `Nigeria` | 18 | 65.59% | 20.10% | 14.31% | 23.46% |
| `Pakistan` | 28 | 67.76% | 5.49% | 26.75% | 7.50% |
| `Paraguay` | 67 | 87.00% | 7.97% | 5.04% | 8.39% |
| `Somalia` | 26 | 73.73% | 5.13% | 21.13% | 6.51% |
| `Spain` | 30 | 85.34% | 12.93% | 1.74% | 13.15% |
| `Sri-Lanka` | 42 | 79.82% | 10.68% | 9.51% | 11.80% |
| `USA` | 69 | 93.11% | 4.45% | 2.44% | 4.56% |

## 3. Sentinel-1 Backscatter Calibration Profile (GEE IW GRD `sigma0` in dB, 10 m)

| Polarization | Subset | NaN % | p05 (dB) | Median (dB) | Mean ± Std (dB) | p95 (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `VV` | All Valid | 2.148% | -18.86 | -9.81 | -10.44 ± 4.19 | -5.13 |
| `VV` | Water (`1`) | 0.000% | -25.87 | -17.32 | -16.95 ± 5.86 | -7.71 |
| `VV` | Land (`0`) | 0.000% | -15.08 | -9.55 | -9.72 ± 3.16 | -5.05 |
| `VH` | All Valid | 2.148% | -26.93 | -16.34 | -17.31 ± 4.88 | -11.64 |
| `VH` | Water (`1`) | 0.000% | -37.49 | -25.43 | -25.72 ± 6.63 | -15.71 |
| `VH` | Land (`0`) | 0.000% | -22.43 | -16.02 | -16.38 ± 3.47 | -11.57 |

> **Domain Shift Prevention Note:** Sen1Floods11 Sentinel-1 chips are already calibrated in **decibels (dB)** (`sigma0` via Google Earth Engine). Raw `sentinel-1-grd` digital numbers from other catalogs (e.g., uncalibrated Planetary Computer GRD) must NOT be fed directly into models trained here without equivalent radiometric calibration and dB conversion (audited explicitly in Issue #5).

## 4. Sentinel-2 Selected 6-Band Reflectance Summary (Scaled by `/ 10000`)

| Band | Used | NaN % | p05 | Median | Mean ± Std | p95 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `B02` | Yes | 0.000% | 0.0850 | 0.1164 | 0.1380 ± 0.0735 | 0.2619 |
| `B03` | Yes | 0.000% | 0.0767 | 0.1136 | 0.1344 ± 0.0732 | 0.2557 |
| `B04` | Yes | 0.000% | 0.0438 | 0.0933 | 0.1195 ± 0.0861 | 0.2681 |
| `B08` | Yes | 0.000% | 0.0687 | 0.2681 | 0.2578 ± 0.1030 | 0.4015 |
| `B11` | Yes | 0.000% | 0.0259 | 0.1962 | 0.1989 ± 0.0994 | 0.3686 |
| `B12` | Yes | 0.000% | 0.0145 | 0.0963 | 0.1152 ± 0.0769 | 0.2655 |

![Sen1Floods11 Audit Distributions](figures/sen1floods11_audit_distributions.png)
