# Issue #6 — Multi-Temporal Inundation Analytics & OSM Infrastructure Impact (Quang Binh, Oct 2020)

- **AOI:** `quang_binh_oct2020_flood` (`183.88 km²` inland terrain; `34.66 km²` connected East Sea ocean excluded).
- **Explicit Non-goal:** Reports **surface inundation extent ($\text{km}^2$)** only — no flood depth is estimated from 30 m Copernicus DSM.

## 1. Multi-Temporal Inundation Extent Decomposition (Same-Sensor SAR-Consistent Baseline)

| Layer | Date / Window | Method | Area (km²) | % of Inland AOI |
| --- | --- | --- | ---: | ---: |
| Clear-Sky Pre-Flood Open Water (`Fusion` reference) | `2020-09-02 / 09-24` | `sar_optical_fusion` | 30.62 | 16.65% |
| Pre-Flood SAR Baseline (incl. wet rice paddies) | `2020-09-24` | `sar_consistent` | 59.61 | 32.42% |
| Peak Total Inland Water (`peak_flood`) | `2020-10-18` | `sar_priority_fallback` | 90.32 | 49.12% |
| **Peak Newly Flooded Extent (`peak_SAR - pre_SAR`)** | **`2020-10-18`** | **`sar_consistent_delta`** | **32.54** | **17.70%** |
| Post-Flood Residual Extent (`post_SAR - pre_SAR`) | `2020-11-23` | `sar_consistent_delta` | 12.49 | 6.80% |
| Receded Area (`peak_new - post`) | `Oct 18 -> Nov 23` | `sar_consistent_delta` | 20.52 | 11.16% |

> **Cross-Modality Bias Guard:** Comparing `pre_flood` Fusion (`30.62 km²`) directly against `peak_flood` SAR (`90.32 km²`) would inflate new flood extent to `59.95 km²` because `29.28 km²` of smooth irrigated rice paddies already exhibit low SAR backscatter pre-flood. Using a **same-sensor SAR-consistent pre-flood baseline** isolates genuine flood expansion (`32.54 km²`).

## 2. Real-World Typhoon Cloud Comparison (`2020-10-18` Peak Flood, 100% Optical Cloud)
- `Optical-only U-Net`: **182.83 km²** (catastrophic false positive under 100% saturated typhoon clouds)
- `SAR+Optical Gated Fusion U-Net` (fed 100% real typhoon clouds directly): **181.49 km²** (real saturated typhoon clouds exceed synthetic training cloud brightness -> confirms why explicit onboard cloud screening + SAR fallback routing is essential in production!)
- `SAR-Priority Fallback U-Net` (routed via Space-to-Ground Handoff JSON): **90.32 km²** (cleanly delineates the Kien Giang flood basin)

## 3. OpenStreetMap (OSM) Infrastructure Intersected by Peak New Flood Extent

| Metric | Value |
| --- | ---: |
| Total OSM Road Network in AOI | 811.21 km |
| **Inundated Roads (Peak New Flood)** | **129.48 km (16.0%)** |
| Total OSM Buildings Mapped in AOI | 45 |
| Impacted OSM Buildings | 4 |
| Impacted OSM Residential Zones | 2 / 2 |

### Impacted Roads by Functional Class
- `local_rural`: **108.67 km**
- `major_arterial`: **8.36 km**
- `secondary_tertiary`: **12.44 km**

![Quang Binh Multi-Temporal Flood Map](figures/vn_temporal_flood_map.png)
