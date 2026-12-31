# Issue #5 — Vietnam EO Ingestion & Sentinel-1 Domain Shift Audit

## 1. Vietnam Case Study Acquisitions (Quang Binh Historic Flood — Oct 2020)

| Period | S1 RTC Date (`ascending`) | S2 L2A Date | STAC Cloud % | AOI Bright Cloud % | Ground Inference Mode (Handoff) |
| --- | --- | --- | ---: | ---: | --- |
| `pre_flood` | `2020-09-24` | `2020-09-02` | 25.3% | **4.1%** | `SAR_OPTICAL_FUSION` |
| `peak_flood` | `2020-10-18` | `2020-10-17` | 71.1% | **100.0%** | `SAR_PRIORITY_FALLBACK` |
| `post_flood` | `2020-11-23` | `2020-11-21` | 72.4% | **99.8%** | `SAR_PRIORITY_FALLBACK` |

> During the **October 18, 2020 flood peak**, Sentinel-2 optical imagery over the Le Thuy – Kien Giang AOI is **100% obscured by typhoon clouds**, triggering automatic **SAR-Priority Fallback** via the Space-to-Ground Handoff contract.

## 2. Inland Radiometric Domain Shift (`DEM > 1 m`, `58.2%` of AOI — Coastal Ocean Excluded)

| Reference | Period | Pol | Ref Median (dB) | VN Inland Median (dB) | Shift (dB) | VN p05 (dB) | KS Stat | Wasserstein (dB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sen1Floods11 All | `pre_flood` | `VV` | -9.83 | -10.99 | -1.16 | -18.34 | 0.1605 | 1.08 |
| Sen1Floods11 All | `pre_flood` | `VH` | -16.35 | -16.63 | -0.28 | -23.82 | 0.0541 | 0.74 |
| Sen1Floods11 All | `peak_flood` | `VV` | -9.83 | -9.89 | -0.06 | -20.24 | 0.1410 | 1.35 |
| Sen1Floods11 All | `peak_flood` | `VH` | -16.35 | -15.55 | +0.80 | -26.85 | 0.1343 | 1.55 |
| Sen1Floods11 All | `post_flood` | `VV` | -9.83 | -10.88 | -1.05 | -18.46 | 0.1349 | 0.89 |
| Sen1Floods11 All | `post_flood` | `VH` | -16.35 | -16.96 | -0.61 | -24.84 | 0.0767 | 0.76 |
| Sen1Floods11 Mekong | `pre_flood` | `VV` | -9.19 | -10.99 | -1.80 | -18.34 | 0.1832 | 1.81 |
| Sen1Floods11 Mekong | `pre_flood` | `VH` | -15.59 | -16.63 | -1.04 | -23.82 | 0.1509 | 2.13 |
| Sen1Floods11 Mekong | `peak_flood` | `VV` | -9.19 | -9.89 | -0.70 | -20.24 | 0.0894 | 1.25 |
| Sen1Floods11 Mekong | `peak_flood` | `VH` | -15.59 | -15.55 | +0.04 | -26.85 | 0.1071 | 1.55 |
| Sen1Floods11 Mekong | `post_flood` | `VV` | -9.19 | -10.88 | -1.69 | -18.46 | 0.1832 | 1.79 |
| Sen1Floods11 Mekong | `post_flood` | `VH` | -15.59 | -16.96 | -1.37 | -24.84 | 0.1389 | 2.15 |

### Engineering Interpretation & Coastal Confounder Audit
- **Coastal ocean & low-elevation confounder:** `41.8%` of the raw bounding box has `DEM <= 1 m` (East Sea coastal ocean plus low-lying deltaic lowlands), which pulls the unmasked scene-wide VV median down to `-14.29 dB` (an apparent `-4.46 dB` shift). Once masked to elevated inland terrain (`DEM > 1 m`), pre-flood VV median is `-10.99 dB` (only `-1.16 dB` from `Sen1Floods11` All, and VH shift is `< 0.5 dB`). This demonstrates why naive scene-wide histogram matching on coastal AOIs must always mask open sea first.
- **Physical flood signal in lower tail:** Between `pre_flood` (`2020-09-24`) and `peak_flood` (`2020-10-18`), inland `p05` backscatter drops sharply on both `VV` and `VH` due to widespread specular reflection from floodwater over the Kien Giang floodplain, before recovering in `post_flood` (`2020-11-23`).
- **GEE 1:1 path:** When GEE authentication is configured (`src/vietflood/ingestion/gee_client.py`), `COPERNICUS/S1_GRD` reproduces the exact `sigma0` dB pipeline of `Sen1Floods11`.

![Sentinel-1 Domain Shift Audit](figures/domain_shift_s1_audit.png)
