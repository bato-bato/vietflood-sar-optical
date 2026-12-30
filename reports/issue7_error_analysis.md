# Issue #7 — Vietnam Case-Study Error Analysis (Quang Binh Historic Flood, Oct 2020)

Rather than cherry-picking clean outputs, this audit systematically inspects **4 dominant SAR/Optical failure modes** observed on the real Oct 2020 Le Thuy – Kien Giang flood stack.

## 1. Quantitative Error Taxonomy Summary

| Failure Mode | Measured Extent | Physical Mechanism | Tested / Recommended Mitigation |
| --- | ---: | --- | --- |
| **1. Irrigated Rice-Paddy SAR Ambiguity** | **29.28 km²** (`15.9%` inland) | Shallow standing water in harvested/irrigated rice paddies creates specular dark backscatter even pre-flood. | Same-sensor SAR-consistent pre-flood baseline subtraction isolates genuine flood expansion (`32.54 km²`). |
| **2. Urban / Village Double-Bounce** | **8.58 km²** (`4.7%` inland) | Corner reflections from riverside houses & trees yield bright `VV >= -7 dB`, masking street-level inundation (false negatives). | Flag bright pockets surrounded by floodwater for future InSAR coherence loss or ground-gauge assimilation. |
| **3. Steep-Slope Shadow & SAR Speckle** | **0.667 km²** (`0.156 km²` slope `> 12°`) | Radar shadow on steep slopes and single-pixel speckle mimic dark water surfaces. | Copernicus DEM slope mask (`> 12°`) + 3×3 morphological opening/closing + 20 px minimum component filter. |
| **4. Saturated Typhoon Cloud OOD Collapse** | **Optical FP: `92.50 km²`** · **Raw Fusion FP: `91.16 km²`** | Real thick typhoon clouds saturate all 6 Sentinel-2 bands (`reflectance ≈ 1.0`), out-of-distribution relative to synthetic cloud augmentation (`0.34–0.80`). | **Space-to-Ground Handoff** (`cubesat-onboard-edge-ai`) explicitly routes `cloud >= 40%` scenes to `SAR_PRIORITY_FALLBACK`. |

## 2. Key Architectural Takeaway for Production EO Systems
- Synthetic cloud augmentation gave our Gated Fusion U-Net **`97.2%` retention** on OOD Bolivia synthetic clouds (`Issue #4`), **yet failed catastrophically** (`+91 km²` false flood over dry coastal sand dunes) on **100% saturated real typhoon clouds** in Quang Binh.
- Coupling an explicit onboard/upstream cloud screener (**Space-to-Ground Handoff**) with a dedicated **SAR-only fallback model** prevents silent OOD optical corruption in operational tropical flood monitoring.

![Quang Binh Real-World SAR/Optical Error Analysis Panels](figures/vn_error_analysis_panels.png)
