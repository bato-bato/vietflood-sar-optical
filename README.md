# VietFlood SAR–Optical

[![CI](https://github.com/bato-bato/vietflood-sar-optical/actions/workflows/ci.yml/badge.svg)](https://github.com/bato-bato/vietflood-sar-optical/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Multimodal SAR–Optical Flood Extent Monitoring Pipeline & Geospatial Digital Shadow for Vietnam (Sentinel-1 / Sentinel-2)**

> Ground-segment counterpart to [`cubesat-onboard-edge-ai`](https://github.com/bato-bato/cubesat-onboard-edge-ai). Built to monitor surface **flood inundation extent** under heavy tropical typhoon clouds in Vietnam with rigorous label auditing (`-1` cloud-masked exclusion), Synthetic Cloud Occlusion benchmarking (`0% → 90%`), Sentinel-1 radiometric domain-shift auditing, OpenStreetMap infrastructure impact analysis, and an out-of-the-box interactive Streamlit Digital Shadow dashboard.

---

## Scope, Explicit Non-Goals & Digital Shadow vs. Digital Twin

| Aspect | Specification |
| --- | --- |
| **System Classification** | **Geospatial Digital Shadow** — one-way synchronization from real Sentinel-1/2 Earth Observation feeds into structured GeoParquet/GeoJSON state. |
| **Target Measurement** | Surface **flood inundation extent** ($\text{km}^2$), permanent water vs. newly inundated area decomposition, and intersected OpenStreetMap road & settlement impact. |
| **Explicit Non-Goal — Flood Depth** | **No flood depth estimation from 30 m Copernicus DEM.** Copernicus GLO-30 is a Digital Surface Model (DSM) containing buildings and canopy with vertical error far exceeding flat Vietnamese delta micro-topography. Elevation/slope is used strictly for connected-component East Sea ocean masking and steep-slope (`> 12°`) radar-shadow filtering. |
| **Path to Operational Digital Twin** | Evolving from *Digital Shadow* to *Digital Twin* requires assimilating live rain-gauge and river-stage telemetry into a hydrodynamic forecast model — formalized in [`schemas/hydro_telemetry_assimilation.schema.json`](schemas/hydro_telemetry_assimilation.schema.json). |

---

## Architecture Overview

```mermaid
flowchart LR
    S1["Sentinel-1 SAR<br/>(GEE GRD sigma0 dB /<br/>Planetary Computer RTC)"] --> Align["10 m EPSG:32648 Grid<br/>& Domain Shift Audit"]
    S2["Sentinel-2 Optical<br/>(B02/03/04/08/11/12)"] --> Align
    Handoff["Space-to-Ground Handoff JSON<br/>(from cubesat-onboard-edge-ai)"] --> Router{"Cloud Fallback<br/>Router"}
    Align --> Router
    Router -->|"Clear / Partial Cloud"| Fusion["Gated SAR+Optical<br/>U-Net (ResNet18)"]
    Router -->|"Heavy Cloud / Dropped Optical"| SAROnly["SAR-Priority<br/>U-Net (ResNet18)"]
    Fusion --> Analytics["Same-Sensor Temporal Delta<br/>+ Slope/Ocean Mask<br/>+ OSM Road/Building Overlay"]
    SAROnly --> Analytics
    Analytics --> Shadow["GeoParquet / GeoJSON<br/>& Streamlit Digital Shadow UI"]
    Hydro["Live Rain / River Gauge<br/>Telemetry (Schema Ready)"] -.->|"Assimilation Interface"| Shadow
```

---

## Verified Experimental Results

### 1. Sen1Floods11 Label & Sensor Audit ([Issue #2](reports/issue2_data_audit.md))
Auditing all **446 hand-labeled chips** (`1,338` GeoTIFFs: `train=252`, `valid=89`, `test=90`, independent OOD `bolivia=15`) revealed:
- **13.01%–13.26%** of pixels in `train/valid/test` and **27.07%** of pixels in OOD `Bolivia` are masked `-1` (cloud/invalid) and must be strictly excluded from both loss and evaluation metrics.
- Sentinel-1 chips are GEE IW GRD calibrated in **dB ($\sigma^0$)**: Water median `VV = -17.32 dB` / `VH = -25.43 dB` vs. Land median `VV = -9.55 dB` / `VH = -16.02 dB` (`2.15%` NaN pixels sanitized and masked).

### 2. Synthetic Cloud Occlusion Benchmark (`0% → 90%` Cloud, [Issue #3](reports/issue3_baselines.md) & [Issue #4](reports/issue4_model_benchmarks.md))
Because Sen1Floods11 hand labels exclude cloudy pixels (`-1`), fair under-cloud comparison overlays physically realistic Sentinel-2 cloud signatures (`0%, 30%, 60%, 90%`) onto valid clear-sky optical channels while keeping SAR intact. All models were trained in FP32 on a local `NVIDIA GeForce GTX 1650 (4 GB VRAM)`.

**Independent Out-of-Distribution Bolivia Split (`n = 15`, strict valid pixels, `-1` ignored):**

| Model / Baseline | Params | Latency (512px GPU) | 0% Cloud IoU | 30% Cloud IoU | 60% Cloud IoU | 90% Cloud IoU | 90% F1 | Retention (90%/0%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `optical_ndwi` (Rule Baseline) | — | — | 0.8157 | 0.4727 | 0.3296 | 0.2297 | 0.3736 | 28.2% |
| `sar_otsu` (Rule Baseline) | — | — | 0.6014 | 0.6014 | 0.6014 | 0.6014 | 0.7511 | 100.0% |
| `rule_cloud_fusion` (Rule Baseline) | — | — | 0.7027 | 0.6546 | 0.6062 | 0.5569 | 0.7154 | 79.3% |
| `optical_unet_resnet18` | 14.34M | 20.76 ms | 0.7945 | 0.3211 | 0.2029 | 0.1664 | 0.2853 | **20.9%** |
| `sar_unet_resnet18` | 14.33M | 20.28 ms | 0.7169 | 0.7169 | 0.7169 | 0.7169 | 0.8351 | **100.0%** |
| **`fusion_unet_resnet18` (Gated Fusion)** | **14.35M** | **32.16 ms** | **0.7882** | **0.7777** | **0.7743** | **0.7663** | **0.8677** | **97.2%** |

On the **Sen1Floods11 Test Split (`n = 90`)**, `fusion_unet_resnet18` achieves **`0.8144 → 0.7642` Water IoU (`93.8%` retention, `0.8663` F1 at 90% cloud)** while `optical_unet_resnet18` drops from `0.8357 → 0.1322` (`15.8%` retention).

![Cloud Occlusion Robustness Curve](reports/figures/cloud_occlusion_robustness.png)

---

### 3. Real Vietnam Case Study — Quang Binh Historic Flood, Oct 2020 ([Issue #5](reports/issue5_domain_shift_audit.md), [Issue #6](reports/issue6_vietnam_analytics.md), [Issue #7](reports/issue7_error_analysis.md))
- **AOI:** Le Thuy – Kien Giang floodplain (`1503×1454` at 10 m, `EPSG:32648`, **`183.88 km²`** inland terrain after excluding `34.66 km²` / `15.9%` of connected East Sea ocean).
- **SAR Domain Shift Audit (`Planetary Computer RTC γ⁰ dB` vs. `Sen1Floods11 GEE GRD σ⁰ dB`):**
  - Unmasked coastal bounding boxes appear shifted by `-4.46 dB` due to `41.8%` of pixels lying at `DEM <= 1 m` (East Sea coastal ocean plus low-lying deltaic lowlands). Once masked to elevated inland terrain (`DEM > 1 m`), pre-flood VV aligns within **`-1.16 dB`** (`KS = 0.1605`) and peak-flood Oct 18 aligns within **`-0.06 dB`** (`p05` plunges from `-18.34 dB → -20.24 dB`).
- **Multi-Temporal Flood Extent & OSM Infrastructure Impact (Same-Sensor SAR-Consistent Baseline):**
  - **Pre-flood SAR Baseline (`2020-09-24`):** `59.61 km²` (vs. clear-sky Fusion `30.62 km²` → explicitly isolates **`29.28 km²`** of smooth irrigated rice-paddy radar ambiguity).
  - **Peak Flood (`2020-10-18`, 100% Optical Typhoon Cloud):** **`90.32 km²`** total inland water (**`32.54 km²`** newly inundated extent; `20.52 km²` receded by `2020-11-23`).
  - **Impacted OpenStreetMap Roads:** **`129.48 km` (`16.0%` of `811.21 km` mapped)** inundated at peak — including **`8.36 km`** major arterials (National Highway 1A), **`12.44 km`** secondary/tertiary, and **`108.67 km`** rural roads.

![Quang Binh Multi-Temporal Flood Map](reports/figures/vn_temporal_flood_map.png)

### 4. Critical Real-World Discovery — Why Explicit Space-to-Ground Fallback Matters ([Issue #7](reports/issue7_error_analysis.md))
Even though our **Gated Fusion U-Net** achieved `97.2%` retention under *synthetic* clouds on Bolivia, **100% saturated real typhoon clouds** over Quang Binh on `2020-10-17/18` (`reflectance ≈ 1.0` across all 6 bands) caused both `Optical-only` (`92.5 km²` FP) and raw `Fusion` (`91.2 km²` FP) to hallucinate flooding over dry coastal dunes. Coupling upstream onboard cloud screening (**Space-to-Ground Handoff**) with explicit **`SAR_PRIORITY_FALLBACK`** cleanly eliminated this out-of-distribution optical failure mode.

![Quang Binh Real-World SAR/Optical Error Analysis Panels](reports/figures/vn_error_analysis_panels.png)

---

## Quickstart

### Launch the Interactive Geospatial Digital Shadow Dashboard (Out-of-the-Box)
All lightweight summary outputs (`outputs/vietnam_case/*.geojson`, `*.parquet`, `reports/*.json`, `reports/figures/*.png`) are packaged in the repository — no raw raster download is needed to inspect the dashboard:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv -r requirements-dashboard.txt
uv run streamlit run app/dashboard.py
```

*(Uses `requirements-dashboard.txt` — no PyTorch or GDAL required! Ready for one-click deployment on **Streamlit Community Cloud** by pointing the app entry point to `app/dashboard.py` with `requirements-dashboard.txt`. On Windows PowerShell without `uv run`, invoke `.venv/Scripts/streamlit run app/dashboard.py`; on Linux/macOS, `.venv/bin/streamlit run app/dashboard.py`.)*

### Reproduce Full Training, Evaluation & Vietnam Pipeline
```bash
# Install PyTorch CUDA (adjust cu126 or cpu index as needed for your hardware)
uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv -e ".[dev,dashboard]"

# 1. Download & audit Sen1Floods11 (446 chips, public GCS — no auth needed)
uv run python scripts/download_sen1floods11.py
uv run python scripts/audit_sen1floods11.py

# 2. Rule-based baselines + 0%-90% Synthetic Cloud Occlusion
uv run python scripts/eval_baselines.py

# 3. Train Optical, SAR, and Gated Fusion U-Nets + benchmark
uv run python scripts/train_all_models.py
uv run python scripts/eval_models.py

# 4. Ingest Oct 2020 Quang Binh Sentinel-1/2 + Domain Shift Audit + OSM Impact + Error Analysis
uv run python scripts/run_vietnam_ingestion.py
uv run python scripts/run_vietnam_analytics.py
uv run python scripts/run_error_analysis.py

# 5. Run full test & lint suite
uv run ruff check .
uv run pytest -v
```
