# VietFlood SAR–Optical

**Multimodal SAR–Optical Flood Extent Monitoring Pipeline & Geospatial Digital Shadow for Vietnam (Sentinel-1 / Sentinel-2)**

> Ground-segment counterpart to [`cubesat-onboard-edge-ai`](https://github.com/bato-bato/cubesat-onboard-edge-ai). Built to monitor surface flood **inundation extent** across cloudy tropical conditions in Vietnam with rigorous remote-sensing validation, SAR preprocessing domain-shift auditing, and OpenStreetMap infrastructure impact analysis.

---

## Scope & Explicit Non-Goals

| Aspect | Specification |
| --- | --- |
| **System Classification** | **Geospatial Digital Shadow** (one-way synchronization from real Sentinel-1/2 Earth Observation feeds into structured geospatial state). |
| **Target Measurement** | Surface **flood inundation extent** ($\text{km}^2$), permanent water vs. newly flooded area separation, and affected road/settlement overlay. |
| **Explicit Non-Goal — Flood Depth** | **No flood depth estimation from 30 m Copernicus DEM.** Copernicus GLO-30 is a Digital Surface Model (DSM) that includes canopy and building heights and has vertical error far exceeding flat Vietnamese delta micro-topography. Elevation/slope is used strictly for terrain context and radar-shadow flagging. |
| **Path to True Digital Twin** | Upgrading from *Digital Shadow* to *Operational Digital Twin* requires ingesting live ground telemetry (rain gauges, river stage/discharge) to assimilate and calibrate a hydrodynamic forecast model — formalized in [`schemas/hydro_telemetry_assimilation.schema.json`](schemas/hydro_telemetry_assimilation.schema.json). |

---

## Architecture Overview

```mermaid
flowchart LR
    S1["Sentinel-1 SAR<br/>(GEE GRD sigma0 dB /<br/>Planetary Computer RTC)"] --> Align["10 m Grid Alignment &<br/>Domain Shift Audit"]
    S2["Sentinel-2 Optical<br/>(6-band B02/03/04/08/11/12)"] --> Align
    Handoff["Space-to-Ground Handoff JSON<br/>(from cubesat-onboard-edge-ai)"] --> Router{"Cloud Fallback<br/>Router"}
    Align --> Router
    Router -->|"Clear / Partial Cloud"| Fusion["Multimodal SAR+Optical<br/>U-Net"]
    Router -->|"Heavy Cloud / Dropped Optical"| SAROnly["SAR-Priority<br/>U-Net"]
    Fusion --> Analytics["Temporal Change Mask<br/>(Permanent vs New Flood)<br/>+ OSM Road/Building Overlay"]
    SAROnly --> Analytics
    Analytics --> Shadow["GeoParquet / GeoJSON<br/>& Streamlit Digital Shadow UI"]
    Hydro["Future Live Rain/River<br/>Telemetry (Schema Ready)"] -.->|"Assimilation Interface"| Shadow
```

---

## Repository Structure

```text
vietflood-sar-optical/
├── app/                     # Streamlit Geospatial Digital Shadow dashboard (Phase 4)
├── configs/                 # Reproducible YAML experiment & AOI configs
├── schemas/                 # Versioned JSON Schemas (Hydro Telemetry & Space-to-Ground Handoff)
├── scripts/                 # CLI entrypoints for download, audit, training, eval & Vietnam analytics
├── src/vietflood/
│   ├── schemas/             # Pydantic v2 telemetry & handoff contracts
│   ├── data/                # Sen1Floods11 downloader, dataset loader & label audit
│   ├── models/              # Rule-based baselines + Optical / SAR / Fusion U-Net models
│   ├── eval/                # Masked metrics (-1 ignored) & Synthetic Cloud Occlusion benchmark
│   ├── training/            # AMP training loop & checkpoint management
│   ├── ingestion/           # GEE S1 GRD, Planetary Computer RTC, Domain Shift Audit & Handoff
│   └── analytics/           # Multi-temporal flood analytics, OSM impact & error analysis
├── reports/                 # Verified Markdown/JSON benchmark reports & generated figures
├── outputs/vietnam_case/    # Lightweight GeoParquet/GeoJSON results for out-of-the-box dashboard
└── tests/                   # Pytest suite
```

---

## Roadmap (Issues `#1 → #8`)

- **Phase 1 (Foundation):** `#1` Scaffold & Schemas · `#2` `Sen1Floods11` label (`0/1/-1`) & SAR calibration audit
- **Phase 2 (Modeling):** `#3` Otsu/NDWI baselines & Synthetic Cloud Occlusion (`0%→90%`) · `#4` Optical vs. SAR vs. Fusion training & Bolivia OOD evaluation
- **Phase 3 (Pipeline):** `#5` Vietnam Sentinel-1/2 ingestion & `GRD σ⁰` vs. `RTC γ⁰` Domain Shift Audit · `#6` Multi-temporal inundation & OSM impact overlay
- **Phase 4 (Evaluation & UI):** `#7` Vietnam SAR/EO Error Analysis · `#8` Streamlit Digital Shadow Dashboard & Final Report

---

## Quickstart

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe -e ".[dev,dashboard]"
.venv/Scripts/pytest
```
