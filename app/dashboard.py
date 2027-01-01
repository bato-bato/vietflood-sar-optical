"""Interactive Geospatial Digital Shadow Dashboard for VietFlood SAR-Optical.

Runs out-of-the-box from packaged lightweight GeoJSON/GeoParquet/JSON/PNG artifacts
under `outputs/vietnam_case/`, `reports/`, and `schemas/` without requiring raw rasters.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vietflood.schemas import (  # noqa: E402
    SpaceToGroundHandoff,
    load_assimilation_payload,
    summarize_assimilation_bundle,
)

OUT_DIR = ROOT / "outputs" / "vietnam_case"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
SCHEMAS_DIR = ROOT / "schemas"


@st.cache_data(show_spinner=False)
def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_flood_map(
    show_perm: bool,
    show_peak_new: bool,
    show_post_res: bool,
    show_roads: bool,
) -> folium.Map:
    m = folium.Map(location=[17.255, 106.795], zoom_start=12, tiles="OpenStreetMap")
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Esri Satellite",
        overlay=False,
        control=True,
    ).add_to(m)

    if show_perm and (OUT_DIR / "permanent_water.geojson").exists():
        folium.GeoJson(
            load_json(OUT_DIR / "permanent_water.geojson"),
            name="Pre-Flood SAR Water / Wet Paddies (2020-09-24)",
            style_function=lambda _: {
                "fillColor": "#1f77b4",
                "color": "#1f77b4",
                "weight": 0.6,
                "fillOpacity": 0.40,
            },
        ).add_to(m)

    if show_peak_new and (OUT_DIR / "flood_extent_peak_new.geojson").exists():
        folium.GeoJson(
            load_json(OUT_DIR / "flood_extent_peak_new.geojson"),
            name="Peak Newly Flooded Extent (2020-10-18)",
            style_function=lambda _: {
                "fillColor": "#e63946",
                "color": "#b5172a",
                "weight": 0.8,
                "fillOpacity": 0.58,
            },
        ).add_to(m)

    if show_post_res and (OUT_DIR / "flood_extent_post_residual.geojson").exists():
        folium.GeoJson(
            load_json(OUT_DIR / "flood_extent_post_residual.geojson"),
            name="Post-Flood Residual Extent (2020-11-23)",
            style_function=lambda _: {
                "fillColor": "#f4a261",
                "color": "#e76f51",
                "weight": 0.6,
                "fillOpacity": 0.45,
            },
        ).add_to(m)

    if show_roads and (OUT_DIR / "osm_impacted_roads.geojson").exists():
        folium.GeoJson(
            load_json(OUT_DIR / "osm_impacted_roads.geojson"),
            name="Inundated OSM Roads (Peak New Flood)",
            style_function=lambda feat: {
                "color": "#ffbe0b" if feat["properties"].get("road_group") == "major_arterial" else "#111111",
                "weight": 3.0 if feat["properties"].get("road_group") == "major_arterial" else 1.4,
                "opacity": 0.85,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["name", "highway", "road_group", "flooded_km"],
                aliases=["Road:", "OSM Class:", "Group:", "Flooded km:"],
            ),
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def main() -> None:
    st.set_page_config(
        page_title="VietFlood SAR-Optical | Geospatial Digital Shadow",
        layout="wide",
    )

    vn_summary = load_json(OUT_DIR / "vietnam_analytics_summary.json")
    handoff_raw = load_json(OUT_DIR / "space_to_ground_handoff.json")
    dl_bench = load_json(REPORTS_DIR / "issue4_model_benchmarks.json")
    base_bench = load_json(REPORTS_DIR / "issue3_baselines.json")
    ds_audit = load_json(REPORTS_DIR / "issue5_domain_shift_audit.json")
    err_report = load_json(REPORTS_DIR / "issue7_error_analysis.json")

    st.title("VietFlood SAR–Optical — Geospatial Digital Shadow")
    st.caption(
        "Multimodal Sentinel-1/2 Flood Extent Monitoring & Space-to-Ground Cloud Fallback "
        "| Case Study: Quang Binh Historic Flood (Le Thuy – Kien Giang, Oct 2020)"
    )

    with st.sidebar:
        st.header("Digital Shadow Controls")
        st.info(
            "**System Classification:** Geospatial Digital Shadow (one-way EO sync). "
            "**Explicit Non-goal:** Surface inundation extent (km²) only — NO flood depth "
            "estimated from 30 m Copernicus DSM."
        )
        st.subheader("Map Layers (Quang Binh AOI)")
        show_perm = st.checkbox("Pre-Flood SAR Water / Paddies (Sep 24)", value=True)
        show_peak_new = st.checkbox("Peak Newly Flooded Extent (Oct 18)", value=True)
        show_post_res = st.checkbox("Post-Flood Residual (Nov 23)", value=False)
        impacted_km = vn_summary["osm_impact"]["impacted_roads_km"]
        show_roads = st.checkbox(f"Inundated OSM Roads ({impacted_km:.1f} km)", value=True)

        st.divider()
        st.subheader("Space-to-Ground Handoff Policy")
        cloud_thr = st.slider(
            "Optical Cloud Fallback Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.40,
            step=0.05,
            help="When onboard CubeSat cloud fraction >= threshold (or optical frame discarded), ground routes to SAR_PRIORITY_FALLBACK.",
        )
        for period, pkt_dict in handoff_raw.items():
            pkt = SpaceToGroundHandoff.model_validate(pkt_dict)
            mode = pkt.recommend_ground_mode(cloud_threshold=cloud_thr)
            st.markdown(
                f"- `{period}`: cloud=`{pkt.predicted_cloud_fraction*100:.1f}%` "
                f"→ **`{mode}`**"
            )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Quang Binh Digital Shadow",
            "2. Cloud Occlusion Benchmark (0-90%)",
            "3. Domain Shift & Error Analysis",
            "4. Digital Twin Roadmap & Schemas",
        ]
    )

    # ---------------- TAB 1: QUANG BINH DIGITAL SHADOW ----------------
    with tab1:
        areas = vn_summary["areas_km2"]
        osm = vn_summary["osm_impact"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Inland AOI Area", f"{vn_summary['inland_area_km2']:.2f} km²")
        c2.metric("Peak Total Water (Oct 18)", f"{areas['peak_total_water_km2']:.2f} km²")
        c3.metric("Peak New Flood (SAR Delta)", f"{areas['peak_new_flood_km2']:.2f} km²")
        c4.metric("Inundated OSM Roads", f"{osm['impacted_roads_km']:.1f} km", f"{osm['impacted_roads_pct']:.1f}% of AOI")
        c5.metric("Major Arterials (QL1A)", f"{osm['impacted_roads_by_group_km'].get('major_arterial', 0.0):.2f} km")

        left, right = st.columns([1.45, 1.0])
        with left:
            st.subheader("Interactive Flood Extent & Impacted OSM Road Map")
            fmap = build_flood_map(show_perm, show_peak_new, show_post_res, show_roads)
            st_folium(fmap, height=520, use_container_width=True, returned_objects=[])

        with right:
            st.subheader("Multi-Temporal Inundation Trajectory")
            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Bar(
                    x=["Pre-Flood\n(2020-09-24)", "Peak Flood\n(2020-10-18)", "Post-Flood\n(2020-11-23)"],
                    y=[
                        areas["permanent_water_km2"],
                        areas["peak_total_water_km2"],
                        areas["post_total_water_km2"],
                    ],
                    marker_color=["#1f77b4", "#e63946", "#f4a261"],
                    text=[
                        f"{areas['permanent_water_km2']:.1f} km²",
                        f"{areas['peak_total_water_km2']:.1f} km²",
                        f"{areas['post_total_water_km2']:.1f} km²",
                    ],
                    textposition="outside",
                    name="Total Inland Water",
                )
            )
            fig_ts.update_layout(
                yaxis_title="Inundated Inland Area (km²)",
                height=265,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_ts, width="stretch")

            st.subheader("Impacted OSM Roads by Class (Peak New Flood)")
            by_grp = osm["impacted_roads_by_group_km"]
            df_roads = pd.DataFrame(
                [{"Road Group": k, "Flooded Length (km)": v} for k, v in sorted(by_grp.items())]
            )
            st.dataframe(df_roads, width="stretch", hide_index=True)

            st.warning(
                f"**Cross-Modality Bias Guard:** Pre-flood clear-sky Fusion maps "
                f"`{vn_summary['cross_sensor_areas_km2']['permanent_water_km2']:.2f} km²` open water vs. "
                f"SAR-only `{areas['permanent_water_km2']:.2f} km²` (`{vn_summary['pre_flood_sar_vs_fusion_discrepancy_km2']:.2f} km²` "
                "irrigated rice-paddy radar ambiguity). Peak new flood delta uses the unbiased same-sensor SAR baseline."
            )

        st.subheader("Multi-Sensor Temporal Comparison (Sentinel-2 Optical vs Sentinel-1 SAR)")
        if (FIG_DIR / "vn_temporal_flood_map.png").exists():
            st.image(str(FIG_DIR / "vn_temporal_flood_map.png"), width="stretch")

    # ---------------- TAB 2: CLOUD OCCLUSION BENCHMARK ----------------
    with tab2:
        st.subheader("Synthetic Cloud Occlusion Robustness Benchmark (0% → 90%)")
        split_choice = st.radio(
            "Evaluation Split",
            options=["bolivia", "test"],
            format_func=lambda s: "Independent OOD Bolivia (n=15)" if s == "bolivia" else "Sen1Floods11 Test Split (n=90)",
            horizontal=True,
        )

        cov_labels = ["0%", "30%", "60%", "90%"]
        cov_nums = [0, 30, 60, 90]
        fig_occ = go.Figure()

        for key, label, color in (
            ("fusion_unet_resnet18", "SAR+Optical Gated Fusion U-Net", "#2ca02c"),
            ("sar_unet_resnet18", "SAR-only U-Net", "#1f77b4"),
            ("optical_unet_resnet18", "Optical-only U-Net", "#e63946"),
        ):
            vals = [dl_bench["splits"][split_choice][key][c]["water_iou"] for c in cov_labels]
            fig_occ.add_trace(
                go.Scatter(
                    x=cov_nums,
                    y=vals,
                    mode="lines+markers",
                    name=label,
                    line=dict(color=color, width=3),
                    marker=dict(size=8),
                )
            )

        for key, label, color in (
            ("optical_ndwi", "Baseline: Optical NDWI", "#ff9f1c"),
            ("sar_otsu", "Baseline: SAR Otsu", "#6c757d"),
            ("rule_cloud_fusion", "Baseline: Rule Cloud Fusion", "#9b5de5"),
        ):
            vals = [base_bench["splits"][split_choice][key][c]["water_iou"] for c in cov_labels]
            fig_occ.add_trace(
                go.Scatter(
                    x=cov_nums,
                    y=vals,
                    mode="lines+markers",
                    name=label,
                    line=dict(color=color, width=2, dash="dash"),
                )
            )

        fig_occ.update_layout(
            xaxis_title="Synthetic Optical Cloud Occlusion (%)",
            yaxis_title="Water IoU (Strict Valid Pixels, -1 Ignored)",
            yaxis_range=[0.0, 0.95],
            height=430,
        )
        st.plotly_chart(fig_occ, width="stretch")

        rows = []
        for name in ("fusion_unet_resnet18", "sar_unet_resnet18", "optical_unet_resnet18"):
            m = dl_bench["splits"][split_choice][name]
            meta = dl_bench["models"][name]
            iou0, iou90 = m["0%"]["water_iou"], m["90%"]["water_iou"]
            rows.append(
                {
                    "Model": name,
                    "Params (M)": round(meta["params"] / 1e6, 2),
                    "Latency 512px (ms)": meta["latency_ms_512"],
                    "0% Cloud IoU": iou0,
                    "30% Cloud IoU": m["30%"]["water_iou"],
                    "60% Cloud IoU": m["60%"]["water_iou"],
                    "90% Cloud IoU": iou90,
                    "90% F1": m["90%"]["f1"],
                    "Retention (90%/0%)": f"{100.0 * iou90 / max(iou0, 1e-6):.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        if (FIG_DIR / "bolivia_predictions.png").exists():
            st.subheader("OOD Bolivia Visual Comparison (0% vs 90% Cloud Occlusion)")
            st.image(str(FIG_DIR / "bolivia_predictions.png"), width="stretch")

    # ---------------- TAB 3: DOMAIN SHIFT & ERROR ANALYSIS ----------------
    with tab3:
        st.subheader("Sentinel-1 Radiometric Domain Shift Audit (Inland DEM > 1 m)")
        ds_rows = []
        for period in ("pre_flood", "peak_flood", "post_flood"):
            for pol in ("VV", "VH"):
                st_in = ds_audit["vs_sen1floods11_all_inland"][period][pol]
                ds_rows.append(
                    {
                        "Period": period,
                        "Pol": pol,
                        "Sen1Floods11 Median (dB)": st_in["ref_median_db"],
                        "Vietnam Inland Median (dB)": st_in["target_median_db"],
                        "Median Shift (dB)": st_in["median_shift_db"],
                        "VN p05 (dB)": st_in["target_p05_db"],
                        "KS Stat": st_in["ks_statistic"],
                        "Wasserstein (dB)": st_in["wasserstein_db"],
                    }
                )
        st.dataframe(pd.DataFrame(ds_rows), width="stretch", hide_index=True)
        if (FIG_DIR / "domain_shift_s1_audit.png").exists():
            st.image(str(FIG_DIR / "domain_shift_s1_audit.png"), width="stretch")

        st.divider()
        st.subheader("Quang Binh Real-World Error Taxonomy (4 Failure Modes)")
        em = err_report["error_modes"]
        err_rows = [
            {
                "Failure Mode": "1. Irrigated Rice-Paddy SAR Ambiguity",
                "Measured Impact": f"{em['irrigated_rice_paddy_sar_ambiguity']['area_km2']:.2f} km² ({em['irrigated_rice_paddy_sar_ambiguity']['pct_of_inland']:.1f}% inland)",
                "Mitigation": em["irrigated_rice_paddy_sar_ambiguity"]["mitigation"],
            },
            {
                "Failure Mode": "2. Urban / Village Double-Bounce",
                "Measured Impact": f"{em['urban_double_bounce_flood_adjacent']['area_km2']:.2f} km² ({em['urban_double_bounce_flood_adjacent']['pct_of_inland']:.1f}% inland)",
                "Mitigation": em["urban_double_bounce_flood_adjacent"]["mitigation"],
            },
            {
                "Failure Mode": "3. Steep-Slope Shadow (> 12 deg) & Speckle",
                "Measured Impact": f"{em['steep_slope_shadow_and_speckle']['total_postproc_removed_km2']:.3f} km² removed",
                "Mitigation": em["steep_slope_shadow_and_speckle"]["mitigation"],
            },
            {
                "Failure Mode": "4. Saturated Typhoon Cloud OOD Collapse",
                "Measured Impact": f"Optical FP: {em['saturated_typhoon_cloud_ood_collapse']['optical_only_false_positive_km2']:.1f} km² | Raw Fusion FP: {em['saturated_typhoon_cloud_ood_collapse']['raw_fusion_false_positive_km2']:.1f} km²",
                "Mitigation": em["saturated_typhoon_cloud_ood_collapse"]["mitigation"],
            },
        ]
        st.dataframe(pd.DataFrame(err_rows), width="stretch", hide_index=True)
        if (FIG_DIR / "vn_error_analysis_panels.png").exists():
            st.image(str(FIG_DIR / "vn_error_analysis_panels.png"), width="stretch")

    # ---------------- TAB 4: DIGITAL TWIN ROADMAP & SCHEMAS ----------------
    with tab4:
        st.subheader("Digital Shadow → Operational Digital Twin: Telemetry Assimilation Prototype")
        st.caption(
            "Reconstructed historical Oct 2020 benchmark for **Le Thuy hydrological station** "
            "(Kien Giang River — NCHMF Alarm I/II/III = `1.2 / 2.2 / 2.7 m`; Oct 19 historic peak = `4.88 m`, "
            "`+0.97 m` above the 1979 record `3.91 m`), validated live against `AssimilationPayload`."
        )

        hydro_path = OUT_DIR / "hydro_telemetry_sample.json"
        if hydro_path.exists():
            payload = load_assimilation_payload(hydro_path)
            t_sum = summarize_assimilation_bundle(payload)

            st.success(
                f"Schema Validated (`AssimilationPayload v{payload.schema_version}`): "
                f"**{t_sum['station_name']} (`{t_sum['station_id']}`)** · "
                f"{t_sum['num_river_observations']} river stage & {t_sum['num_rain_observations']} rain gauge records · "
                f"Peak status: **{t_sum['peak_alarm_status']}** (`+{t_sum['exceedance_above_alarm3_m']:.2f} m` above Alarm III)."
            )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Gauging Station", f"{t_sum['station_name']}", t_sum["basin_name"])
            k2.metric(
                "Historic Peak Stage",
                f"{t_sum['peak_water_level_m']:.2f} m",
                f"+{t_sum['exceedance_above_alarm3_m']:.2f} m vs Alarm III",
                delta_color="inverse",
            )
            k3.metric(
                "Peak 24h Rainfall",
                f"{t_sum['peak_rainfall_24h_mm']:.0f} mm",
                f"1h peak: {t_sum['peak_rainfall_1h_mm']:.1f} mm",
            )
            k4.metric(
                "Peak SAR Inland Water",
                f"{t_sum['satellite_extent_km2']:.2f} km²",
                f"Mode: {t_sum['satellite_sensor_mode']}",
            )

            # Dual-axis Hydrograph: River Stage (m) vs Satellite Flood Extent (km²)
            river_times = [o.timestamp_utc.isoformat() for o in payload.river_observations]
            river_levels = [o.water_level_m for o in payload.river_observations]
            rain_times = [o.timestamp_utc.isoformat() for o in payload.rain_observations]
            rain_24h = [o.rainfall_mm_24h for o in payload.rain_observations]

            sat_times = [
                "2020-09-24T11:00:00+00:00",
                "2020-10-18T11:00:00+00:00",
                "2020-11-23T11:00:00+00:00",
            ]
            sat_extents = [
                areas["permanent_water_km2"],
                areas["peak_total_water_km2"],
                areas["post_total_water_km2"],
            ]

            fig_twin = make_subplots(specs=[[{"secondary_y": True}]])
            fig_twin.add_trace(
                go.Scatter(
                    x=river_times,
                    y=river_levels,
                    mode="lines+markers",
                    name="River Stage — Le Thuy (m)",
                    line=dict(color="#1f77b4", width=3),
                    marker=dict(size=8),
                ),
                secondary_y=False,
            )
            fig_twin.add_trace(
                go.Scatter(
                    x=sat_times,
                    y=sat_extents,
                    mode="markers+text",
                    name="Satellite SAR Inland Water (km²)",
                    marker=dict(color="#e63946", size=13, symbol="diamond"),
                    text=[f"{v:.1f} km²" for v in sat_extents],
                    textposition="top center",
                ),
                secondary_y=True,
            )

            for lvl, lbl, col in (
                (t_sum["alarm_level_1_m"], "Alarm I (1.2 m)", "#2a9d8f"),
                (t_sum["alarm_level_2_m"], "Alarm II (2.2 m)", "#f4a261"),
                (t_sum["alarm_level_3_m"], "Alarm III (2.7 m)", "#e63946"),
                (3.91, "1979 Historic Record (3.91 m)", "#6c757d"),
            ):
                if lvl is not None:
                    fig_twin.add_hline(
                        y=lvl,
                        line_dash="dash",
                        line_color=col,
                        annotation_text=lbl,
                        annotation_position="top left",
                        secondary_y=False,
                    )

            fig_twin.update_layout(
                title="Le Thuy Hydrograph (River Stage & Alarm Levels) vs. Sentinel-1 Flood Extent",
                height=420,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=60, b=20),
            )
            fig_twin.update_yaxes(title_text="River Stage (m, station datum)", range=[0, 5.5], secondary_y=False)
            fig_twin.update_yaxes(title_text="Satellite Inland Water Extent (km²)", range=[0, 115], secondary_y=True)
            st.plotly_chart(fig_twin, width="stretch")

            fig_rain = go.Figure(
                go.Bar(
                    x=rain_times,
                    y=rain_24h,
                    marker_color="#457b9d",
                    text=[f"{v:.0f}" for v in rain_24h],
                    textposition="outside",
                    name="24h Rainfall (mm)",
                )
            )
            fig_rain.update_layout(
                title="24-Hour Accumulated Rainfall Telemetry (mm)",
                yaxis_title="Rainfall (mm / 24h)",
                height=260,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_rain, width="stretch")

        st.divider()
        c_left, c_right = st.columns(2)
        with c_left:
            with st.expander("Space-to-Ground Handoff Packets (from `cubesat-onboard-edge-ai`)", expanded=False):
                st.json(handoff_raw)
        with c_right:
            with st.expander("Hydrological Telemetry Assimilation JSON Schema", expanded=False):
                if (SCHEMAS_DIR / "hydro_telemetry_assimilation.schema.json").exists():
                    st.json(load_json(SCHEMAS_DIR / "hydro_telemetry_assimilation.schema.json"))
        if hydro_path.exists():
            with st.expander("Validated Le Thuy Oct 2020 Telemetry Bundle (`hydro_telemetry_sample.json`)", expanded=False):
                st.json(load_json(hydro_path))


if __name__ == "__main__":
    main()
