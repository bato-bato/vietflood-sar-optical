"""Unit tests for hydrological telemetry assimilation and space-to-ground handoff schemas."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from vietflood.schemas import (
    AssimilationPayload,
    HydroStationMetadata,
    InferenceRoutingMode,
    RainGaugeObservation,
    RiverGaugeObservation,
    SpaceToGroundHandoff,
    classify_alarm_level,
    load_assimilation_payload,
    summarize_assimilation_bundle,
)


def test_assimilation_payload_valid() -> None:
    payload = AssimilationPayload(
        aoi_name="quang_binh_oct2020_flood",
        window_start_utc=datetime(2020, 10, 18, 0, 0, tzinfo=UTC),
        window_end_utc=datetime(2020, 10, 19, 0, 0, tzinfo=UTC),
        satellite_extent_km2=142.5,
        satellite_sensor_mode="sar_optical_fusion",
        stations=[
            HydroStationMetadata(
                station_id="VN-QB-LETHUY",
                station_name="Le Thuy",
                basin_name="Kien Giang",
                latitude=17.22,
                longitude=106.79,
                alarm_level_1_m=1.2,
                alarm_level_2_m=2.2,
                alarm_level_3_m=2.7,
            )
        ],
        rain_observations=[
            RainGaugeObservation(
                station_id="VN-QB-LETHUY",
                timestamp_utc=datetime(2020, 10, 18, 12, 0, tzinfo=UTC),
                rainfall_mm_1h=38.4,
                rainfall_mm_24h=312.0,
            )
        ],
        river_observations=[
            RiverGaugeObservation(
                station_id="VN-QB-LETHUY",
                timestamp_utc=datetime(2020, 10, 18, 12, 0, tzinfo=UTC),
                water_level_m=4.88,
                discharge_m3s=1850.0,
            )
        ],
    )
    assert payload.satellite_extent_km2 == pytest.approx(142.5)


def test_assimilation_payload_rejects_unknown_station() -> None:
    with pytest.raises(ValidationError, match="Unknown river gauge station_id"):
        AssimilationPayload(
            aoi_name="quang_binh_oct2020_flood",
            window_start_utc=datetime(2020, 10, 18, 0, 0, tzinfo=UTC),
            window_end_utc=datetime(2020, 10, 19, 0, 0, tzinfo=UTC),
            satellite_extent_km2=50.0,
            satellite_sensor_mode="sar_only",
            stations=[
                HydroStationMetadata(
                    station_id="VN-QB-LETHUY",
                    station_name="Le Thuy",
                    basin_name="Kien Giang",
                    latitude=17.22,
                    longitude=106.79,
                )
            ],
            river_observations=[
                RiverGaugeObservation(
                    station_id="VN-UNKNOWN",
                    timestamp_utc=datetime(2020, 10, 18, 12, 0, tzinfo=UTC),
                    water_level_m=2.1,
                )
            ],
        )


def test_space_to_ground_handoff_routing() -> None:
    cloudy_discard = SpaceToGroundHandoff(
        scene_id="S2_QB_20201019",
        acquisition_time_utc=datetime(2020, 10, 19, 3, 25, tzinfo=UTC),
        aoi_bbox_wgs84=(106.58, 17.15, 106.88, 17.42),
        predicted_cloud_fraction=0.87,
        onboard_decision="discard_cloudy",
        optical_downlinked=False,
        edge_model_precision="int8",
    )
    assert cloudy_discard.recommend_ground_mode() == InferenceRoutingMode.SAR_PRIORITY_FALLBACK

    clear_scene = SpaceToGroundHandoff(
        scene_id="S2_QB_20200912",
        acquisition_time_utc=datetime(2020, 9, 12, 3, 25, tzinfo=UTC),
        aoi_bbox_wgs84=(106.58, 17.15, 106.88, 17.42),
        predicted_cloud_fraction=0.08,
        onboard_decision="downlink_priority",
        optical_downlinked=True,
        edge_model_precision="int8",
    )
    assert clear_scene.recommend_ground_mode() == InferenceRoutingMode.SAR_OPTICAL_FUSION


def test_packaged_hydro_telemetry_sample_validates_and_summarizes() -> None:
    sample_path = Path(__file__).resolve().parents[1] / "outputs" / "vietnam_case" / "hydro_telemetry_sample.json"
    payload = load_assimilation_payload(sample_path)
    summary = summarize_assimilation_bundle(payload)

    assert summary["station_id"] == "VN-QB-LETHUY"
    assert summary["peak_water_level_m"] == pytest.approx(4.88)
    assert summary["exceedance_above_alarm3_m"] == pytest.approx(2.18)
    assert summary["peak_alarm_status"] == "Above Alarm III"
    assert summary["peak_rainfall_24h_mm"] >= 300.0
    assert summary["num_river_observations"] >= 5
    assert summary["num_rain_observations"] >= 5

    st = payload.stations[0]
    assert classify_alarm_level(0.8, st) == "Below Alarm I"
    assert classify_alarm_level(1.5, st) == "Alarm I–II"
    assert classify_alarm_level(2.4, st) == "Alarm II–III"
    assert classify_alarm_level(4.88, st) == "Above Alarm III"
