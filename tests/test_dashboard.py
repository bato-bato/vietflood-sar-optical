"""Artifact integrity and headless Streamlit smoke tests for the Digital Shadow dashboard."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def test_required_portfolio_artifacts_exist() -> None:
    expected = [
        ROOT / "outputs" / "vietnam_case" / "vietnam_analytics_summary.json",
        ROOT / "outputs" / "vietnam_case" / "space_to_ground_handoff.json",
        ROOT / "outputs" / "vietnam_case" / "flood_extent_peak_new.geojson",
        ROOT / "outputs" / "vietnam_case" / "flood_extent_peak_new.parquet",
        ROOT / "outputs" / "vietnam_case" / "osm_impacted_roads.geojson",
        ROOT / "outputs" / "vietnam_case" / "osm_impacted_roads.parquet",
        ROOT / "reports" / "issue2_data_audit.json",
        ROOT / "reports" / "issue3_baselines.json",
        ROOT / "reports" / "issue4_model_benchmarks.json",
        ROOT / "reports" / "issue5_domain_shift_audit.json",
        ROOT / "reports" / "issue7_error_analysis.json",
        ROOT / "schemas" / "hydro_telemetry_assimilation.schema.json",
        ROOT / "schemas" / "space_to_ground_handoff.schema.json",
    ]
    for path in expected:
        assert path.exists() and path.stat().st_size > 0, f"Missing artifact: {path}"
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))


def test_streamlit_dashboard_renders_without_exceptions() -> None:
    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Dashboard raised exception: {at.exception}"
    assert len(at.title) == 1
    assert "VietFlood" in at.title[0].value
