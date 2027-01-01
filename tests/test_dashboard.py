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
        ROOT / "outputs" / "vietnam_case" / "hydro_telemetry_sample.json",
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


def test_docs_and_reports_consistency() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    b3 = json.loads((ROOT / "reports" / "issue3_baselines.json").read_text(encoding="utf-8"))
    for method in ("optical_ndwi", "sar_otsu", "rule_cloud_fusion"):
        for cov in ("0%", "30%", "60%", "90%"):
            iou_str = f"{b3['splits']['bolivia'][method][cov]['water_iou']:.4f}"
            assert iou_str in readme, f"README missing {method} {cov} Bolivia IoU {iou_str}"

    issue6_md = (ROOT / "reports" / "issue6_vietnam_analytics.md").read_text(encoding="utf-8")
    assert "\text{km}" not in issue6_md
    assert r"\text{km}^2" in issue6_md


def test_dashboard_requirements_are_lightweight() -> None:
    req_path = ROOT / "requirements-dashboard.txt"
    assert req_path.exists()
    lines = [
        line.strip().lower()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    joined = "\n".join(lines)
    for required in ("streamlit", "folium", "streamlit-folium", "plotly", "pandas", "pydantic"):
        assert required in joined, f"Missing {required} in requirements-dashboard.txt"
    for heavy in ("torch", "rasterio", "geopandas", "segmentation-models-pytorch"):
        assert heavy not in joined, f"Heavy dependency {heavy} should not be in requirements-dashboard.txt"


def test_streamlit_dashboard_renders_without_exceptions() -> None:
    at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Dashboard raised exception: {at.exception}"
    assert len(at.title) == 1
    assert "VietFlood" in at.title[0].value
