"""OpenStreetMap (OSM) infrastructure retrieval and flood impact intersection analytics."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import requests
from shapely.geometry import LineString, Point, Polygon

OVERPASS_ENDPOINTS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
)

ROAD_CLASS_GROUPS: dict[str, str] = {
    "motorway": "major_arterial",
    "trunk": "major_arterial",
    "primary": "major_arterial",
    "secondary": "secondary_tertiary",
    "tertiary": "secondary_tertiary",
    "unclassified": "local_rural",
    "residential": "local_rural",
    "service": "local_rural",
    "track": "local_rural",
}


def _query_overpass(query: str, timeout: int = 90) -> dict[str, Any]:
    last_err = ""
    for endpoint in OVERPASS_ENDPOINTS:
        for attempt in range(1, 3):
            try:
                resp = requests.post(
                    endpoint,
                    data={"data": query},
                    timeout=timeout,
                    headers={"User-Agent": "vietflood-sar-optical/0.1 (research)"},
                )
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = f"{endpoint}: {exc}"
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"All Overpass endpoints failed: {last_err}")


def fetch_osm_infrastructure(
    bbox_wgs84: tuple[float, float, float, float],
    cache_path: Path | None = None,
    metric_crs: str = "EPSG:32648",
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Fetch OSM roads and building/settlement geometries for bbox_wgs84 (cached locally)."""
    if cache_path is not None and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        min_lon, min_lat, max_lon, max_lat = bbox_wgs84
        # Overpass bbox order is (south, west, north, east)
        ov_bbox = f"{min_lat},{min_lon},{max_lat},{max_lon}"
        query = f"""
        [out:json][timeout:60];
        (
          way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|track)$"]({ov_bbox});
          way["building"]({ov_bbox});
          way["landuse"="residential"]({ov_bbox});
        );
        out body geom;
        """
        raw = _query_overpass(query)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw), encoding="utf-8")

    road_records: list[dict[str, Any]] = []
    settlement_records: list[dict[str, Any]] = []

    for elem in raw.get("elements", []):
        if elem.get("type") != "way":
            continue
        tags = elem.get("tags", {})
        pts = [(g["lon"], g["lat"]) for g in elem.get("geometry", [])]
        if len(pts) < 2:
            continue

        if "highway" in tags:
            hw = str(tags["highway"])
            road_records.append(
                {
                    "osm_id": int(elem["id"]),
                    "highway": hw,
                    "road_group": ROAD_CLASS_GROUPS.get(hw, "other"),
                    "name": str(tags.get("name", "")),
                    "geometry": LineString(pts),
                }
            )
        elif "building" in tags or tags.get("landuse") == "residential":
            kind = "building" if "building" in tags else "residential_zone"
            geom = Polygon(pts) if len(pts) >= 4 and pts[0] == pts[-1] else Point(pts[0])
            if not geom.is_valid:
                geom = geom.buffer(0)
            if not geom.is_empty:
                settlement_records.append(
                    {
                        "osm_id": int(elem["id"]),
                        "kind": kind,
                        "name": str(tags.get("name", "")),
                        "geometry": geom,
                    }
                )

    roads_gdf = (
        gpd.GeoDataFrame(road_records, crs="EPSG:4326").to_crs(metric_crs)
        if road_records
        else gpd.GeoDataFrame({"osm_id": [], "highway": [], "road_group": [], "name": [], "geometry": []}, crs=metric_crs)
    )
    settlements_gdf = (
        gpd.GeoDataFrame(settlement_records, crs="EPSG:4326").to_crs(metric_crs)
        if settlement_records
        else gpd.GeoDataFrame({"osm_id": [], "kind": [], "name": [], "geometry": []}, crs=metric_crs)
    )
    return roads_gdf, settlements_gdf


def compute_infrastructure_impact(
    flood_polygons_metric: gpd.GeoDataFrame,
    roads_metric: gpd.GeoDataFrame,
    settlements_metric: gpd.GeoDataFrame,
) -> tuple[dict[str, Any], gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Intersect metric flood polygons with OSM roads and buildings/residential zones."""
    total_roads_km = round(float(roads_metric.geometry.length.sum()) / 1000.0, 2)
    total_buildings = int((settlements_metric["kind"] == "building").sum()) if len(settlements_metric) else 0
    total_res_zones = int((settlements_metric["kind"] == "residential_zone").sum()) if len(settlements_metric) else 0

    if flood_polygons_metric.empty:
        empty_roads = roads_metric.iloc[0:0].copy()
        empty_settle = settlements_metric.iloc[0:0].copy()
        return (
            {
                "total_roads_km": total_roads_km,
                "impacted_roads_km": 0.0,
                "impacted_roads_pct": 0.0,
                "impacted_roads_by_group_km": {},
                "total_osm_buildings": total_buildings,
                "impacted_osm_buildings": 0,
                "total_osm_residential_zones": total_res_zones,
                "impacted_osm_residential_zones": 0,
            },
            empty_roads,
            empty_settle,
        )

    flood_union = flood_polygons_metric[["geometry"]].dissolve()

    # Clip road network strictly to flooded extent for exact inundated road length (km)
    impacted_roads = gpd.clip(roads_metric, flood_union)
    impacted_roads = impacted_roads[~impacted_roads.geometry.is_empty].copy()
    impacted_roads["flooded_km"] = impacted_roads.geometry.length / 1000.0

    impacted_roads_km = round(float(impacted_roads["flooded_km"].sum()), 2)
    by_group: dict[str, float] = {}
    if len(impacted_roads) > 0:
        grouped = impacted_roads.groupby("road_group")["flooded_km"].sum()
        by_group = {str(k): round(float(v), 2) for k, v in grouped.items()}

    # Spatial join for impacted buildings & residential zones
    if len(settlements_metric) > 0:
        joined = gpd.sjoin(settlements_metric, flood_union, how="inner", predicate="intersects")
        impacted_settlements = joined.drop(columns=["index_right"]).drop_duplicates(subset=["osm_id"]).copy()
    else:
        impacted_settlements = settlements_metric.iloc[0:0].copy()

    imp_buildings = int((impacted_settlements["kind"] == "building").sum()) if len(impacted_settlements) else 0
    imp_res_zones = int((impacted_settlements["kind"] == "residential_zone").sum()) if len(impacted_settlements) else 0

    summary = {
        "total_roads_km": total_roads_km,
        "impacted_roads_km": impacted_roads_km,
        "impacted_roads_pct": round(100.0 * impacted_roads_km / max(total_roads_km, 1e-6), 2),
        "impacted_roads_by_group_km": by_group,
        "total_osm_buildings": total_buildings,
        "impacted_osm_buildings": imp_buildings,
        "total_osm_residential_zones": total_res_zones,
        "impacted_osm_residential_zones": imp_res_zones,
    }
    return summary, impacted_roads, impacted_settlements
