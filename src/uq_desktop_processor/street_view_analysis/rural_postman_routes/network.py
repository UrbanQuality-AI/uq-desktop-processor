"""
Prepare a GeoJSON road network for the Rural Postman solver.
"""

import logging
from pathlib import Path
from typing import Any

import geopandas as gpd
import osmnx as ox
import pandas as pd

from uq_desktop_processor.street_view_analysis.road_graph_prepare.prepare_graph import (
    EXCLUDED_HIGHWAY_TYPES,
)

log = logging.getLogger(__name__)


def _highway_is_excluded(highway_value: Any) -> bool:
    """
    Return True when a ``highway`` attribute is a motorway/trunk class.

    :param highway_value: Raw OSM highway tag, possibly a list.
    :return: Whether the feature should be dropped before routing.

    Example::
        In: _highway_is_excluded(["motorway", "residential"])
        Out: True
    """
    if highway_value is None or (isinstance(highway_value, float) and pd.isna(highway_value)):
        return False
    if isinstance(highway_value, str):
        return highway_value in EXCLUDED_HIGHWAY_TYPES
    if isinstance(highway_value, list | tuple):
        return any(isinstance(entry, str) and entry in EXCLUDED_HIGHWAY_TYPES for entry in highway_value)
    return False


def _ensure_obligatory_column(road_edges: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Guarantee an ``obligatory`` column so the RPP solver has required segments.

    When the source GeoJSON already marks some edges as obligatory, those flags
    are kept. Otherwise every remaining drivable edge is treated as required.

    :param road_edges: Road-line GeoDataFrame.
    :return: GeoDataFrame with an ``obligatory`` column.

    Example::
        In: _ensure_obligatory_column(road_edges)
        Out: GeoDataFrame with obligatory flags, defaulting to required
    """
    prepared = road_edges.copy()
    # No explicit coverage flags: treat every remaining edge as required
    if "obligatory" not in prepared.columns:
        prepared["obligatory"] = 1
        return prepared

    obligatory_values = prepared["obligatory"]
    if obligatory_values.isna().all():
        prepared["obligatory"] = 1
    return prepared


def _drop_excluded_highways(road_edges: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Drop motorway/trunk lines when a ``highway`` column is present.

    :param road_edges: Road-line GeoDataFrame.
    :return: Filtered GeoDataFrame.

    Example::
        In: _drop_excluded_highways(road_edges)
        Out: GeoDataFrame without motorway/trunk rows
    """
    if "highway" not in road_edges.columns:
        return road_edges
    keep_mask = ~road_edges["highway"].map(_highway_is_excluded)
    return road_edges.loc[keep_mask].copy()


def _normalize_road_geodataframe(road_edges: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Normalize CRS, drop excluded highways, and ensure required-edge flags.

    :param road_edges: Source road lines.
    :return: WGS84 GeoDataFrame ready for RPP preprocessing.

    Example::
        In: _normalize_road_geodataframe(road_edges)
        Out: EPSG:4326 GeoDataFrame with obligatory flags
    """
    # The RPP preprocessor expects WGS84 LineStrings
    if road_edges.crs is None:
        road_edges = road_edges.set_crs("EPSG:4326")
    elif road_edges.crs.to_epsg() != 4326:
        road_edges = road_edges.to_crs("EPSG:4326")
    road_edges = _drop_excluded_highways(road_edges)
    return _ensure_obligatory_column(road_edges)


def _edges_from_osm_graph(raw_graph: Any) -> gpd.GeoDataFrame:
    """
    Convert an OSMnx drive graph to a WGS84 edge GeoDataFrame.

    :param raw_graph: Directed OSMnx graph.
    :return: Edge table in EPSG:4326.

    Example::
        In: _edges_from_osm_graph(raw_graph)
        Out: WGS84 GeoDataFrame of drive-network edges
    """
    edges = ox.graph_to_gdfs(raw_graph, nodes=False, edges=True)
    # OSMnx indexes edges as (u, v, key); flatten so GeoJSON keeps those ids
    if isinstance(edges.index, pd.MultiIndex):
        edges = edges.reset_index()
    return _normalize_road_geodataframe(edges)


def prepare_rpp_input_geojson(
    output_geojson_path: str | Path,
    *,
    city_name: str | None = None,
    region_geojson_path: str | Path | None = None,
    road_geojson_path: str | Path | None = None,
    use_cache: bool = True,
) -> Path:
    """
    Build the GeoJSON consumed by the RPP pipeline from a CityLens route source.

    Exactly one of ``city_name``, ``region_geojson_path``, or ``road_geojson_path``
    must be set. OSM downloads use the drive network; motorways and trunks are
    removed. Missing ``obligatory`` flags default to required.

    :param output_geojson_path: Destination GeoJSON path.
    :param city_name: OSM place query.
    :param region_geojson_path: Polygon file used as the download area.
    :param road_geojson_path: Existing road-network GeoJSON.
    :param use_cache: OSMnx HTTP cache toggle.
    :return: Resolved path of the written GeoJSON.
    :raises ValueError: If not exactly one source is provided or no roads remain.

    Example::
        In: prepare_rpp_input_geojson("tmp/roads.geojson", city_name="Katowice, Poland")
        Out: Path("tmp/roads.geojson")
    """
    sources = [
        city_name is not None,
        region_geojson_path is not None,
        road_geojson_path is not None,
    ]
    if sum(sources) != 1:
        raise ValueError("Provide exactly one of: city_name, region_geojson_path, road_geojson_path.")

    ox.settings.use_cache = use_cache  # type: ignore[attr-defined]
    output_path = Path(output_geojson_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Prefer a local road file; otherwise download the OSM drive network
    if road_geojson_path is not None:
        road_file_path = Path(road_geojson_path)
        log.info("Loading road network from file: %s", road_file_path)
        road_edges = _normalize_road_geodataframe(gpd.read_file(road_file_path))
    elif region_geojson_path is not None:
        region_file_path = Path(region_geojson_path)
        log.info("Loading region polygon from file: %s", region_file_path)
        region_gdf = gpd.read_file(region_file_path)
        raw_graph = ox.graph_from_polygon(region_gdf.unary_union, network_type="drive", simplify=True)
        road_edges = _edges_from_osm_graph(raw_graph)
    else:
        assert city_name is not None
        log.info("Downloading drive network for %s", city_name)
        raw_graph = ox.graph_from_place(city_name, network_type="drive", simplify=True)
        road_edges = _edges_from_osm_graph(raw_graph)

    if road_edges.empty:
        raise ValueError("No drivable road segments remain after filtering.")

    road_edges.to_file(output_path, driver="GeoJSON")
    log.info("Wrote RPP input network: %s (%d features)", output_path, len(road_edges))
    return output_path.resolve()
