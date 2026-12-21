"""
Rural Postman route generation: prepare a road GeoJSON, solve RPP, write GPX.
"""

import logging
import tempfile
from pathlib import Path
from typing import Any

import networkx as nx

from uq_desktop_processor.street_view_analysis.rpp_router import (
    CFG,
    RoutingConfig,
    build_network_graphs,
    clean_and_node_geojson,
    export_gpx,
    solve_rpp,
)

from .network import prepare_rpp_input_geojson
from .result import EulerRoutesResult

log = logging.getLogger(__name__)


def _required_segments_by_component(
    graph: nx.MultiDiGraph,
    required_segments: list[dict[str, Any]],
) -> list[tuple[nx.MultiDiGraph, list[dict[str, Any]]]]:
    """
    Split required segments by undirected connected component.

    :param graph: Directed road network.
    :param required_segments: Required-segment metadata from graph construction.
    :return: ``(component_subgraph, component_required_segments)`` pairs.

    Example::
        In: _required_segments_by_component(network_graph, required_segments)
        Out: [(component_graph, required_subset), ...]
    """
    # Connectivity is undirected: a two-way street still joins both endpoints
    undirected_graph = nx.Graph()
    undirected_graph.add_nodes_from(graph.nodes)
    undirected_graph.add_edges_from(graph.edges())

    components: list[tuple[nx.MultiDiGraph, list[dict[str, Any]]]] = []
    for component_nodes in nx.connected_components(undirected_graph):
        node_set = set(component_nodes)
        # Keep only required segments whose both endpoints live in this component
        component_required = [
            segment for segment in required_segments if segment["u"] in node_set and segment["v"] in node_set
        ]
        if not component_required:
            continue
        component_graph = graph.subgraph(node_set).copy()
        components.append((component_graph, component_required))

    # Solve the largest coverage jobs first so logs and GPX names stay useful
    components.sort(key=lambda item: len(item[1]), reverse=True)
    return components


def generate_clean_routes(
    city_name: str | None = "Katowice, Poland",
    output_dir: str | Path = "routes_rural_postman_gpx",
    *,
    use_cache: bool = True,
    region_geojson_path: str | Path | None = None,
    road_geojson_path: str | Path | None = None,
    config: RoutingConfig | None = None,
) -> EulerRoutesResult:
    """
    Plan rural-postman drive routes and export one GPX file per connected component.

    Place and region sources download an OSM drive network. A road GeoJSON may
    mark required streets with ``obligatory``; otherwise every remaining edge is
    required. Disconnected required components are solved separately.

    :param city_name: Default place when no region or road file is passed.
    :param output_dir: Directory for ``route_*.gpx`` outputs.
    :param use_cache: OSMnx HTTP cache.
    :param region_geojson_path: Optional polygon AOI instead of ``city_name``.
    :param road_geojson_path: Optional local roads instead of downloading.
    :param config: Optional RPP solver configuration; defaults to package ``CFG``.
    :return: GPX paths, map polylines, and distance totals.
    :raises ValueError: If the source is invalid or routing produces no path.

    Example::
        In: generate_clean_routes(city_name="Katowice, Poland", output_dir="routes_rural_postman_gpx")
        Out: EulerRoutesResult(gpx_paths=(Path("routes_rural_postman_gpx/route_1.gpx"),), ...)
    """
    routing_config = config or CFG
    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)

    # Intermediate GeoJSON is only needed by the RPP preprocessor, then discarded
    with tempfile.TemporaryDirectory(prefix="citylens_rpp_") as temp_dir:
        input_geojson = Path(temp_dir) / "rpp_input_roads.geojson"
        prepare_rpp_input_geojson(
            input_geojson,
            city_name=city_name,
            region_geojson_path=region_geojson_path,
            road_geojson_path=road_geojson_path,
            use_cache=use_cache,
        )

        cleaned_geodataframe = clean_and_node_geojson(input_geojson, routing_config)
        if cleaned_geodataframe.empty:
            raise ValueError("Road network is empty after cleaning and noding.")

        network_graph, required_segments = build_network_graphs(cleaned_geodataframe, routing_config)
        if not required_segments:
            raise ValueError("No obligatory road segments found for rural-postman routing.")

        component_jobs = _required_segments_by_component(network_graph, required_segments)
        if not component_jobs:
            raise ValueError("Required segments could not be assigned to a connected component.")

        gpx_paths: list[Path] = []
        polylines: list[tuple[tuple[float, float], ...]] = []
        total_distance_m = 0.0
        required_distance_m = 0.0
        transit_distance_m = 0.0

        for component_index, (component_graph, component_required) in enumerate(component_jobs, start=1):
            log.info(
                "Solving rural postman for component %s / %s (%s required segments)",
                component_index,
                len(component_jobs),
                len(component_required),
            )
            route_circuit, component_total_m, component_required_m, component_transit_m = solve_rpp(
                component_graph,
                component_required,
                config=routing_config,
            )
            if not route_circuit:
                log.warning("Component %s: rural postman failed, skipping.", component_index)
                continue

            gpx_file_path = output_directory / f"route_{component_index}.gpx"
            # export_gpx returns (lat, lon); the map canvas stores (lon, lat)
            latlon_points = export_gpx(route_circuit, gpx_file_path)
            polyline = tuple((longitude, latitude) for latitude, longitude in latlon_points)
            if len(polyline) < 2:
                log.warning("Component %s: exported route is too short, skipping.", component_index)
                continue

            gpx_paths.append(gpx_file_path)
            polylines.append(polyline)
            total_distance_m += component_total_m
            required_distance_m += component_required_m
            transit_distance_m += component_transit_m
            log.info("Wrote %s", gpx_file_path)

    if not gpx_paths:
        raise ValueError("Rural postman routing did not produce any GPX route.")

    return EulerRoutesResult(
        output_dir=output_directory.resolve(),
        gpx_paths=tuple(gpx_paths),
        polylines_wgs84=tuple(polylines),
        total_distance_m=total_distance_m,
        required_distance_m=required_distance_m,
        transit_distance_m=transit_distance_m,
    )


__all__ = ["generate_clean_routes"]
