"""High-level RPP pipeline: GeoJSON in, GPX out."""

import logging
from collections.abc import Hashable
from pathlib import Path
from typing import Any

from .config import CFG, RoutingConfig
from .export import export_gpx
from .graph import build_network_graphs
from .optimization.solver import solve_rpp
from .preprocessing import clean_and_node_geojson

logger = logging.getLogger(__name__)

type Node = Hashable
type EdgeData = dict[str, Any]
type RouteEdge = tuple[Node, Node, EdgeData]
type RouteResult = tuple[list[RouteEdge] | None, float, float, float]


def plan_route_to_gpx(
    input_geojson: str | Path,
    output_gpx: str | Path,
    *,
    preferred_start_node: Node | None = None,
    config: RoutingConfig = CFG,
) -> RouteResult:
    """
    Plan a Rural Postman route from a GeoJSON road network and write a GPX file.

    Cleans and nodes the input geometry, builds the directed road graph, solves
    the RPP, and exports the resulting circuit to ``output_gpx``.

    :param input_geojson: Path to the source GeoJSON road network.
    :param output_gpx: Destination path for the generated GPX track.
    :param preferred_start_node: Optional node forced as the route start.
    :param config: Routing, scoring, and solver configuration.
    :return: Selected route, total distance, required distance, and transit
        distance. The route is ``None`` when planning fails.

    Example::
        In: plan_route_to_gpx("roads.geojson", "route.gpx", config=CFG)
        Out: (route_circuit, total_distance_m, required_distance_m, added_distance_m)
    """
    input_path = Path(input_geojson)
    output_path = Path(output_gpx)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    logger.info("Planning route")

    # Clean the input geometry and build the directed road network.
    cleaned_geodataframe = clean_and_node_geojson(input_path, config)
    network_graph, required_segments = build_network_graphs(cleaned_geodataframe, config)

    # Solve the Rural Postman Problem for the required segments.
    route_circuit, total_distance_m, required_distance_m, added_distance_m = solve_rpp(
        network_graph,
        required_segments,
        preferred_start_node=preferred_start_node,
        config=config,
    )

    if not route_circuit:
        return None, 0.0, required_distance_m, 0.0

    # Export the finished route for GPS devices / downstream GUI use.
    export_gpx(route_circuit, output_path)

    return route_circuit, total_distance_m, required_distance_m, added_distance_m
