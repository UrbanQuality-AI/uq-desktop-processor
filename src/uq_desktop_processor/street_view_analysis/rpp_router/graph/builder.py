"""Directed road multigraph construction from cleaned road segments."""

import logging
import time
from typing import Any, cast

import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString

from ..config import CFG, RoutingConfig
from ..geometry import Coordinate, _estimate_metric_crs, calculate_bearing, line_length_meters
from ..osm import (
    TopologyGroup,
    _get_road_token,
    _get_topology_group,
    _is_truthy,
    _normalize_text,
    _parse_oneway_direction,
)
from ..progress import tqdm
from .snapper import GraphNode, MetricSpatialSnapper

logger = logging.getLogger(__name__)

type EdgeData = dict[str, Any]
type RequiredSegment = dict[str, Any]


def _as_coordinate(point: tuple[float, ...]) -> Coordinate:
    """
    Convert a coordinate sequence to a ``(longitude, latitude)`` pair.

    :param point: Coordinate sequence whose first two values are longitude and latitude.
    :return: ``(longitude, latitude)`` floats.

    Example::
        In: _as_coordinate((19.02, 50.26, 0.0))
        Out: (19.02, 50.26)
    """
    return float(point[0]), float(point[1])


def _resolve_topology_group(road_attributes: dict[str, Any]) -> TopologyGroup:
    """
    Resolve a road row's topology group used by endpoint snapping.

    Prefers a precomputed ``_topology_group`` attribute when present and well
    formed. Otherwise falls back to OSM layer / bridge / tunnel tags.

    :param road_attributes: Mapping-like road-segment attributes.
    :return: ``(layer, is_bridge, is_tunnel)`` topology group.

    Example::
        In: _resolve_topology_group({"layer": "1", "bridge": "yes"})
        Out: (1, True, False)
    """
    topology_group = road_attributes.get("_topology_group", _get_topology_group(road_attributes))
    if isinstance(topology_group, list):
        topology_group = tuple(topology_group)
    if not (isinstance(topology_group, tuple) and len(topology_group) == 3):
        topology_group = _get_topology_group(road_attributes)
    return cast(TopologyGroup, topology_group)


def _sorted_road_rows(geodataframe: gpd.GeoDataFrame) -> list[tuple[Any, Any]]:
    """
    Return source rows in a stable order for deterministic endpoint snapping.

    :param geodataframe: Cleaned and noded road-segment GeoDataFrame.
    :return: Sorted ``(index, row)`` pairs.

    Example::
        In: _sorted_road_rows(cleaned_geodataframe)
        Out: [(0, row0), (1, row1), ...]
    """
    # Stable ordering reduces the influence of source-row order on endpoint snapping.
    source_rows = list(geodataframe.iterrows())
    source_rows.sort(
        key=lambda item: (
            _normalize_text(item[1].get("base_id", "")),
            _normalize_text(item[1].get("source_id", "")),
            str(item[0]),
        )
    )
    return source_rows


def _build_directional_edge_data(
    common_edge_data: EdgeData, road_name: str, geometry: LineString, coordinates: list[Coordinate]
) -> EdgeData:
    """
    Build attributes for one directed representation of a road segment.

    :param common_edge_data: Attributes shared by both directions.
    :param road_name: Human-readable road name.
    :param geometry: Geometry oriented in the traversal direction.
    :param coordinates: Coordinates oriented in the traversal direction.
    :return: Directed graph-edge attribute dictionary.
    """
    # Attach traversal bearings used later for maneuver scoring.
    return {
        **common_edge_data,
        "name": road_name,
        "geometry": geometry,
        "coords": coordinates,
        "b_start": calculate_bearing(coordinates[0], coordinates[1]),
        "b_end": calculate_bearing(coordinates[-2], coordinates[-1]),
        "wrong_way": False,
    }


def _add_directional_edge(
    graph: nx.MultiDiGraph, start_node: GraphNode, end_node: GraphNode, edge_data: EdgeData, is_legal: bool
) -> int:
    """
    Add one directed edge, marking it as wrong-way when the direction is illegal.

    :param graph: Directed road multigraph.
    :param start_node: Edge start node.
    :param end_node: Edge end node.
    :param edge_data: Directed edge attributes.
    :param is_legal: Whether travel in this direction is legally allowed.
    :return: NetworkX edge key assigned to the new edge.
    """
    if is_legal:
        edge_key = graph.add_edge(start_node, end_node, **edge_data)
    else:
        # Keep illegal directions available as heavily penalized fallbacks.
        wrong_way_data = edge_data.copy()
        wrong_way_data["wrong_way"] = True
        wrong_way_data["name"] = f"[WRONG WAY] {edge_data['name']}"
        edge_key = graph.add_edge(start_node, end_node, **wrong_way_data)

    # MultiDiGraph returns an int key at runtime; stubs may annotate None.
    return int(cast(Any, edge_key) or 0)


def _snap_road_endpoints(
    coordinates: list[Coordinate],
    topology_group: TopologyGroup,
    endpoint_snapper: MetricSpatialSnapper,
    snap_tolerance_m: float,
) -> tuple[GraphNode, GraphNode, float] | None:
    """
    Snap a road segment's endpoints and reject tiny collapsed loops.

    :param coordinates: Ordered geographic coordinates of the segment.
    :param topology_group: Topology group used by endpoint snapping.
    :param endpoint_snapper: Topology-aware metric endpoint snapper.
    :param snap_tolerance_m: Maximum length kept when endpoints collapse.
    :return: ``(start_node, end_node, length_m)``, or None when the segment is unusable.

    Example::
        In: _snap_road_endpoints(coords, (0, False, False), snapper, 2.0)
        Out: ((19.94, 50.06), (19.95, 50.07), 142.3)
    """
    start_node = endpoint_snapper.snap(coordinates[0], topology_group)
    end_node = endpoint_snapper.snap(coordinates[-1], topology_group)
    segment_length_meters = line_length_meters(coordinates)

    # Ignore tiny loops created when both endpoints collapse to one snapped node.
    if start_node == end_node and segment_length_meters <= snap_tolerance_m:
        return None

    return start_node, end_node, segment_length_meters


def _build_common_edge_data(
    road_attributes: dict[str, Any],
    base_id: str,
    road_name: str,
    segment_length_meters: float,
    topology_group: TopologyGroup,
) -> EdgeData:
    """
    Build attributes shared by both directed representations of a segment.

    :param road_attributes: Mapping-like road-segment attributes.
    :param base_id: Stable base-segment identifier.
    :param road_name: Human-readable road name.
    :param segment_length_meters: Physical segment length in meters.
    :param topology_group: Topology group of the segment.
    :return: Shared graph-edge attribute dictionary.

    Example::
        In: _build_common_edge_data(attrs, "seg_0", "Main St", 120.0, (0, False, False))
        Out: {"base_id": "seg_0", "length_m": 120.0, ...}
    """
    return {
        "base_id": base_id,
        "source_id": _normalize_text(road_attributes.get("source_id", "")),
        "length_m": float(segment_length_meters),
        "road_token": _get_road_token(road_attributes),
        "original_name": road_name,
        "topology_group": topology_group,
    }


def _add_bidirectional_segment_edges(
    network_graph: nx.MultiDiGraph,
    start_node: GraphNode,
    end_node: GraphNode,
    road_geometry: LineString,
    coordinates: list[Coordinate],
    common_edge_data: EdgeData,
    road_name: str,
    oneway_direction: str,
) -> tuple[int, int]:
    """
    Insert forward and reverse directed edges for one road segment.

    Illegal directions remain in the graph as wrong-way fallbacks.

    :param network_graph: Directed road multigraph being built.
    :param start_node: Snapped start node of the segment.
    :param end_node: Snapped end node of the segment.
    :param road_geometry: Forward-oriented LineString geometry.
    :param coordinates: Forward-oriented coordinate sequence.
    :param common_edge_data: Attributes shared by both directions.
    :param road_name: Human-readable road name.
    :param oneway_direction: ``forward``, ``reverse``, or ``both``.
    :return: NetworkX keys for the forward and reverse edges.

    Example::
        In: _add_bidirectional_segment_edges(graph, u, v, geom, coords, data, "Main St", "both")
        Out: (0, 0)
    """
    reverse_coordinates = list(reversed(coordinates))

    forward_edge_data = _build_directional_edge_data(common_edge_data, road_name, road_geometry, coordinates)
    reverse_edge_data = _build_directional_edge_data(
        common_edge_data, road_name, LineString(reverse_coordinates), reverse_coordinates
    )

    # Both directions remain in the graph; illegal ones are wrong-way fallbacks.
    forward_edge_key = _add_directional_edge(
        network_graph, start_node, end_node, forward_edge_data, oneway_direction in {"forward", "both"}
    )
    reverse_edge_key = _add_directional_edge(
        network_graph, end_node, start_node, reverse_edge_data, oneway_direction in {"reverse", "both"}
    )
    return forward_edge_key, reverse_edge_key


def _append_required_segment(
    required_segments: list[RequiredSegment],
    *,
    base_id: str,
    start_node: GraphNode,
    end_node: GraphNode,
    is_bidirectional: bool,
    is_reverse_oneway: bool,
    segment_length_meters: float,
    forward_edge_key: int,
    reverse_edge_key: int,
    road_name: str,
) -> None:
    """
    Append required-segment metadata used by the Rural Postman solver.

    :param required_segments: Mutable list collecting required-segment metadata.
    :param base_id: Stable base-segment identifier.
    :param start_node: Snapped start node of the segment.
    :param end_node: Snapped end node of the segment.
    :param is_bidirectional: Whether both directions are legally allowed.
    :param is_reverse_oneway: Whether only the reverse direction is legal.
    :param segment_length_meters: Physical segment length in meters.
    :param forward_edge_key: NetworkX key of the forward directed edge.
    :param reverse_edge_key: NetworkX key of the reverse directed edge.
    :param road_name: Human-readable road name.
    :return: None.

    Example::
        In: _append_required_segment(required_segments, base_id="seg_0", ...)
        Out: None
    """
    required_segments.append(
        {
            "base_id": base_id,
            "u": start_node,
            "v": end_node,
            "is_twoway": is_bidirectional,
            "is_oneway_rev": is_reverse_oneway,
            "length_m": float(segment_length_meters),
            "key_fwd": forward_edge_key,
            "key_rev": reverse_edge_key,
            "name": road_name,
        }
    )


def _add_road_segment_to_graph(
    network_graph: nx.MultiDiGraph,
    required_segments: list[RequiredSegment],
    road_row: Any,
    endpoint_snapper: MetricSpatialSnapper,
    config: RoutingConfig,
) -> None:
    """
    Add one cleaned road segment to the directed multigraph.

    Orchestrates a single-row update:

    1. Snap endpoints and skip tiny collapsed loops.
    2. Build shared edge attributes and oneway metadata.
    3. Insert forward / reverse directed edges.
    4. Collect required-segment metadata when the row is obligatory.

    :param network_graph: Directed road multigraph being built.
    :param required_segments: Mutable list collecting required-segment metadata.
    :param road_row: Cleaned GeoDataFrame row for one road segment.
    :param endpoint_snapper: Topology-aware metric endpoint snapper.
    :param config: Graph construction and endpoint-snapping configuration.
    :return: None.

    Example::
        In: _add_road_segment_to_graph(graph, required_segments, row, snapper, CFG)
        Out: None
    """
    road_geometry = road_row.geometry
    coordinates = [_as_coordinate(point) for point in road_geometry.coords]
    if len(coordinates) < 2:
        return

    road_attributes = cast(dict[str, Any], road_row.to_dict())
    topology_group = _resolve_topology_group(road_attributes)

    snapped_endpoints = _snap_road_endpoints(
        coordinates, topology_group, endpoint_snapper, config.endpoint_snap_tolerance_m
    )
    if snapped_endpoints is None:
        return

    start_node, end_node, segment_length_meters = snapped_endpoints

    base_id = _normalize_text(road_attributes.get("base_id", "")) or (
        f"anon_{len(required_segments)}_{network_graph.number_of_edges()}"
    )
    road_name = _normalize_text(road_attributes.get("name", ""), "Unnamed road")

    # OSM oneway semantics decide which directions are legal.
    oneway_direction = _parse_oneway_direction(
        road_attributes.get("oneway", ""),
        road_attributes.get("junction", ""),
        road_attributes.get("highway", ""),
    )

    common_edge_data = _build_common_edge_data(
        road_attributes, base_id, road_name, segment_length_meters, topology_group
    )
    forward_edge_key, reverse_edge_key = _add_bidirectional_segment_edges(
        network_graph,
        start_node,
        end_node,
        road_geometry,
        coordinates,
        common_edge_data,
        road_name,
        oneway_direction,
    )

    # Collect required-segment metadata for the Rural Postman solver.
    if _is_truthy(road_attributes.get("obligatory", "0")):
        _append_required_segment(
            required_segments,
            base_id=base_id,
            start_node=start_node,
            end_node=end_node,
            is_bidirectional=oneway_direction == "both",
            is_reverse_oneway=oneway_direction == "reverse",
            segment_length_meters=segment_length_meters,
            forward_edge_key=forward_edge_key,
            reverse_edge_key=reverse_edge_key,
            road_name=road_name,
        )


def build_network_graphs(
    geodataframe: gpd.GeoDataFrame, config: RoutingConfig = CFG
) -> tuple[nx.MultiDiGraph, list[RequiredSegment]]:
    """
    Build a directed road multigraph and collect required route segments.

    Orchestrates graph construction:

    1. Create a topology-aware metric endpoint snapper.
    2. Process cleaned road rows in stable order.
    3. For each segment, snap endpoints and add forward / reverse directed edges.
    4. Collect required-segment metadata for the Rural Postman solver.

    OSM ``oneway`` semantics determine legal travel; the opposite direction is
    retained as a penalized ``wrong_way`` fallback.

    :param geodataframe: Cleaned and noded road-segment GeoDataFrame.
    :param config: Graph construction and endpoint-snapping configuration.
    :return: Directed MultiDiGraph and required-segment metadata.

    Example::
        In: build_network_graphs(cleaned_geodataframe, CFG)
        Out: (network_graph, required_segments)
    """
    logger.info("2. Building road graph...")
    start_time = time.time()

    # Snap endpoints in a local metric CRS so distance thresholds are meaningful.
    metric_crs = _estimate_metric_crs(geodataframe)
    endpoint_snapper = MetricSpatialSnapper(
        geodataframe.crs,
        metric_crs,
        config.endpoint_snap_tolerance_m,
        config.cross_level_endpoint_snap_tolerance_m,
    )

    network_graph = nx.MultiDiGraph()
    required_segments: list[RequiredSegment] = []

    source_rows = _sorted_road_rows(geodataframe)
    for _, road_row in tqdm(source_rows, total=len(source_rows), desc="Building graph"):
        _add_road_segment_to_graph(network_graph, required_segments, road_row, endpoint_snapper, config)

    required_distance_km = sum(segment["length_m"] for segment in required_segments) / 1000.0
    elapsed_time_seconds = time.time() - start_time

    logger.info(
        "   Nodes: %d, edges: %d",
        network_graph.number_of_nodes(),
        network_graph.number_of_edges(),
    )
    logger.info(
        "   Required segments: %d (%.2f km), %.1f s.",
        len(required_segments),
        required_distance_km,
        elapsed_time_seconds,
    )

    return network_graph, required_segments
