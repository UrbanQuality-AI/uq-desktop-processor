"""Route export utilities for GPX track files."""

import logging
import xml.etree.ElementTree as ElementTree
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any
from xml.dom import minidom

logger = logging.getLogger(__name__)

type GraphNode = Hashable
type RoutePoint = tuple[float, float]
type RouteEdge = tuple[GraphNode, GraphNode, dict[str, Any]]


def export_gpx(route_circuit: Sequence[RouteEdge], output_gpx_path: str | Path) -> list[RoutePoint]:
    """
    Export a route circuit to a GPX track file.

    Consecutive edge coordinates are flattened into one ordered sequence of
    latitude/longitude points. Duplicate points at shared edge boundaries are
    removed before generating the GPX document.

    :param route_circuit: Ordered sequence of directed route edges.
    :param output_gpx_path: Destination path for the generated GPX file.
    :return: Ordered list of ``(latitude, longitude)`` route points.

    Example::
        In: export_gpx(route_circuit, "route.gpx")
        Out: [(50.123, 19.456), (50.124, 19.457), ...]
    """
    logger.info("4. Saving GPX route...")

    route_points: list[RoutePoint] = []

    for start_node, end_node, edge_data in route_circuit:
        raw_coordinates = edge_data.get("coords")
        edge_coordinates: list[Any]

        # Fall back to geometry coordinates, then graph endpoints.
        if raw_coordinates:
            edge_coordinates = list(raw_coordinates)
        else:
            edge_geometry = edge_data.get("geometry")
            if edge_geometry is not None:
                edge_coordinates = list(edge_geometry.coords)
            else:
                edge_coordinates = [start_node, end_node]

        for coordinate in edge_coordinates:
            longitude = float(coordinate[0])
            latitude = float(coordinate[1])
            route_point = latitude, longitude

            last = route_points[-1] if route_points else None
            if last is None or abs(last[0] - route_point[0]) > 1e-8 or abs(last[1] - route_point[1]) > 1e-8:
                route_points.append(route_point)

    # GPX 1.1 requires this exact official namespace URI (scheme must be http).
    gpx_namespace = f"{'http'}://www.topografix.com/GPX/1/1"
    gpx_root = ElementTree.Element("gpx", version="1.1", creator="Route planner", xmlns=gpx_namespace)
    track_element = ElementTree.SubElement(gpx_root, "trk")
    ElementTree.SubElement(track_element, "name").text = "Route"
    track_segment = ElementTree.SubElement(track_element, "trkseg")

    for latitude, longitude in route_points:
        ElementTree.SubElement(track_segment, "trkpt", lat=str(latitude), lon=str(longitude))

    formatted_gpx = minidom.parseString(ElementTree.tostring(gpx_root)).toprettyxml(indent="  ")

    Path(output_gpx_path).write_text(formatted_gpx, encoding="utf-8")
    logger.info("   Saved: %s", output_gpx_path)

    return route_points
