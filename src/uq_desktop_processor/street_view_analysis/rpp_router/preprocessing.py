"""GeoJSON preprocessing utilities for cleaning line geometries and creating true intersection nodes."""

import logging
import time
from pathlib import Path
from typing import Any, cast

import geopandas as gpd
from shapely.geometry import LineString, Point
from shapely.ops import substring

from .config import CFG, RoutingConfig
from .geometry import _estimate_metric_crs, _extract_intersection_points, _extract_line_geometries
from .osm import _get_topology_group
from .progress import tqdm

logger = logging.getLogger(__name__)


def _warn_if_snap_tolerance_below_junction(config: RoutingConfig) -> None:
    """
    Warn when endpoint snapping may leave T-junction cuts disconnected.

    :param config: Geometry cleaning and endpoint-snapping configuration.
    :return: None.

    Example::
        In: _warn_if_snap_tolerance_below_junction(CFG)
        Out: None
    """
    # Warn when noding may create cuts that endpoint snapping cannot reconnect.
    if config.endpoint_snap_tolerance_m + 1e-9 < config.near_junction_tolerance_m:
        logger.warning(
            "   Warning: endpoint snap tolerance is smaller than near-junction "
            "tolerance. A T-junction may be cut but remain disconnected."
        )


def _load_geojson_wgs84(input_path: str | Path) -> gpd.GeoDataFrame:
    """
    Load a GeoJSON road network and normalize it to WGS84.

    :param input_path: Path to the source GeoJSON file.
    :return: Source GeoDataFrame in ``EPSG:4326``.

    Example::
        In: _load_geojson_wgs84("roads.geojson")
        Out: GeoDataFrame in EPSG:4326
    """
    source_geodataframe = gpd.read_file(input_path)

    # GeoJSON is normally WGS84; normalize explicitly before geometric processing.
    if source_geodataframe.crs is None:
        return source_geodataframe.set_crs("EPSG:4326")
    if source_geodataframe.crs.to_epsg() != 4326:
        return source_geodataframe.to_crs("EPSG:4326")
    return source_geodataframe


def _empty_cleaned_geodataframe(source_geodataframe: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Build an empty cleaned GeoDataFrame that preserves expected columns.

    :param source_geodataframe: Original source GeoDataFrame.
    :return: Empty GeoDataFrame with cleaning/noding columns in ``EPSG:4326``.

    Example::
        In: _empty_cleaned_geodataframe(source_geodataframe)
        Out: empty GeoDataFrame with geometry column
    """
    columns = list(dict.fromkeys([*source_geodataframe.columns, "source_id", "_topology_group", "base_id"]))
    return gpd.GeoDataFrame(columns=columns, geometry="geometry", crs="EPSG:4326")


def _build_cleaned_line_geodataframe(source_geodataframe: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Explode source features into individual valid LineString rows.

    Multipart geometries are flattened, degenerate fragments are dropped, and
    each surviving part receives a ``source_id`` plus topology-group metadata.

    :param source_geodataframe: Source road GeoDataFrame in ``EPSG:4326``.
    :return: Cleaned line GeoDataFrame, possibly empty.

    Example::
        In: _build_cleaned_line_geodataframe(source_geodataframe)
        Out: GeoDataFrame of cleaned LineString parts
    """
    cleaned_rows: list[dict[str, Any]] = []

    # Split multipart features into individual valid LineStrings.
    for source_index, source_row in source_geodataframe.iterrows():
        source_attributes = cast(dict[str, Any], source_row.to_dict())
        for part_index, line_geometry in enumerate(_extract_line_geometries(source_row.geometry)):
            # Drop degenerate fragments that cannot become graph edges.
            if line_geometry.length <= 1e-10 or len(line_geometry.coords) < 2:
                continue

            cleaned_row = dict(source_attributes)
            cleaned_row["geometry"] = line_geometry
            cleaned_row["source_id"] = f"src_{source_index}_{part_index}"
            cleaned_row["_topology_group"] = _get_topology_group(source_attributes)
            cleaned_rows.append(cleaned_row)

    # Keep a well-formed empty GeoDataFrame when the input has no usable lines.
    if not cleaned_rows:
        return _empty_cleaned_geodataframe(source_geodataframe)

    return gpd.GeoDataFrame(cleaned_rows, geometry="geometry", crs="EPSG:4326")


def _collect_exact_intersection_cuts(
    current_geometry: LineString,
    candidate_geometry: LineString,
    is_same_topology_level: bool,
) -> list[float]:
    """
    Collect cut distances from exact intersections with one candidate line.

    Interior crossings are accepted only within the same topology level.
    Shared endpoints may still create cuts across topology levels.

    :param current_geometry: Metric LineString being noded.
    :param candidate_geometry: Nearby candidate LineString.
    :param is_same_topology_level: Whether both lines share a topology group.
    :return: Cut distances in meters from the start of ``current_geometry``.

    Example::
        In: _collect_exact_intersection_cuts(line_a, line_b, True)
        Out: [12.4, 48.1]
    """
    cut_distances_m: list[float] = []

    try:
        intersection_geometry = current_geometry.intersection(candidate_geometry)

        current_coordinates = list(current_geometry.coords)
        candidate_coordinates = list(candidate_geometry.coords)
        all_endpoints = (
            Point(current_coordinates[0]),
            Point(current_coordinates[-1]),
            Point(candidate_coordinates[0]),
            Point(candidate_coordinates[-1]),
        )

        for intersection_point in _extract_intersection_points(intersection_geometry):
            touches_endpoint = any(intersection_point.distance(endpoint) <= 0.05 for endpoint in all_endpoints)

            # Different topology levels may meet only at shared endpoints.
            if not is_same_topology_level and not touches_endpoint:
                continue

            # Ignore cuts that fall on the line's own endpoints.
            cut_distance_m = float(current_geometry.project(intersection_point))
            if 1e-5 < cut_distance_m < current_geometry.length - 1e-5:
                cut_distances_m.append(cut_distance_m)

    except (AttributeError, RuntimeError, TypeError, ValueError):
        # Invalid or numerically unstable pairs must not abort preprocessing.
        pass

    return cut_distances_m


def _collect_near_junction_cuts(
    current_geometry: LineString,
    candidate_geometry: LineString,
    junction_tolerance_m: float,
) -> list[float]:
    """
    Collect cut distances from near T-junctions with one candidate line.

    A candidate endpoint that nearly touches the current line creates a cut
    when the projected point still lies within the junction tolerance.

    :param current_geometry: Metric LineString being noded.
    :param candidate_geometry: Nearby candidate LineString.
    :param junction_tolerance_m: Maximum endpoint-to-line distance in meters.
    :return: Cut distances in meters from the start of ``current_geometry``.

    Example::
        In: _collect_near_junction_cuts(line_a, line_b, 2.0)
        Out: [35.0]
    """
    cut_distances_m: list[float] = []

    if junction_tolerance_m <= 0.0:
        return cut_distances_m

    candidate_coordinates = list(candidate_geometry.coords)
    for endpoint_coordinates in (candidate_coordinates[0], candidate_coordinates[-1]):
        candidate_endpoint = Point(endpoint_coordinates)

        if current_geometry.distance(candidate_endpoint) > junction_tolerance_m + 1e-9:
            continue

        cut_distance_m = float(current_geometry.project(candidate_endpoint))
        endpoint_margin_m = junction_tolerance_m * 0.25

        # Keep cuts away from the current line's own endpoints.
        if not (endpoint_margin_m < cut_distance_m < current_geometry.length - endpoint_margin_m):
            continue

        # Confirm the projected point is still within the junction tolerance.
        projected_point = current_geometry.interpolate(cut_distance_m)
        if projected_point.distance(candidate_endpoint) <= junction_tolerance_m + 1e-9:
            cut_distances_m.append(cut_distance_m)

    return cut_distances_m


def _merge_nearby_cut_distances(cut_distances_m: list[float], merge_tolerance_m: float = 0.05) -> list[float]:
    """
    Merge cut distances that represent the same physical junction.

    :param cut_distances_m: Unsorted cut distances along a line.
    :param merge_tolerance_m: Maximum gap treated as one junction.
    :return: Sorted unique cut distances.

    Example::
        In: _merge_nearby_cut_distances([10.0, 10.02, 40.0])
        Out: [10.0, 40.0]
    """
    # Merge cut locations that represent the same physical junction.
    cut_distances_m.sort()
    unique_cut_distances_m: list[float] = []

    for cut_distance_m in cut_distances_m:
        if not unique_cut_distances_m or abs(cut_distance_m - unique_cut_distances_m[-1]) > merge_tolerance_m:
            unique_cut_distances_m.append(cut_distance_m)

    return unique_cut_distances_m


def _collect_cut_distances_for_line(
    current_row: Any,
    current_geometry: LineString,
    metric_geodataframe: gpd.GeoDataFrame,
    geometry_indices: list[Any],
    geometry_index: Any,
    spatial_index: Any,
    junction_tolerance_m: float,
) -> list[float]:
    """
    Collect and merge all cut distances for one metric source line.

    Exact intersections are evaluated first, then near T-junctions. Interior
    crossings connect only within the same topology level, while endpoint-to-line
    connections may cross levels.

    :param current_row: Metric GeoDataFrame row being noded.
    :param current_geometry: Metric LineString geometry of the row.
    :param metric_geodataframe: Full road network in a metric CRS.
    :param geometry_indices: Ordered GeoDataFrame index values.
    :param geometry_index: Index of the current row.
    :param spatial_index: Spatial index of ``metric_geodataframe``.
    :param junction_tolerance_m: Near T-junction tolerance in meters.
    :return: Merged cut distances along the current line.

    Example::
        In: _collect_cut_distances_for_line(...)
        Out: [12.4, 48.1]
    """
    # Collect cut positions along the current line in meters from its start.
    cut_distances_m: list[float] = []
    search_geometry = current_geometry.buffer(max(0.01, junction_tolerance_m))
    candidate_positions = (
        spatial_index.query(search_geometry, predicate="intersects")
        if spatial_index is not None
        else range(len(geometry_indices))
    )

    for candidate_position in candidate_positions:
        candidate_index = geometry_indices[int(candidate_position)]
        if candidate_index == geometry_index:
            continue

        candidate_row = metric_geodataframe.loc[candidate_index]
        candidate_geometry = candidate_row.geometry

        if candidate_geometry is None or not isinstance(candidate_geometry, LineString) or candidate_geometry.is_empty:
            continue

        is_same_topology_level = current_row["_topology_group"] == candidate_row["_topology_group"]

        # Exact geometric intersections first.
        cut_distances_m.extend(
            _collect_exact_intersection_cuts(current_geometry, candidate_geometry, is_same_topology_level)
        )

        # Near T-junctions: another road's endpoint almost touches this line.
        cut_distances_m.extend(_collect_near_junction_cuts(current_geometry, candidate_geometry, junction_tolerance_m))

    return _merge_nearby_cut_distances(cut_distances_m)


def _split_line_at_cut_distances(
    current_row: Any,
    current_geometry: LineString,
    unique_cut_distances_m: list[float],
    segment_serial_number: int,
) -> tuple[list[dict[str, Any]], int]:
    """
    Split one metric line into atomic segment rows between consecutive cuts.

    :param current_row: Metric source row providing attributes.
    :param current_geometry: Metric LineString to split.
    :param unique_cut_distances_m: Sorted unique cut distances in meters.
    :param segment_serial_number: Next ``base_id`` serial number to assign.
    :return: Created segment rows and the updated serial number.

    Example::
        In: _split_line_at_cut_distances(row, line, [10.0], 0)
        Out: ([segment_row_0, segment_row_1], 2)
    """
    noded_rows: list[dict[str, Any]] = []
    segment_boundaries_m = [0.0, *unique_cut_distances_m, float(current_geometry.length)]

    # Split the source line into atomic segments between consecutive cuts.
    for start_distance_m, end_distance_m in zip(segment_boundaries_m, segment_boundaries_m[1:], strict=False):
        if end_distance_m - start_distance_m <= 0.05:
            continue

        segment_geometry = substring(current_geometry, start_distance_m, end_distance_m)

        if (
            not isinstance(segment_geometry, LineString)
            or segment_geometry.is_empty
            or len(segment_geometry.coords) < 2
        ):
            continue

        noded_row = cast(dict[str, Any], current_row.to_dict())
        noded_row["geometry"] = segment_geometry
        noded_row["base_id"] = f"seg_{segment_serial_number}"

        noded_rows.append(noded_row)
        segment_serial_number += 1

    return noded_rows, segment_serial_number


def _node_road_intersections(cleaned_geodataframe: gpd.GeoDataFrame, config: RoutingConfig) -> gpd.GeoDataFrame:
    """
    Split cleaned road lines at intersections and near T-junctions.

    Distance operations run in a local metric CRS. The returned GeoDataFrame is
    converted back to ``EPSG:4326`` for the rest of the routing pipeline.

    :param cleaned_geodataframe: Cleaned line GeoDataFrame in ``EPSG:4326``.
    :param config: Intersection-noding configuration.
    :return: Noded atomic segments in ``EPSG:4326``.

    Example::
        In: _node_road_intersections(cleaned_geodataframe, CFG)
        Out: GeoDataFrame of noded road segments
    """
    # Meter-based distances are required for junction tolerances and cut merging.
    metric_crs = _estimate_metric_crs(cleaned_geodataframe)
    metric_geodataframe = cleaned_geodataframe.to_crs(metric_crs)

    spatial_index = metric_geodataframe.sindex
    geometry_indices = list(metric_geodataframe.index)
    junction_tolerance_m = max(0.0, config.near_junction_tolerance_m)

    noded_rows: list[dict[str, Any]] = []
    segment_serial_number = 0

    # Interior crossings connect only within the same topology level, while
    # endpoint-to-line connections may cross levels, e.g. at the end of a bridge.
    for geometry_index in tqdm(geometry_indices, desc="Noding intersections", total=len(geometry_indices)):
        current_row = metric_geodataframe.loc[geometry_index]
        current_geometry = current_row.geometry

        if (
            current_geometry is None
            or not isinstance(current_geometry, LineString)
            or current_geometry.is_empty
            or current_geometry.length <= 1e-6
        ):
            continue

        unique_cut_distances_m = _collect_cut_distances_for_line(
            current_row,
            current_geometry,
            metric_geodataframe,
            geometry_indices,
            geometry_index,
            spatial_index,
            junction_tolerance_m,
        )

        segment_rows, segment_serial_number = _split_line_at_cut_distances(
            current_row, current_geometry, unique_cut_distances_m, segment_serial_number
        )
        noded_rows.extend(segment_rows)

    # Preserve an active geometry column even when noding produces no segments.
    noded_metric_geodataframe = gpd.GeoDataFrame(
        noded_rows, columns=metric_geodataframe.columns, geometry="geometry", crs=metric_crs
    )

    # Return geographic coordinates for the rest of the routing pipeline.
    return noded_metric_geodataframe.to_crs("EPSG:4326")


def clean_and_node_geojson(input_path: str | Path, config: RoutingConfig = CFG) -> gpd.GeoDataFrame:
    """
    Load, clean, and node a GeoJSON road network into atomic line segments.

    Orchestrates the preprocessing pipeline:

    1. Warn when snap and junction tolerances may leave cuts disconnected.
    2. Load the GeoJSON and normalize it to WGS84.
    3. Explode multipart features into cleaned LineString parts with topology metadata.
    4. Optionally split those lines at exact intersections and near T-junctions.

    :param input_path: Path to the source GeoJSON file.
    :param config: Geometry cleaning and intersection-noding configuration.
    :return: Cleaned GeoDataFrame containing atomic road segments in EPSG:4326.

    Example::
        In: clean_and_node_geojson("roads.geojson", CFG)
        Out: GeoDataFrame containing cleaned and noded road segments
    """
    logger.info("1. Preparing road network...")
    start_time = time.time()

    _warn_if_snap_tolerance_below_junction(config)
    source_geodataframe = _load_geojson_wgs84(input_path)
    cleaned_geodataframe = _build_cleaned_line_geodataframe(source_geodataframe)

    if cleaned_geodataframe.empty:
        return cleaned_geodataframe

    # Without intersection noding, every cleaned source line is one base segment.
    if not config.node_intersections:
        cleaned_geodataframe["base_id"] = [f"seg_{index}" for index in range(len(cleaned_geodataframe))]
        logger.info(
            "   Prepared %d segments (intersection noding disabled).",
            len(cleaned_geodataframe),
        )
        return cleaned_geodataframe

    noded_geodataframe = _node_road_intersections(cleaned_geodataframe, config)

    elapsed_time_seconds = time.time() - start_time
    logger.info(
        "   Source lines: %d, segments after noding: %d (%.1f s).",
        len(cleaned_geodataframe),
        len(noded_geodataframe),
        elapsed_time_seconds,
    )

    return noded_geodataframe
