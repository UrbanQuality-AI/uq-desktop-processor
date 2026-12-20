"""Low-level geometry utilities for distance, bearing, intersections, and metric CRS handling."""

import math
from collections.abc import Sequence
from typing import Any, cast

import geopandas as gpd
from pyproj import CRS
from shapely.geometry import GeometryCollection, LineString, MultiLineString, MultiPoint, Point
from shapely.validation import make_valid

type Coordinate = tuple[float, float]
type MetricCRS = CRS | str
type GeometryLike = Any


def haversine_distance(first_point: Coordinate, second_point: Coordinate) -> float:
    """
    Calculate the great-circle distance between two geographic coordinates.

    Uses the haversine formula with a spherical Earth approximation. Coordinates
    are expected in ``(longitude, latitude)`` order and decimal degrees.

    :param first_point: First ``(longitude, latitude)`` coordinate pair.
    :param second_point: Second ``(longitude, latitude)`` coordinate pair.
    :return: Distance between the points in meters.

    Example::
        In: haversine_distance((19.94, 50.06), (19.95, 50.07))
        Out: distance in meters
    """
    first_longitude, first_latitude = first_point
    second_longitude, second_latitude = second_point
    # Mean Earth radius is accurate enough for local routing distances.
    earth_radius_meters = 6_371_000.0

    first_latitude_radians = math.radians(first_latitude)
    second_latitude_radians = math.radians(second_latitude)
    latitude_difference = math.radians(second_latitude - first_latitude)
    longitude_difference = math.radians(second_longitude - first_longitude)

    # Standard haversine central-angle formula.
    haversine_value = (
        math.sin(latitude_difference / 2.0) ** 2
        + math.cos(first_latitude_radians)
        * math.cos(second_latitude_radians)
        * math.sin(longitude_difference / 2.0) ** 2
    )

    # Clamp the complement for numerical stability near antipodal points.
    return (
        2.0 * earth_radius_meters * math.atan2(math.sqrt(haversine_value), math.sqrt(max(0.0, 1.0 - haversine_value)))
    )


def line_length_meters(coordinates: Sequence[Coordinate]) -> float:
    """
    Calculate the total geographic length of a coordinate sequence.

    Consecutive coordinates are measured with the haversine formula. A minimum
    length of 0.1 meters prevents zero-cost graph edges.

    :param coordinates: Ordered ``(longitude, latitude)`` coordinates.
    :return: Total line length in meters, with a minimum of 0.1 meters.

    Example::
        In: line_length_meters([(19.94, 50.06), (19.95, 50.07)])
        Out: line length in meters
    """
    # Sum great-circle segments between consecutive vertices.
    total_length_meters = sum(
        haversine_distance(first_point, second_point)
        for first_point, second_point in zip(coordinates, coordinates[1:], strict=False)
    )
    # Avoid zero-length edges that would break cost / Dijkstra logic.
    return max(0.1, total_length_meters)


def calculate_bearing(first_point: Coordinate, second_point: Coordinate) -> float:
    """
    Calculate an approximate local bearing between two geographic coordinates.

    The longitude difference is corrected using average latitude. The result is
    expressed in radians and is sufficient for local maneuver comparison.

    :param first_point: Starting ``(longitude, latitude)`` coordinate pair.
    :param second_point: Ending ``(longitude, latitude)`` coordinate pair.
    :return: Approximate bearing in radians.

    Example::
        In: calculate_bearing((19.94, 50.06), (19.95, 50.07))
        Out: bearing angle in radians
    """
    first_longitude, first_latitude = first_point
    second_longitude, second_latitude = second_point

    # Scale longitude by cos(latitude) for a local equirectangular approximation.
    average_latitude = math.radians((first_latitude + second_latitude) / 2.0)
    longitude_component = (second_longitude - first_longitude) * math.cos(average_latitude)
    latitude_component = second_latitude - first_latitude

    return math.atan2(longitude_component, latitude_component)


def angle_difference(first_bearing: float | None, second_bearing: float | None) -> float:
    """
    Calculate the smallest angular difference between two bearings.

    :param first_bearing: First bearing in radians, or None.
    :param second_bearing: Second bearing in radians, or None.
    :return: Smallest difference in radians, or 0 when either bearing is None.

    Example::
        In: angle_difference(0.0, math.pi / 2.0)
        Out: 1.570796...
    """
    # Missing bearings mean no turn penalty can be applied.
    if first_bearing is None or second_bearing is None:
        return 0.0

    # Wrap around 2π so 359° and 1° differ by 2°, not 358°.
    raw_difference = abs(first_bearing - second_bearing)
    return min(raw_difference, 2.0 * math.pi - raw_difference)


def _extract_line_geometries(geometry: GeometryLike | None) -> list[LineString]:
    """
    Extract valid LineString geometries from an arbitrary Shapely geometry.

    Invalid geometries are repaired first. MultiLineString and
    GeometryCollection inputs are recursively flattened.

    :param geometry: Shapely geometry to inspect.
    :return: Extracted LineString geometries.
    """
    if geometry is None or geometry.is_empty:
        return []

    # Repair invalid inputs before type checks so noding sees clean lines.
    if not geometry.is_valid:
        geometry = make_valid(geometry)

    if isinstance(geometry, LineString):
        return [geometry]

    if isinstance(geometry, MultiLineString):
        return [cast(LineString, part) for part in geometry.geoms]

    # Recursively flatten nested collections into individual LineStrings.
    if isinstance(geometry, GeometryCollection):
        return [line for child_geometry in geometry.geoms for line in _extract_line_geometries(child_geometry)]

    # Non-linear geometries (points, polygons) are irrelevant for road noding.
    return []


def _extract_intersection_points(intersection_geometry: GeometryLike | None) -> list[Point]:
    """
    Convert an intersection geometry into representative split points.

    Points are returned directly. Overlapping lines contribute their endpoints,
    while multipart geometries are processed recursively.

    :param intersection_geometry: Shapely intersection result.
    :return: Point geometries representing usable split locations.
    """
    if intersection_geometry is None or intersection_geometry.is_empty:
        return []

    if isinstance(intersection_geometry, Point):
        return [intersection_geometry]

    if isinstance(intersection_geometry, MultiPoint):
        return [cast(Point, part) for part in intersection_geometry.geoms]

    geometry_type = intersection_geometry.geom_type

    # Collinear overlap: use the shared segment endpoints as cut locations.
    if geometry_type in {"LineString", "LinearRing"}:
        coordinates = list(intersection_geometry.coords)
        return [Point(coordinates[0]), Point(coordinates[-1])] if coordinates else []

    # Recurse into multipart intersection results.
    if isinstance(intersection_geometry, MultiLineString | GeometryCollection):
        return [
            point
            for child_geometry in intersection_geometry.geoms
            for point in _extract_intersection_points(child_geometry)
        ]

    return []


def _estimate_metric_crs(geodataframe: gpd.GeoDataFrame) -> MetricCRS:
    """
    Estimate a suitable metric CRS for local geometry operations.

    GeoPandas UTM estimation is preferred for local metric accuracy. Web
    Mercator is used as a fallback when automatic estimation is unavailable.

    :param geodataframe: GeoDataFrame used to estimate the local projection.
    :return: Estimated metric CRS or ``EPSG:3857`` as a fallback.
    """
    try:
        # Prefer a local UTM zone so meter tolerances stay accurate.
        metric_crs = geodataframe.estimate_utm_crs()
        if metric_crs is not None:
            return metric_crs
    except (AttributeError, TypeError, ValueError, RuntimeError):
        # Keep preprocessing operational when CRS estimation cannot be performed.
        pass

    # Web Mercator is a serviceable worldwide meter fallback.
    return "EPSG:3857"
