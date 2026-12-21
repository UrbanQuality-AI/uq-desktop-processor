"""Topology-aware metric endpoint snapping for road-graph construction."""

import math
from typing import Any

from pyproj import Transformer

from ..osm import TopologyGroup

type GraphNode = tuple[float, float]
type SnapCandidate = tuple[GraphNode, float, float, TopologyGroup]


class MetricSpatialSnapper:
    """
    Snap geographic endpoints using metric distances and topology awareness.

    Endpoints within the same topology group may use the full snapping tolerance.
    Different topology levels, bridges, or tunnels are merged only when nearly
    identical. The nearest valid endpoint is selected deterministically.

    Example::
        In: MetricSpatialSnapper("EPSG:4326", "EPSG:2180", 2.5)
        Out: MetricSpatialSnapper instance
    """

    def __init__(
        self,
        source_crs: Any,
        metric_crs: Any,
        tolerance_meters: float,
        cross_level_tolerance_meters: float = 0.35,
    ) -> None:
        """
        Initialize the topology-aware metric endpoint snapper.

        :param source_crs: CRS used by incoming geographic coordinates.
        :param metric_crs: Metric CRS used for distance calculations.
        :param tolerance_meters: Maximum snapping distance within one topology group.
        :param cross_level_tolerance_meters: Maximum distance between different groups.
        :return: None.

        Example::
            In: MetricSpatialSnapper("EPSG:4326", "EPSG:2180", 2.5)
            Out: snapper with empty spatial grid
        """
        self.tolerance_meters = max(0.0, float(tolerance_meters))
        self.cross_level_tolerance_meters = max(0.0, float(cross_level_tolerance_meters))
        self.coordinate_transformer = Transformer.from_crs(source_crs, metric_crs, always_xy=True)
        # Spatial hash of already registered endpoints for local neighbor search.
        self.spatial_grid: dict[tuple[int, int], list[SnapCandidate]] = {}

    def _get_allowed_snap_distance(
        self, first_topology_group: TopologyGroup, second_topology_group: TopologyGroup
    ) -> float:
        """
        Return the maximum snapping distance for two topology groups.

        :param first_topology_group: Topology group of the incoming endpoint.
        :param second_topology_group: Topology group of an existing endpoint.
        :return: Allowed snapping distance in meters.
        """
        # Same topology may snap farther; bridges / tunnels / layers stay stricter.
        if first_topology_group == second_topology_group:
            return self.tolerance_meters
        return min(self.tolerance_meters, self.cross_level_tolerance_meters)

    def _find_nearest_compatible_endpoint(
        self,
        metric_x: float,
        metric_y: float,
        grid_x: int,
        grid_y: int,
        topology_group: TopologyGroup,
    ) -> GraphNode | None:
        """
        Find the nearest already registered endpoint compatible with a topology group.

        Searches the current spatial-grid cell and its immediate neighbors. Equal
        distances are broken deterministically by coordinate order.

        :param metric_x: Endpoint easting in the metric CRS.
        :param metric_y: Endpoint northing in the metric CRS.
        :param grid_x: Spatial-grid column of the endpoint.
        :param grid_y: Spatial-grid row of the endpoint.
        :param topology_group: Topology group of the incoming endpoint.
        :return: Compatible canonical point, or None when none is close enough.

        Example::
            In: snapper._find_nearest_compatible_endpoint(x, y, gx, gy, (0, False, False))
            Out: (19.94, 50.06)
        """
        best_distance_meters: float | None = None
        best_point: GraphNode | None = None

        # Search only the current spatial-grid cell and its immediate neighbors.
        for offset_x in (-1, 0, 1):
            for offset_y in (-1, 0, 1):
                grid_cell = (grid_x + offset_x, grid_y + offset_y)

                for (
                    existing_point,
                    existing_x,
                    existing_y,
                    existing_topology_group,
                ) in self.spatial_grid.get(grid_cell, []):
                    distance_meters = math.hypot(metric_x - existing_x, metric_y - existing_y)
                    allowed_distance_meters = self._get_allowed_snap_distance(topology_group, existing_topology_group)

                    if distance_meters > allowed_distance_meters + 1e-9:
                        continue

                    # Coordinates provide deterministic tie-breaking at equal distance.
                    if (
                        best_distance_meters is None
                        or distance_meters < best_distance_meters - 1e-15
                        or (
                            abs(distance_meters - best_distance_meters) <= 1e-15
                            and best_point is not None
                            and existing_point < best_point
                        )
                    ):
                        best_distance_meters = distance_meters
                        best_point = existing_point

        return best_point

    def _register_endpoint(
        self,
        longitude: float,
        latitude: float,
        metric_x: float,
        metric_y: float,
        grid_x: int,
        grid_y: int,
        topology_group: TopologyGroup,
    ) -> GraphNode:
        """
        Register a new canonical graph endpoint in the spatial grid.

        :param longitude: Geographic longitude of the endpoint.
        :param latitude: Geographic latitude of the endpoint.
        :param metric_x: Endpoint easting in the metric CRS.
        :param metric_y: Endpoint northing in the metric CRS.
        :param grid_x: Spatial-grid column of the endpoint.
        :param grid_y: Spatial-grid row of the endpoint.
        :param topology_group: Topology group stored with the endpoint.
        :return: Newly registered canonical ``(longitude, latitude)`` point.

        Example::
            In: snapper._register_endpoint(19.94, 50.06, mx, my, gx, gy, (0, False, False))
            Out: (19.94, 50.06)
        """
        canonical_point: GraphNode = (float(longitude), float(latitude))
        self.spatial_grid.setdefault((grid_x, grid_y), []).append((canonical_point, metric_x, metric_y, topology_group))
        return canonical_point

    def snap(
        self, longitude_latitude: tuple[float, float], topology_group: TopologyGroup = (0, False, False)
    ) -> GraphNode:
        """
        Snap an endpoint to the nearest compatible canonical graph coordinate.

        Projects the coordinate to metric space, searches neighboring grid cells
        for a compatible endpoint, and registers a new canonical point when none
        is close enough.

        :param longitude_latitude: ``(longitude, latitude)`` coordinate pair.
        :param topology_group: ``(layer, is_bridge, is_tunnel)`` identifier.
        :return: Canonical ``(longitude, latitude)`` graph coordinate.

        Example::
            In: snapper.snap((19.94, 50.06), (0, False, False))
            Out: (19.94, 50.06)
        """
        longitude, latitude = longitude_latitude
        metric_x, metric_y = self.coordinate_transformer.transform(longitude, latitude)

        # Grid cell size matches the within-group snapping tolerance.
        cell_size_meters = max(0.01, self.tolerance_meters)
        grid_x = math.floor(metric_x / cell_size_meters)
        grid_y = math.floor(metric_y / cell_size_meters)

        best_point = self._find_nearest_compatible_endpoint(metric_x, metric_y, grid_x, grid_y, topology_group)
        if best_point is not None:
            return best_point

        # No compatible neighbor found; register a new canonical endpoint.
        return self._register_endpoint(longitude, latitude, metric_x, metric_y, grid_x, grid_y, topology_group)
