"""
Container for GPX paths and polylines returned by rural-postman route generation.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EulerRoutesResult:
    """
    Output directory, GPX paths, WGS84 polylines, and optional RPP distance stats.

    ``polylines_wgs84`` has one entry per solved connected component.
    Vertices are stored as ``(longitude, latitude)``.

    :ivar output_dir: Resolved directory that received the exported GPX files.
    :ivar gpx_paths: One GPX path per successfully solved connected component.
    :ivar polylines_wgs84: Map polylines aligned with ``gpx_paths``, as ``(lon, lat)``.
    :ivar total_distance_m: Sum of solver total distances across components.
    :ivar required_distance_m: Sum of required-segment distances across components.
    :ivar transit_distance_m: Sum of transit/deadhead distances across components.

    Example::
        In: EulerRoutesResult(output_dir=Path("routes"), gpx_paths=(Path("routes/route_1.gpx"),))
        Out: EulerRoutesResult with empty polylines and zero distance totals
    """

    output_dir: Path
    gpx_paths: tuple[Path, ...] = field(default_factory=tuple)
    polylines_wgs84: tuple[tuple[tuple[float, float], ...], ...] = field(default_factory=tuple)
    total_distance_m: float = 0.0
    required_distance_m: float = 0.0
    transit_distance_m: float = 0.0
