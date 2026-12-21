"""
Prepare GPX track edges: group segments, filter motion, clip to video time.
"""

from __future__ import annotations

from datetime import datetime

from uq_desktop_processor.image_processing.gpx_frame_extractor.config import ExtractionConfig
from uq_desktop_processor.image_processing.gpx_frame_extractor.gps import (
    _interpolate_between_gpx_points,
    haversine_distance,
)
from uq_desktop_processor.image_processing.gpx_frame_extractor.models import GpxPoint


def _speed_limits_meters_per_second(
    config: ExtractionConfig,
) -> tuple[float, float | None]:
    """
    Convert configured km/h speed limits to m/s.

    :param config: Extraction configuration with km/h speed fields.
    :return: ``(min_speed_mps, max_speed_mps_or_none)``.

    Example::
        In: _speed_limits_meters_per_second(config)
        Out: (1.0, 83.333...)
    """
    min_speed = config.min_speed_kilometers_per_hour / 3.6
    max_speed = None if config.max_speed_kilometers_per_hour is None else config.max_speed_kilometers_per_hour / 3.6
    return min_speed, max_speed


def _ordered_gpx_segments(
    gpx_points: list[GpxPoint],
) -> list[list[GpxPoint]]:
    """
    Group points by segment and return segments ordered by start time.

    Each returned segment list is also sorted by point time.

    :param gpx_points: Cleaned GPX points that may span multiple segments.
    :return: Ordered list of per-segment point lists.

    Example::
        In: _ordered_gpx_segments(gpx_points)
        Out: [[GpxPoint(...), ...], [GpxPoint(...), ...]]
    """
    # Group first so adjacent edges never cross segment boundaries
    segments: dict[int, list[GpxPoint]] = {}
    for gpx_point in gpx_points:
        segments.setdefault(gpx_point.segment_id, []).append(gpx_point)

    ordered_segments = sorted(
        segments.values(),
        key=lambda segment: min(segment_point.time for segment_point in segment),
    )
    # Sort points inside each segment for stable edge iteration
    for segment_points in ordered_segments:
        segment_points.sort(key=lambda segment_point: segment_point.time)
    return ordered_segments


def _edge_overlaps_video(
    start_point: GpxPoint,
    end_point: GpxPoint,
    video_start: datetime,
    video_end: datetime,
) -> bool:
    """
    Return True when a GPX edge overlaps the video time window.

    :param start_point: Edge start GPX point.
    :param end_point: Edge end GPX point.
    :param video_start: Synchronized video start datetime.
    :param video_end: Synchronized video end datetime.
    :return: True if the edge intersects ``[video_start, video_end]``.

    Example::
        In: _edge_overlaps_video(p1, p2, video_start, video_end)
        Out: True
    """
    return not (end_point.time <= video_start or start_point.time >= video_end)


def _edge_duration_and_distance(
    start_point: GpxPoint,
    end_point: GpxPoint,
) -> tuple[float, float] | None:
    """
    Compute raw edge duration and geodesic distance.

    :param start_point: Edge start GPX point.
    :param end_point: Edge end GPX point.
    :return: ``(delta_seconds, distance_meters)`` or None if duration is invalid.

    Example::
        In: _edge_duration_and_distance(p1, p2)
        Out: (2.5, 8.1)
    """
    delta_seconds = (end_point.time - start_point.time).total_seconds()
    if delta_seconds <= 0:
        return None

    distance_meters = haversine_distance(
        start_point.latitude,
        start_point.longitude,
        end_point.latitude,
        end_point.longitude,
    )
    return delta_seconds, distance_meters


def _passes_motion_filters(
    *,
    delta_seconds: float,
    distance_meters: float,
    min_speed_meters_per_second: float,
    max_speed_meters_per_second: float | None,
    config: ExtractionConfig,
) -> bool:
    """
    Return True when edge duration, speed, and length pass config filters.

    :param delta_seconds: Edge duration in seconds.
    :param distance_meters: Edge length in meters.
    :param min_speed_meters_per_second: Minimum accepted edge speed.
    :param max_speed_meters_per_second: Maximum accepted edge speed, or None.
    :param config: Extraction configuration with gap/distance thresholds.
    :return: True if the edge should be kept for clipping/sampling.

    Example::
        In: _passes_motion_filters(delta_seconds=2.0, distance_meters=10.0, min_speed_meters_per_second=1.0, max_speed_meters_per_second=80.0, config=config)
        Out: True
    """
    # Drop GPS noise: long gaps, standing still, impossible speeds, tiny jumps
    speed = distance_meters / delta_seconds
    if delta_seconds > config.max_gpx_gap_seconds:
        return False
    if speed < min_speed_meters_per_second:
        return False
    if max_speed_meters_per_second is not None and speed > max_speed_meters_per_second:
        return False
    if distance_meters < config.min_segment_distance_meters:
        return False
    return True


def _is_usable_gpx_edge(
    *,
    start_point: GpxPoint,
    end_point: GpxPoint,
    video_start: datetime,
    video_end: datetime,
    min_speed_meters_per_second: float,
    max_speed_meters_per_second: float | None,
    config: ExtractionConfig,
) -> bool:
    """
    Return True when a raw GPX edge overlaps the video and passes filters.

    :param start_point: Edge start GPX point.
    :param end_point: Edge end GPX point.
    :param video_start: Synchronized video start datetime.
    :param video_end: Synchronized video end datetime.
    :param min_speed_meters_per_second: Minimum accepted edge speed.
    :param max_speed_meters_per_second: Maximum accepted edge speed, or None.
    :param config: Extraction configuration with gap/distance thresholds.
    :return: True if the edge should be used for target sampling.

    Example::
        In: _is_usable_gpx_edge(start_point=p1, end_point=p2, video_start=start, video_end=end, min_speed_meters_per_second=1.0, max_speed_meters_per_second=80.0, config=config)
        Out: True
    """
    # Cheap reject before computing distance/speed
    if not _edge_overlaps_video(
        start_point,
        end_point,
        video_start,
        video_end,
    ):
        return False

    metrics = _edge_duration_and_distance(start_point, end_point)
    if metrics is None:
        return False

    delta_seconds, distance_meters = metrics
    return _passes_motion_filters(
        delta_seconds=delta_seconds,
        distance_meters=distance_meters,
        min_speed_meters_per_second=min_speed_meters_per_second,
        max_speed_meters_per_second=max_speed_meters_per_second,
        config=config,
    )


def _endpoint_at_time(
    start_point: GpxPoint,
    end_point: GpxPoint,
    target_time: datetime,
) -> GpxPoint:
    """
    Return an edge endpoint, interpolating when ``target_time`` is interior.

    :param start_point: Edge start GPX point.
    :param end_point: Edge end GPX point.
    :param target_time: Desired timestamp on the edge.
    :return: Existing endpoint or an interpolated point.

    Example::
        In: _endpoint_at_time(p1, p2, clipped_start_time)
        Out: GpxPoint(...)
    """
    if target_time == start_point.time:
        return start_point
    if target_time == end_point.time:
        return end_point
    return _interpolate_between_gpx_points(
        start_point,
        end_point,
        target_time,
    )


def _clip_gpx_edge_to_video(
    start_point: GpxPoint,
    end_point: GpxPoint,
    video_start: datetime,
    video_end: datetime,
) -> tuple[GpxPoint, GpxPoint, float] | None:
    """
    Clip one GPX edge to the video time window.

    Interpolates endpoints when the raw edge only partially overlaps the video.

    :param start_point: Edge start GPX point.
    :param end_point: Edge end GPX point.
    :param video_start: Synchronized video start datetime.
    :param video_end: Synchronized video end datetime.
    :return: ``(clipped_start, clipped_end, distance_meters)`` or None.

    Example::
        In: _clip_gpx_edge_to_video(p1, p2, video_start, video_end)
        Out: (GpxPoint(...), GpxPoint(...), 12.4)
    """
    # Restrict the edge exactly to the video timeline
    clipped_start_time = max(start_point.time, video_start)
    clipped_end_time = min(end_point.time, video_end)
    if clipped_end_time <= clipped_start_time:
        return None

    clipped_start = _endpoint_at_time(
        start_point,
        end_point,
        clipped_start_time,
    )
    clipped_end = _endpoint_at_time(
        start_point,
        end_point,
        clipped_end_time,
    )

    if (clipped_end.time - clipped_start.time).total_seconds() <= 0:
        return None

    # Distance after clipping becomes the sampling domain for this edge
    segment_distance = haversine_distance(
        clipped_start.latitude,
        clipped_start.longitude,
        clipped_end.latitude,
        clipped_end.longitude,
    )
    if segment_distance <= 0:
        return None

    return clipped_start, clipped_end, segment_distance
