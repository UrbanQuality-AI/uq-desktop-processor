"""
GPX loading, geodesic distance, position interpolation, and EXIF GPS writing.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import gpxpy
import piexif

from uq_desktop_processor.image_processing.gpx_frame_extractor.models import GpxPoint


def haversine_distance(
    latitude1: float,
    longitude1: float,
    latitude2: float,
    longitude2: float,
) -> float:
    """
    Compute the great-circle distance between two GPS coordinates.

    :param latitude1: Latitude of the first point in decimal degrees.
    :param longitude1: Longitude of the first point in decimal degrees.
    :param latitude2: Latitude of the second point in decimal degrees.
    :param longitude2: Longitude of the second point in decimal degrees.
    :return: Distance in meters.

    Example::
        In: haversine_distance(52.23, 21.01, 52.24, 21.02)
        Out: ~1300.0
    """
    # Mean Earth radius; enough accuracy for meter-scale track sampling
    earth_radius_meters = 6_371_000.0

    latitude1_radians = math.radians(latitude1)
    latitude2_radians = math.radians(latitude2)
    delta_latitude_radians = math.radians(latitude2 - latitude1)
    delta_longitude_radians = math.radians(longitude2 - longitude1)

    haversine_component = (
        math.sin(delta_latitude_radians / 2.0) ** 2
        + math.cos(latitude1_radians) * math.cos(latitude2_radians) * math.sin(delta_longitude_radians / 2.0) ** 2
    )

    return (
        2.0
        * earth_radius_meters
        * math.atan2(
            math.sqrt(haversine_component),
            math.sqrt(1.0 - haversine_component),
        )
    )


def _to_degrees_minutes_seconds_rational(
    coordinate: float,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """
    Convert a decimal degree coordinate into EXIF DMS rational triples.

    :param coordinate: Latitude or longitude in decimal degrees.
    :return: ``((degrees, 1), (minutes, 1), (seconds_numerator, seconds_denominator))``.

    Example::
        In: _to_degrees_minutes_seconds_rational(52.23)
        Out: ((52, 1), (13, 1), (480000, 10000))
    """
    coordinate = abs(coordinate)
    degrees = int(coordinate)
    minutes = int((coordinate - degrees) * 60)
    seconds = round(
        (coordinate - degrees - minutes / 60.0) * 3600.0,
        4,
    )

    return (
        (degrees, 1),
        (minutes, 1),
        (int(seconds * 10_000), 10_000),
    )


def add_exif_gps(
    file_path: Path | str,
    latitude: float,
    longitude: float,
    elevation: float | None,
    timestamp: datetime,
) -> None:
    """
    Write GPS geotags into an existing JPEG file via EXIF.

    piexif exceptions are propagated so callers can decide how to handle failures.

    :param file_path: Path to the JPEG file to update in place.
    :param latitude: Latitude in decimal degrees.
    :param longitude: Longitude in decimal degrees.
    :param elevation: Elevation in meters, or None to omit altitude tags.
    :param timestamp: Datetime used for GPS date/time stamps.
    :raises Exception: Propagates piexif or I/O failures from EXIF writing.

    Example::
        In: add_exif_gps('frame.jpg', 52.23, 21.01, 120.0, datetime(2026, 1, 1, 12, 0))
        Out: None (file updated on disk)
    """
    file_path = Path(file_path)

    # EXIF GPS IFD expects DMS rationals plus hemisphere refs
    gps_exif_data: dict[int, Any] = {
        piexif.GPSIFD.GPSLatitudeRef: "N" if latitude >= 0 else "S",
        piexif.GPSIFD.GPSLatitude: _to_degrees_minutes_seconds_rational(latitude),
        piexif.GPSIFD.GPSLongitudeRef: "E" if longitude >= 0 else "W",
        piexif.GPSIFD.GPSLongitude: _to_degrees_minutes_seconds_rational(longitude),
        piexif.GPSIFD.GPSDateStamp: timestamp.strftime("%Y:%m:%d"),
        piexif.GPSIFD.GPSTimeStamp: (
            (timestamp.hour, 1),
            (timestamp.minute, 1),
            (
                int(timestamp.second * 100 + timestamp.microsecond / 10_000),
                100,
            ),
        ),
    }

    # Altitude is optional; 0 = above sea level, 1 = below
    if elevation is not None:
        gps_exif_data[piexif.GPSIFD.GPSAltitudeRef] = 0 if elevation >= 0 else 1
        gps_exif_data[piexif.GPSIFD.GPSAltitude] = (
            int(abs(elevation) * 100),
            100,
        )

    exif_bytes = piexif.dump({"GPS": gps_exif_data})
    piexif.insert(exif_bytes, str(file_path))


def load_gpx_points(
    gpx_path: Path | str,
    *,
    time_offset_hours: float = 0.0,
    min_year: int = 2020,
) -> list[GpxPoint]:
    """
    Load and clean GPX track points for later interpolation.

    Drops points without timestamps and points older than ``min_year``. Aware
    timestamps are converted to UTC and then stored as naive datetimes before
    applying ``time_offset_hours``. Segment identity is preserved.

    :param gpx_path: Path to a GPX file.
    :param time_offset_hours: Hours added to every retained timestamp.
    :param min_year: Minimum accepted timestamp year.
    :return: Time-sorted list of cleaned ``GpxPoint`` values.
    :raises FileNotFoundError: If the GPX file does not exist.
    :raises ValueError: If no valid timestamped points remain.

    Example::
        In: load_gpx_points('track.gpx', time_offset_hours=2.0)
        Out: [GpxPoint(...), GpxPoint(...), ...]
    """
    gpx_path = Path(gpx_path)

    if not gpx_path.exists():
        raise FileNotFoundError(f"GPX file not found: {gpx_path}")

    with gpx_path.open("r", encoding="utf-8") as gpx_file:
        gpx_data = gpxpy.parse(gpx_file)

    time_offset = timedelta(hours=time_offset_hours)
    points: list[GpxPoint] = []

    # Keep segment_id so later interpolation never crosses track breaks
    segment_id = 0
    for track in gpx_data.tracks:
        for segment in track.segments:
            for point in segment.points:
                if point.time is None:
                    continue
                if point.time.year < min_year:
                    continue

                point_time = point.time

                # Normalize to naive UTC first, then apply the caller offset
                if point_time.tzinfo is not None:
                    point_time = point_time.astimezone(UTC).replace(tzinfo=None)
                else:
                    point_time = point_time.replace(tzinfo=None)

                point_time += time_offset

                points.append(
                    GpxPoint(
                        time=point_time,
                        latitude=point.latitude,
                        longitude=point.longitude,
                        elevation=point.elevation,
                        segment_id=segment_id,
                    )
                )
            segment_id += 1

    if not points:
        raise ValueError("GPX file contains no valid points with timestamps.")

    # Sort globally for overlap checks; segment_id still guards interpolation
    points.sort(key=lambda gpx_point: gpx_point.time)
    return points


def _interpolate_optional_float(
    start_value: float | None,
    end_value: float | None,
    fraction: float,
) -> float | None:
    """
    Linearly interpolate optional numeric values.

    :param start_value: Value at the segment start, or None.
    :param end_value: Value at the segment end, or None.
    :param fraction: Interpolation factor clamped by the caller to ``[0, 1]``.
    :return: Interpolated value, or None if either endpoint is missing.

    Example::
        In: _interpolate_optional_float(10.0, 20.0, 0.5)
        Out: 15.0
    """
    if start_value is None or end_value is None:
        return None
    return start_value + fraction * (end_value - start_value)


def _interpolate_between_gpx_points(
    start_point: GpxPoint,
    end_point: GpxPoint,
    target_time: datetime,
) -> GpxPoint:
    """
    Interpolate a GPX point between two endpoints at a target time.

    :param start_point: Segment start point.
    :param end_point: Segment end point.
    :param target_time: Timestamp to interpolate to.
    :return: Interpolated ``GpxPoint`` (or ``start_point`` when the span is empty).

    Example::
        In: _interpolate_between_gpx_points(start_point, end_point, midpoint)
        Out: GpxPoint halfway between the two endpoints
    """
    total_seconds = (end_point.time - start_point.time).total_seconds()
    if total_seconds <= 0:
        return start_point

    # Clamp in case target_time sits slightly outside the edge
    fraction = (target_time - start_point.time).total_seconds() / total_seconds
    fraction = max(0.0, min(1.0, fraction))

    return GpxPoint(
        time=target_time,
        latitude=(start_point.latitude + fraction * (end_point.latitude - start_point.latitude)),
        longitude=(start_point.longitude + fraction * (end_point.longitude - start_point.longitude)),
        elevation=_interpolate_optional_float(
            start_point.elevation,
            end_point.elevation,
            fraction,
        ),
        segment_id=start_point.segment_id,
    )


def _find_position_at_time(
    gpx_points: list[GpxPoint],
    target_time: datetime,
    *,
    max_gap_seconds: float | None = None,
) -> tuple[float, float, float | None] | None:
    """
    Resolve a GPS position for an exact timestamp by segment-local interpolation.

    Does not clamp times outside the GPX range to endpoints and does not
    interpolate across segment boundaries or oversized time gaps.

    :param gpx_points: Cleaned, time-sortable GPX points.
    :param target_time: Timestamp to locate.
    :param max_gap_seconds: Optional maximum allowed gap between bracketing points.
    :return: ``(latitude, longitude, elevation)`` or None when unresolved.

    Example::
        In: _find_position_at_time(gpx_points, target_time, max_gap_seconds=15.0)
        Out: (52.23, 21.01, 120.0)
    """
    if not gpx_points:
        return None

    # Exact hits avoid unnecessary interpolation
    for gpx_point in gpx_points:
        if gpx_point.time == target_time:
            return gpx_point.latitude, gpx_point.longitude, gpx_point.elevation

    # Search only inside one segment at a time
    segments: dict[int, list[GpxPoint]] = {}
    for gpx_point in gpx_points:
        segments.setdefault(gpx_point.segment_id, []).append(gpx_point)

    for segment_points in segments.values():
        segment_points.sort(key=lambda segment_point: segment_point.time)
        if not (segment_points[0].time <= target_time <= segment_points[-1].time):
            continue

        for start_point, end_point in zip(
            segment_points,
            segment_points[1:],
            strict=False,
        ):
            if not (start_point.time <= target_time <= end_point.time):
                continue

            gap_seconds = (end_point.time - start_point.time).total_seconds()
            if gap_seconds <= 0:
                return (
                    start_point.latitude,
                    start_point.longitude,
                    start_point.elevation,
                )
            # Refuse to invent motion across large GPS dropouts
            if max_gap_seconds is not None and gap_seconds > max_gap_seconds:
                return None

            interpolated_point = _interpolate_between_gpx_points(
                start_point,
                end_point,
                target_time,
            )
            return (
                interpolated_point.latitude,
                interpolated_point.longitude,
                interpolated_point.elevation,
            )

    return None
