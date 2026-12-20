"""
Sample distance-interval frame targets from GPX edges clipped to video time.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from uq_desktop_processor.image_processing.gpx_frame_extractor.config import ExtractionConfig
from uq_desktop_processor.image_processing.gpx_frame_extractor.gps import (
    _find_position_at_time,
    _interpolate_between_gpx_points,
)
from uq_desktop_processor.image_processing.gpx_frame_extractor.gpx_edges import (
    _clip_gpx_edge_to_video,
    _is_usable_gpx_edge,
    _ordered_gpx_segments,
    _speed_limits_meters_per_second,
)
from uq_desktop_processor.image_processing.gpx_frame_extractor.models import FrameTarget, GpxPoint


def _first_frame_target(
    *,
    video_start: datetime,
    gpx_points: list[GpxPoint],
    config: ExtractionConfig,
) -> FrameTarget | None:
    """
    Build the optional 0 m target at video start, if a GPS fix exists.

    :param video_start: Synchronized start datetime of the video.
    :param gpx_points: Cleaned GPX points used for position lookup.
    :param config: Extraction configuration controlling first-frame inclusion.
    :return: ``FrameTarget`` at distance 0 m, or None when disabled/unavailable.

    Example::
        In: _first_frame_target(video_start=start, gpx_points=points, config=config)
        Out: FrameTarget(frame_index=0, distance_meters=0.0, ...)
    """
    if not config.include_first_frame:
        return None

    # 0 m means video start, only if GPS is available at that instant
    position = _find_position_at_time(
        gpx_points,
        video_start,
        max_gap_seconds=config.max_gpx_gap_seconds,
    )
    if position is None:
        return None

    latitude, longitude, elevation = position
    return FrameTarget(
        frame_index=0,
        offset_seconds=0.0,
        latitude=latitude,
        longitude=longitude,
        elevation=elevation,
        distance_meters=0.0,
        time=video_start,
    )


def _should_append_target(
    *,
    targets: list[FrameTarget],
    target_time: datetime,
    target_frame: int,
    config: ExtractionConfig,
) -> bool:
    """
    Return True when the candidate target is strictly newer than the last one.

    Comparison uses timestamp or frame index depending on ``frame_selection_mode``.

    :param targets: Targets collected so far.
    :param target_time: Candidate absolute timestamp.
    :param target_frame: Candidate estimated frame index.
    :param config: Extraction configuration selecting comparison mode.
    :return: True if the candidate should be appended.

    Example::
        In: _should_append_target(targets=targets, target_time=t, target_frame=120, config=config)
        Out: True
    """
    # Avoid duplicates / non-monotonic targets in the chosen selection mode
    if not targets:
        return True
    if config.frame_selection_mode == "timestamp":
        return target_time > targets[-1].time
    return target_frame > targets[-1].frame_index


def _frame_target_at_distance(
    *,
    clipped_start: GpxPoint,
    clipped_end: GpxPoint,
    target_distance: float,
    segment_start_distance: float,
    segment_distance: float,
    video_start: datetime,
    duration_seconds: float,
    frames_per_second: float,
    total_frames: int,
) -> FrameTarget | None:
    """
    Build one frame target at a cumulative distance along a clipped edge.

    :param clipped_start: Clipped edge start point.
    :param clipped_end: Clipped edge end point.
    :param target_distance: Cumulative distance where the target should fire.
    :param segment_start_distance: Cumulative distance at clipped edge start.
    :param segment_distance: Length of the clipped edge in meters.
    :param video_start: Synchronized video start datetime.
    :param duration_seconds: Estimated video duration in seconds.
    :param frames_per_second: Video FPS used to derive frame indexes.
    :param total_frames: Total number of frames in the video.
    :return: ``FrameTarget`` when inside the video window, otherwise None.

    Example::
        In: _frame_target_at_distance(clipped_start=a, clipped_end=b, target_distance=10, segment_start_distance=0, segment_distance=20, video_start=start, duration_seconds=60, frames_per_second=30, total_frames=1800)
        Out: FrameTarget(distance_meters=10.0, ...)
    """
    # Map cumulative distance back onto this clipped edge
    fraction = (target_distance - segment_start_distance) / segment_distance
    fraction = max(0.0, min(1.0, fraction))

    clipped_delta_seconds = (clipped_end.time - clipped_start.time).total_seconds()
    target_time = clipped_start.time + timedelta(seconds=fraction * clipped_delta_seconds)
    offset_seconds = (target_time - video_start).total_seconds()
    if not (0.0 <= offset_seconds <= duration_seconds):
        return None

    # Frame index is only an estimate; timestamp mode may refine it later
    target_frame = min(
        int(round(offset_seconds * frames_per_second)),
        total_frames - 1,
    )
    target_point = _interpolate_between_gpx_points(
        clipped_start,
        clipped_end,
        target_time,
    )
    return FrameTarget(
        frame_index=target_frame,
        offset_seconds=offset_seconds,
        latitude=target_point.latitude,
        longitude=target_point.longitude,
        elevation=target_point.elevation,
        distance_meters=target_distance,
        time=target_time,
    )


def _append_interval_targets(
    *,
    targets: list[FrameTarget],
    clipped_start: GpxPoint,
    clipped_end: GpxPoint,
    segment_distance: float,
    segment_start_distance: float,
    segment_end_distance: float,
    last_trigger_distance: float,
    video_start: datetime,
    duration_seconds: float,
    frames_per_second: float,
    total_frames: int,
    config: ExtractionConfig,
) -> float:
    """
    Sample interval targets along one clipped edge.

    Mutates ``targets`` in place by appending accepted ``FrameTarget`` values.

    :param targets: Accumulator list of planned targets.
    :param clipped_start: Clipped edge start point.
    :param clipped_end: Clipped edge end point.
    :param segment_distance: Length of the clipped edge in meters.
    :param segment_start_distance: Cumulative distance at clipped edge start.
    :param segment_end_distance: Cumulative distance at clipped edge end.
    :param last_trigger_distance: Distance of the last accepted interval trigger.
    :param video_start: Synchronized video start datetime.
    :param duration_seconds: Estimated video duration in seconds.
    :param frames_per_second: Video FPS used to derive frame indexes.
    :param total_frames: Total number of frames in the video.
    :param config: Extraction configuration with interval and selection mode.
    :return: Updated ``last_trigger_distance`` after processing the edge.

    Example::
        In: _append_interval_targets(targets=targets, clipped_start=a, clipped_end=b, segment_distance=20, segment_start_distance=0, segment_end_distance=20, last_trigger_distance=0, video_start=start, duration_seconds=60, frames_per_second=30, total_frames=1800, config=config)
        Out: 20.0
    """
    # Fire once every interval_meters along the cumulative track distance
    while last_trigger_distance + config.interval_meters <= segment_end_distance:
        target_distance = last_trigger_distance + config.interval_meters
        candidate = _frame_target_at_distance(
            clipped_start=clipped_start,
            clipped_end=clipped_end,
            target_distance=target_distance,
            segment_start_distance=segment_start_distance,
            segment_distance=segment_distance,
            video_start=video_start,
            duration_seconds=duration_seconds,
            frames_per_second=frames_per_second,
            total_frames=total_frames,
        )
        if candidate is not None and _should_append_target(
            targets=targets,
            target_time=candidate.time,
            target_frame=candidate.frame_index,
            config=config,
        ):
            targets.append(candidate)

        last_trigger_distance = target_distance

    return last_trigger_distance


def _process_gpx_edge(
    *,
    start_point: GpxPoint,
    end_point: GpxPoint,
    video_start: datetime,
    video_end: datetime,
    min_speed: float,
    max_speed: float | None,
    cumulative_distance: float,
    last_trigger_distance: float,
    targets: list[FrameTarget],
    duration_seconds: float,
    frames_per_second: float,
    total_frames: int,
    config: ExtractionConfig,
) -> tuple[float, float]:
    """
    Filter, clip, and sample one GPX edge into the target accumulator.

    :param start_point: Edge start GPX point.
    :param end_point: Edge end GPX point.
    :param video_start: Synchronized video start datetime.
    :param video_end: Synchronized video end datetime.
    :param min_speed: Minimum accepted edge speed in m/s.
    :param max_speed: Maximum accepted edge speed in m/s, or None.
    :param cumulative_distance: Travelled distance before this edge.
    :param last_trigger_distance: Distance of the last accepted interval trigger.
    :param targets: Accumulator list of planned targets.
    :param duration_seconds: Estimated video duration in seconds.
    :param frames_per_second: Video FPS used to derive frame indexes.
    :param total_frames: Total number of frames in the video.
    :param config: Extraction configuration.
    :return: Updated ``(cumulative_distance, last_trigger_distance)``.

    Example::
        In: _process_gpx_edge(start_point=p1, end_point=p2, video_start=start, video_end=end, min_speed=1.0, max_speed=80.0, cumulative_distance=0.0, last_trigger_distance=0.0, targets=targets, duration_seconds=60, frames_per_second=30, total_frames=1800, config=config)
        Out: (12.4, 10.0)
    """
    # Filter first, then clip, then sample — keep distance state unchanged on skip
    if not _is_usable_gpx_edge(
        start_point=start_point,
        end_point=end_point,
        video_start=video_start,
        video_end=video_end,
        min_speed_meters_per_second=min_speed,
        max_speed_meters_per_second=max_speed,
        config=config,
    ):
        return cumulative_distance, last_trigger_distance

    clipped = _clip_gpx_edge_to_video(
        start_point,
        end_point,
        video_start,
        video_end,
    )
    if clipped is None:
        return cumulative_distance, last_trigger_distance

    clipped_start, clipped_end, segment_distance = clipped
    segment_start_distance = cumulative_distance
    segment_end_distance = cumulative_distance + segment_distance

    last_trigger_distance = _append_interval_targets(
        targets=targets,
        clipped_start=clipped_start,
        clipped_end=clipped_end,
        segment_distance=segment_distance,
        segment_start_distance=segment_start_distance,
        segment_end_distance=segment_end_distance,
        last_trigger_distance=last_trigger_distance,
        video_start=video_start,
        duration_seconds=duration_seconds,
        frames_per_second=frames_per_second,
        total_frames=total_frames,
        config=config,
    )
    return segment_end_distance, last_trigger_distance


def build_frame_targets(
    *,
    video_start: datetime,
    duration_seconds: float,
    frames_per_second: float,
    total_frames: int,
    gpx_points: list[GpxPoint],
    config: ExtractionConfig,
) -> tuple[list[FrameTarget], float]:
    """
    Compute which frames should be saved for one video from a GPX track.

    GPX edges are clipped exactly to the video time window so distance 0 m means
    the start of the video, not the start of the nearest GPX segment. Slow, fast,
    short, or large-gap edges are filtered out before sampling by interval.

    :param video_start: Synchronized start datetime of the video.
    :param duration_seconds: Estimated video duration in seconds.
    :param frames_per_second: Video FPS used to derive frame indexes.
    :param total_frames: Total number of frames in the video.
    :param gpx_points: Cleaned GPX points covering the relevant time range.
    :param config: Extraction settings (interval, speed filters, modes).
    :return: ``(targets, travelled_distance_meters)`` for the video window.

    Example::
        In: build_frame_targets(video_start=start, duration_seconds=60, frames_per_second=30, total_frames=1800, gpx_points=points, config=config)
        Out: ([FrameTarget(...), ...], 245.0)
    """
    video_end = video_start + timedelta(seconds=duration_seconds)
    targets: list[FrameTarget] = []

    # Optional anchor at video start (distance 0 m)
    first_target = _first_frame_target(
        video_start=video_start,
        gpx_points=gpx_points,
        config=config,
    )
    if first_target is not None:
        targets.append(first_target)

    cumulative_distance = 0.0
    last_trigger_distance = 0.0
    min_speed, max_speed = _speed_limits_meters_per_second(config)

    # Walk every usable edge in time order and sample by distance
    for segment_points in _ordered_gpx_segments(gpx_points):
        for start_point, end_point in zip(segment_points, segment_points[1:], strict=False):
            cumulative_distance, last_trigger_distance = _process_gpx_edge(
                start_point=start_point,
                end_point=end_point,
                video_start=video_start,
                video_end=video_end,
                min_speed=min_speed,
                max_speed=max_speed,
                cumulative_distance=cumulative_distance,
                last_trigger_distance=last_trigger_distance,
                targets=targets,
                duration_seconds=duration_seconds,
                frames_per_second=frames_per_second,
                total_frames=total_frames,
                config=config,
            )

    return targets, cumulative_distance
