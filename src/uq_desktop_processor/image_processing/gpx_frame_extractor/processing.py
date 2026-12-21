"""
Process a single video: build targets, extract frames, write JPEGs with GPS EXIF.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from uq_desktop_processor.image_processing.gpx_frame_extractor.config import ExtractionConfig
from uq_desktop_processor.image_processing.gpx_frame_extractor.gps import add_exif_gps
from uq_desktop_processor.image_processing.gpx_frame_extractor.models import (
    CancelCallback,
    FrameTarget,
    GpxPoint,
    LogCallback,
    ProgressCallback,
    ProgressEvent,
    SavedFrame,
    StartTimeProvider,
    VideoResult,
    _emit_log,
)
from uq_desktop_processor.image_processing.gpx_frame_extractor.targets import build_frame_targets
from uq_desktop_processor.image_processing.gpx_frame_extractor.video import (
    _build_output_filename,
    _estimate_video_duration_seconds,
    _output_dir_for_video,
    _read_frame_at_target,
    parse_start_time_from_filename,
)


def _resolve_output_dir(
    video_path: Path,
    config: ExtractionConfig,
    output_dir: Path | str | None,
) -> Path:
    """
    Resolve and create the output directory for one video.

    :param video_path: Source video path.
    :param config: Extraction configuration.
    :param output_dir: Optional override directory, or None to derive from config.
    :return: Existing or newly created output directory path.

    Example::
        In: _resolve_output_dir(Path('clip.mp4'), config, None)
        Out: Path('out/clip')
    """
    # Prefer explicit override; otherwise derive from output_subdir_mode
    resolved_output_dir = Path(output_dir) if output_dir is not None else _output_dir_for_video(video_path, config)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    return resolved_output_dir


def _resolve_video_start(
    video_path: Path,
    config: ExtractionConfig,
    start_time_provider: StartTimeProvider | None,
) -> datetime:
    """
    Resolve synchronized video start time from provider or file name.

    :param video_path: Source video path.
    :param config: Extraction configuration with offsets and filename rules.
    :param start_time_provider: Optional callable returning raw video start time.
    :return: Video start datetime after configured offsets.

    Example::
        In: _resolve_video_start(Path('20260823_160507.mp4'), config, None)
        Out: datetime(2026, 8, 23, 16, 5, 7)
    """
    # GUI/metadata can inject start time; otherwise parse the file name
    if start_time_provider is None:
        raw_start_time = parse_start_time_from_filename(
            video_path,
            regex=config.filename_datetime_regex,
            datetime_format=config.filename_datetime_format,
            group=config.filename_datetime_group,
        )
    else:
        raw_start_time = start_time_provider(video_path)

    # Apply coarse hour offset plus fine camera-clock drift
    return raw_start_time + timedelta(
        hours=config.video_time_offset_hours,
        seconds=config.camera_drift_seconds,
    )


def _mark_skipped(
    result: VideoResult,
    message: str,
    log_callback: LogCallback | None,
) -> VideoResult:
    """
    Mark a video result as skipped and emit the status message.

    :param result: Mutable video result to update.
    :param message: Human-readable skip reason.
    :param log_callback: Optional callable for status messages.
    :return: The same ``result`` instance after update.

    Example::
        In: _mark_skipped(result, 'Cannot open video: clip.mp4', print)
        Out: VideoResult(skipped=True, message='Cannot open video: clip.mp4', ...)
    """
    result.skipped = True
    result.message = message
    _emit_log(log_callback, message)
    return result


def _video_properties(
    video_capture: cv2.VideoCapture,
    video_start: datetime,
) -> tuple[float, int, float, datetime] | None:
    """
    Read FPS, frame count, duration, and video end from an open capture.

    :param video_capture: Opened OpenCV ``VideoCapture`` instance.
    :param video_start: Synchronized video start datetime.
    :return: ``(fps, total_frames, duration_seconds, video_end)`` or None if invalid.

    Example::
        In: _video_properties(cap, video_start)
        Out: (30.0, 900, 30.0, datetime(...))
    """
    frames_per_second = float(video_capture.get(cv2.CAP_PROP_FPS))
    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frames_per_second <= 0 or total_frames <= 0:
        return None

    duration_seconds = _estimate_video_duration_seconds(
        video_capture,
        frames_per_second=frames_per_second,
        total_frames=total_frames,
    )
    video_end = video_start + timedelta(seconds=duration_seconds)
    return frames_per_second, total_frames, duration_seconds, video_end


def _gpx_overlaps_video(
    gpx_points: list[GpxPoint],
    video_start: datetime,
    video_end: datetime,
) -> bool:
    """
    Return True when the GPX time range overlaps the video window.

    :param gpx_points: Cleaned, time-sorted GPX points.
    :param video_start: Synchronized video start datetime.
    :param video_end: Synchronized video end datetime.
    :return: False when the video lies completely outside the GPX range.

    Example::
        In: _gpx_overlaps_video(gpx_points, video_start, video_end)
        Out: True
    """
    return not (gpx_points[-1].time < video_start or gpx_points[0].time > video_end)


def _write_frame_jpeg(
    output_path: Path,
    frame: np.ndarray,
    jpeg_quality: int,
) -> bool:
    """
    Write one frame as a JPEG file.

    :param output_path: Destination JPEG path.
    :param frame: OpenCV BGR image array.
    :param jpeg_quality: JPEG quality in range 1..100.
    :return: True if OpenCV reported a successful write.

    Example::
        In: _write_frame_jpeg(Path('out.jpg'), frame, 95)
        Out: True
    """
    return bool(
        cv2.imwrite(
            str(output_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )
    )


def _attach_gps_exif(
    output_path: Path,
    target: FrameTarget,
    log_callback: LogCallback | None,
) -> None:
    """
    Write GPS EXIF tags for a saved frame, logging failures without raising.

    :param output_path: Saved JPEG path to update in place.
    :param target: Frame target providing coordinates and timestamp.
    :param log_callback: Optional callable for warning messages.

    Example::
        In: _attach_gps_exif(Path('out.jpg'), target, print)
        Out: None
    """
    # JPEG is already on disk; EXIF failure must not discard it
    try:
        add_exif_gps(
            file_path=output_path,
            latitude=target.latitude,
            longitude=target.longitude,
            elevation=target.elevation,
            timestamp=target.time,
        )
    except Exception as error:
        _emit_log(
            log_callback,
            (f"Warning: failed to write EXIF " f"for {output_path.name}: {error}"),
        )


def _save_target_frame(
    *,
    video_path: Path,
    output_dir: Path,
    video_capture: cv2.VideoCapture,
    target: FrameTarget,
    index: int,
    current_frame: int,
    config: ExtractionConfig,
    log_callback: LogCallback | None,
) -> tuple[SavedFrame | None, int]:
    """
    Read one target frame and save it with GPS EXIF when possible.

    :param video_path: Source video path.
    :param output_dir: Directory for the output JPEG.
    :param video_capture: Opened OpenCV ``VideoCapture`` instance.
    :param target: Planned frame target to extract.
    :param index: Zero-based index in the target sequence.
    :param current_frame: Current decode position in frame-index units.
    :param config: Extraction configuration.
    :param log_callback: Optional callable for status messages.
    :return: ``(saved_frame_or_none, updated_current_frame)``.

    Example::
        In: _save_target_frame(video_path=path, output_dir=out, video_capture=cap, target=target, index=0, current_frame=0, config=config, log_callback=None)
        Out: (SavedFrame(...), 451)
    """
    success, frame, current_frame, actual_frame_index = _read_frame_at_target(
        video_capture,
        target,
        config,
        current_frame,
    )
    if not success or frame is None:
        _emit_log(
            log_callback,
            (f"Failed to read frame for " f"{target.offset_seconds:.3f} s from {video_path.name}."),
        )
        return None, current_frame

    # Prefer the frame index actually decoded (better under VFR)
    actual_target = FrameTarget(
        frame_index=actual_frame_index,
        offset_seconds=target.offset_seconds,
        latitude=target.latitude,
        longitude=target.longitude,
        elevation=target.elevation,
        distance_meters=target.distance_meters,
        time=target.time,
    )
    filename = _build_output_filename(
        video_path=video_path,
        target=actual_target,
        index=index,
        template=config.output_filename_template,
    )
    output_path = output_dir / filename

    if not _write_frame_jpeg(output_path, frame, config.jpeg_quality):
        _emit_log(log_callback, f"Failed to save: {output_path}")
        return None, current_frame

    _attach_gps_exif(output_path, target, log_callback)
    return (
        SavedFrame(
            path=output_path,
            frame_index=actual_target.frame_index,
            offset_seconds=target.offset_seconds,
            distance_meters=target.distance_meters,
            latitude=target.latitude,
            longitude=target.longitude,
            elevation=target.elevation,
            time=target.time,
        ),
        current_frame,
    )


def _emit_progress(
    *,
    progress_callback: ProgressCallback | None,
    video_path: Path,
    index: int,
    total_targets: int,
    saved_frame: SavedFrame,
) -> None:
    """
    Emit a progress event for one successfully saved frame.

    :param progress_callback: Optional callable receiving ``ProgressEvent``.
    :param video_path: Source video path.
    :param index: Zero-based index of the target in the sequence.
    :param total_targets: Total number of planned targets.
    :param saved_frame: Metadata for the frame that was just saved.

    Example::
        In: _emit_progress(progress_callback=cb, video_path=path, index=0, total_targets=12, saved_frame=saved)
        Out: None
    """
    if progress_callback is None:
        return
    progress_callback(
        ProgressEvent(
            video_path=video_path,
            current=index + 1,
            total=total_targets,
            frame_index=saved_frame.frame_index,
            offset_seconds=saved_frame.offset_seconds,
            distance_meters=saved_frame.distance_meters,
            output_path=saved_frame.path,
        )
    )


def _extract_target_frames(
    *,
    video_path: Path,
    output_dir: Path,
    video_capture: cv2.VideoCapture,
    targets: list[FrameTarget],
    result: VideoResult,
    config: ExtractionConfig,
    log_callback: LogCallback | None,
    progress_callback: ProgressCallback | None,
    cancel_callback: CancelCallback | None,
) -> None:
    """
    Extract, save, and report progress for all planned frame targets.

    Mutates ``result`` in place (saved frames, cancelled flag, message).

    :param video_path: Source video path.
    :param output_dir: Directory for output JPEGs.
    :param video_capture: Opened OpenCV ``VideoCapture`` instance.
    :param targets: Planned frame targets to extract.
    :param result: Mutable video result accumulator.
    :param config: Extraction configuration.
    :param log_callback: Optional callable for status messages.
    :param progress_callback: Optional callable receiving progress events.
    :param cancel_callback: Optional callable returning True to stop early.

    Example::
        In: _extract_target_frames(video_path=path, output_dir=out, video_capture=cap, targets=targets, result=result, config=config, log_callback=None, progress_callback=None, cancel_callback=None)
        Out: None
    """
    current_frame = 0

    for index, target in enumerate(targets):
        # Cooperative cancel between frames (GUI stop button, etc.)
        if cancel_callback is not None and cancel_callback():
            result.cancelled = True
            result.message = "Cancelled by user."
            _emit_log(log_callback, result.message)
            return

        saved_frame, current_frame = _save_target_frame(
            video_path=video_path,
            output_dir=output_dir,
            video_capture=video_capture,
            target=target,
            index=index,
            current_frame=current_frame,
            config=config,
            log_callback=log_callback,
        )
        if saved_frame is None:
            continue

        result.saved_frames.append(saved_frame)
        _emit_progress(
            progress_callback=progress_callback,
            video_path=video_path,
            index=index,
            total_targets=len(targets),
            saved_frame=saved_frame,
        )

    if not result.cancelled:
        result.message = f"Saved {result.saved_count}/{result.targets_count} frames."
        _emit_log(log_callback, result.message)


def process_video(
    video_path: Path | str,
    gpx_points: list[GpxPoint],
    config: ExtractionConfig,
    *,
    output_dir: Path | str | None = None,
    start_time_provider: StartTimeProvider | None = None,
    log_callback: LogCallback | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> VideoResult:
    """
    Extract and save GPX-synchronized frames from one video file.

    Resolves the video start time from ``start_time_provider`` or from the file
    name, computes distance-interval targets, reads matching frames, writes JPEGs,
    and attaches GPS EXIF when possible. EXIF failures are logged but do not
    discard already-written images.

    :param video_path: Path to the source video.
    :param gpx_points: Cleaned GPX points used for synchronization.
    :param config: Extraction configuration.
    :param output_dir: Optional override for the video output directory.
    :param start_time_provider: Optional callable returning video start datetime.
    :param log_callback: Optional callable for status messages.
    :param progress_callback: Optional callable receiving ``ProgressEvent`` updates.
    :param cancel_callback: Optional callable returning True to stop early.
    :return: ``VideoResult`` describing skipped, cancelled, or completed work.

    Example::
        In: process_video('20260823_160507.mp4', gpx_points, config)
        Out: VideoResult(saved_frames=[...], targets_count=12, ...)
    """
    video_path = Path(video_path)
    output_dir = _resolve_output_dir(video_path, config, output_dir)
    result = VideoResult(video_path=video_path, output_dir=output_dir)

    # Synchronize the video clock before opening the capture
    video_start = _resolve_video_start(
        video_path,
        config,
        start_time_provider,
    )
    result.video_start = video_start

    video_capture = cv2.VideoCapture(str(video_path))
    if not video_capture.isOpened():
        return _mark_skipped(
            result,
            f"Cannot open video: {video_path}",
            log_callback,
        )

    try:
        properties = _video_properties(video_capture, video_start)
        if properties is None:
            return _mark_skipped(
                result,
                f"Invalid FPS or frame count: {video_path.name}",
                log_callback,
            )

        frames_per_second, total_frames, duration_seconds, video_end = properties
        result.video_end = video_end
        _emit_log(
            log_callback,
            (
                f"Processing: {video_path.name} | "
                f"{video_start} -> {video_end} | "
                f"{duration_seconds:.1f} s | {frames_per_second:.3f} FPS"
            ),
        )

        # No temporal overlap means there is nothing useful to extract
        if not _gpx_overlaps_video(gpx_points, video_start, video_end):
            return _mark_skipped(
                result,
                "Video lies completely outside the GPX time range.",
                log_callback,
            )

        # Plan frames from distance, then decode/write them
        targets, travelled_distance_meters = build_frame_targets(
            video_start=video_start,
            duration_seconds=duration_seconds,
            frames_per_second=frames_per_second,
            total_frames=total_frames,
            gpx_points=gpx_points,
            config=config,
        )
        result.travelled_distance_meters = travelled_distance_meters
        result.targets_count = len(targets)
        _emit_log(
            log_callback,
            (f"Distance: {travelled_distance_meters:.1f} m | " f"Frames to save: {len(targets)}"),
        )

        _extract_target_frames(
            video_path=video_path,
            output_dir=output_dir,
            video_capture=video_capture,
            targets=targets,
            result=result,
            config=config,
            log_callback=log_callback,
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
        return result
    finally:
        video_capture.release()
