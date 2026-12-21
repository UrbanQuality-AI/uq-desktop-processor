"""
Batch orchestrator: validate inputs, load GPX once, and process each video.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from uq_desktop_processor.image_processing.gpx_frame_extractor.config import ExtractionConfig
from uq_desktop_processor.image_processing.gpx_frame_extractor.gps import load_gpx_points
from uq_desktop_processor.image_processing.gpx_frame_extractor.models import (
    BatchResult,
    CancelCallback,
    GpxPoint,
    LogCallback,
    ProgressCallback,
    StartTimeProvider,
    _emit_log,
)
from uq_desktop_processor.image_processing.gpx_frame_extractor.processing import process_video
from uq_desktop_processor.image_processing.gpx_frame_extractor.video import (
    collect_video_files,
    validate_video_filenames,
)


def _resolve_start_time_provider(
    video_files: list[Path],
    config: ExtractionConfig,
    start_time_provider: StartTimeProvider | None,
    log_callback: LogCallback | None,
) -> StartTimeProvider | None:
    """
    Resolve the start-time provider used for the whole batch.

    When ``start_time_provider`` is omitted, every video file name is validated
    first and a cached provider is returned so names are not parsed again later.

    :param video_files: Collected video paths for the batch.
    :param config: Extraction configuration with filename datetime rules.
    :param start_time_provider: Optional caller-supplied start-time provider.
    :param log_callback: Optional callable for status messages.
    :return: Caller-supplied provider when given, otherwise a cached provider
        built from validated file names.
    :raises ValueError: If one or more file names cannot be parsed.

    Example::
        In: _resolve_start_time_provider(video_files, config, None, print)
        Out: <cached_start_time_provider>
    """
    if start_time_provider is not None:
        return start_time_provider

    # Fail fast: validate every name before any decoding starts
    _emit_log(log_callback, "Validating video file names...")
    validated_start_times = validate_video_filenames(video_files, config)
    _emit_log(
        log_callback,
        f"All video file names are valid ({len(video_files)}).",
    )

    # Reuse parse results so process_video does not re-parse names
    def cached_start_time_provider(path: Path) -> datetime:
        """
        Return the pre-validated start time for one video path.

        :param path: Video file whose filename datetime was parsed during validation.
        :return: Naive start datetime stored for ``path``.

        Example::
            In: cached_start_time_provider(Path("20260823_160507.mp4"))
            Out: datetime(2026, 8, 23, 16, 5, 7)
        """
        return validated_start_times[path]

    return cached_start_time_provider


def _load_batch_gpx_points(
    config: ExtractionConfig,
    log_callback: LogCallback | None,
) -> list[GpxPoint]:
    """
    Load GPX points once for the whole batch and log the time range.

    :param config: Extraction configuration with GPX path and time offset.
    :param log_callback: Optional callable for status messages.
    :return: Cleaned, time-sorted GPX points.
    :raises FileNotFoundError: If the GPX file does not exist.
    :raises ValueError: If no valid timestamped points remain.

    Example::
        In: _load_batch_gpx_points(config, print)
        Out: [GpxPoint(...), GpxPoint(...), ...]
    """
    # Load once for the whole batch — all videos share the same track
    _emit_log(log_callback, "Loading GPX...")
    gpx_points = load_gpx_points(
        config.gpx_path,
        time_offset_hours=config.gpx_time_offset_hours,
    )
    _emit_log(
        log_callback,
        (f"Loaded {len(gpx_points)} GPX points | " f"{gpx_points[0].time} -> {gpx_points[-1].time}"),
    )
    return gpx_points


def _process_video_batch(
    *,
    video_files: list[Path],
    gpx_points: list[GpxPoint],
    config: ExtractionConfig,
    start_time_provider: StartTimeProvider | None,
    log_callback: LogCallback | None,
    progress_callback: ProgressCallback | None,
    cancel_callback: CancelCallback | None,
) -> BatchResult:
    """
    Process each video in order until completion or cancellation.

    :param video_files: Video paths to process.
    :param gpx_points: Shared cleaned GPX points for the batch.
    :param config: Extraction configuration.
    :param start_time_provider: Effective provider for video start times.
    :param log_callback: Optional callable for status messages.
    :param progress_callback: Optional callable receiving progress events.
    :param cancel_callback: Optional callable returning True to stop the batch.
    :return: ``BatchResult`` with one ``VideoResult`` per processed video.

    Example::
        In: _process_video_batch(video_files=files, gpx_points=points, config=config, start_time_provider=provider, log_callback=None, progress_callback=None, cancel_callback=None)
        Out: BatchResult(videos=[VideoResult(...), ...])
    """
    batch_result = BatchResult()

    for video_path in video_files:
        # Stop between videos if the caller requested cancellation
        if cancel_callback is not None and cancel_callback():
            break

        result = process_video(
            video_path=video_path,
            gpx_points=gpx_points,
            config=config,
            start_time_provider=start_time_provider,
            log_callback=log_callback,
            progress_callback=progress_callback,
            cancel_callback=cancel_callback,
        )
        batch_result.videos.append(result)

        # process_video may also cancel mid-video via the same callback
        if result.cancelled:
            break

    return batch_result


def extract_frames(
    config: ExtractionConfig,
    *,
    start_time_provider: StartTimeProvider | None = None,
    log_callback: LogCallback | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> BatchResult:
    """
    Run GPX-synchronized frame extraction for every configured video.

    Collects video files from ``config.video_input``. When ``start_time_provider``
    is omitted, all file names are validated before any work starts. GPX is loaded
    once and reused across the batch. Settings always come from ``config``.

    :param config: Full extraction configuration (paths, intervals, offsets).
    :param start_time_provider: Optional callable supplying video start times.
    :param log_callback: Optional callable for status messages.
    :param progress_callback: Optional callable receiving per-frame progress events.
    :param cancel_callback: Optional callable returning True to stop the batch.
    :return: ``BatchResult`` with one ``VideoResult`` per processed video.
    :raises FileNotFoundError: If video input or GPX path cannot be resolved.
    :raises ValueError: If filename validation fails or GPX has no usable points.

    Example::
        In: extract_frames(ExtractionConfig(video_input='clips', gpx_path='track.gpx', output_dir='out'))
        Out: BatchResult(videos=[VideoResult(...), ...])
    """
    # Discover inputs, prepare clocks/GPX, then process sequentially
    video_files = collect_video_files(
        config.video_input,
        config.video_extensions,
    )
    effective_start_time_provider = _resolve_start_time_provider(
        video_files,
        config,
        start_time_provider,
        log_callback,
    )
    gpx_points = _load_batch_gpx_points(config, log_callback)
    return _process_video_batch(
        video_files=video_files,
        gpx_points=gpx_points,
        config=config,
        start_time_provider=effective_start_time_provider,
        log_callback=log_callback,
        progress_callback=progress_callback,
        cancel_callback=cancel_callback,
    )
