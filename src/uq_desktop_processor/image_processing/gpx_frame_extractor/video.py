"""
Video discovery, filename datetime parsing, and low-level frame I/O helpers.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from uq_desktop_processor.image_processing.gpx_frame_extractor.config import ExtractionConfig
from uq_desktop_processor.image_processing.gpx_frame_extractor.models import FrameTarget


def parse_start_time_from_filename(
    video_path: Path | str,
    regex: str,
    datetime_format: str,
    group: int | str = 1,
) -> datetime:
    """
    Parse the video start datetime from a file name.

    :param video_path: Path whose file name contains an embedded datetime.
    :param regex: Regular expression with a capturing group for the datetime text.
    :param datetime_format: ``strptime`` format matching the captured text.
    :param group: Capturing group index or name to extract.
    :return: Naive datetime parsed from the file name.
    :raises ValueError: If the regex does not match or the text cannot be parsed.

    Example::
        In: parse_start_time_from_filename('20260823_160507_010.mp4', r'(\\d{8}_\\d{6})', '%Y%m%d_%H%M%S')
        Out: datetime(2026, 8, 23, 16, 5, 7)
    """
    video_path = Path(video_path)
    match = re.search(regex, video_path.name)
    if not match:
        raise ValueError(f"Could not parse date/time from file name " f"'{video_path.name}' using regex: {regex!r}")

    # Regex may match while the requested capture group is missing
    try:
        matched_text = match.group(group)
    except (IndexError, KeyError) as error:
        raise ValueError(f"Regex matches the file name, but group {group!r} does not exist.") from error

    try:
        return datetime.strptime(matched_text, datetime_format)
    except ValueError as error:
        raise ValueError(
            f"Fragment '{matched_text}' does not match datetime format " f"'{datetime_format}'."
        ) from error


def _normalize_extensions(extensions: Iterable[str]) -> set[str]:
    """
    Normalize extension strings to lowercase forms with a leading dot.

    :param extensions: Raw extension values, with or without a leading dot.
    :return: Set of normalized extensions such as ``{'.mp4', '.insv'}``.

    Example::
        In: _normalize_extensions(['MP4', '.Insv'])
        Out: {'.mp4', '.insv'}
    """
    return {(extension.lower() if extension.startswith(".") else f".{extension.lower()}") for extension in extensions}


def collect_video_files(
    video_input: Path | str,
    extensions: Iterable[str],
) -> list[Path]:
    """
    Collect supported video files from a file path or directory.

    :param video_input: Single video file or directory of videos.
    :param extensions: Accepted extensions, with or without a leading dot.
    :return: Sorted list of video paths.
    :raises FileNotFoundError: If the path is missing or the directory has no matches.

    Example::
        In: collect_video_files('recordings', ['.mp4', '.insv'])
        Out: [Path('recordings/a.mp4'), Path('recordings/b.insv')]
    """
    video_input = Path(video_input)
    if not video_input.exists():
        raise FileNotFoundError(f"Path does not exist: {video_input}")
    # Single-file input skips directory scanning
    if video_input.is_file():
        return [video_input]

    # Flat directory only — subfolders are intentionally ignored
    normalized_extensions = _normalize_extensions(extensions)
    files = sorted(
        path for path in video_input.iterdir() if path.is_file() and path.suffix.lower() in normalized_extensions
    )
    if not files:
        raise FileNotFoundError(f"No supported video files found in directory: {video_input}")
    return files


def validate_video_filenames(
    video_files: Iterable[Path],
    config: ExtractionConfig,
) -> dict[Path, datetime]:
    """
    Validate that every video file name yields a parseable start time.

    Parses all names before any processing starts and returns a cache that can be
    reused as a ``start_time_provider``. If any name is invalid, one aggregated
    error lists every failing file.

    :param video_files: Video paths to validate.
    :param config: Extraction config providing filename datetime rules.
    :return: Mapping from video path to parsed start datetime.
    :raises ValueError: If one or more file names cannot be parsed.

    Example::
        In: validate_video_filenames([Path('20260823_160507.mp4')], config)
        Out: {Path('20260823_160507.mp4'): datetime(2026, 8, 23, 16, 5, 7)}
    """
    # Collect every failure so the caller sees the full bad set at once
    parsed_start_times: dict[Path, datetime] = {}
    errors: list[str] = []

    for video_path in video_files:
        try:
            parsed_start_times[video_path] = parse_start_time_from_filename(
                video_path,
                regex=config.filename_datetime_regex,
                datetime_format=config.filename_datetime_format,
                group=config.filename_datetime_group,
            )
        except ValueError as error:
            errors.append(f"{video_path.name}: {error}")

    if errors:
        details = "\n".join(f"  - {error}" for error in errors)
        raise ValueError("Cannot start processing.\n" "Invalid video file names:\n" f"{details}")
    return parsed_start_times


def _output_dir_for_video(
    video_path: Path,
    config: ExtractionConfig,
) -> Path:
    """
    Resolve the output directory for one video according to config mode.

    :param video_path: Source video path.
    :param config: Extraction configuration with ``output_subdir_mode``.
    :return: Directory where frames for this video should be written.

    Example::
        In: _output_dir_for_video(Path('clips/a_b_c.mp4'), config)
        Out: Path('out/a_b_c')  # when output_subdir_mode == 'stem'
    """
    output_root = Path(config.output_dir)
    if config.output_subdir_mode == "none":
        return output_root
    if config.output_subdir_mode == "stem":
        return output_root / video_path.stem
    # last_token mode: use the trailing underscore fragment as folder name
    last_token = video_path.stem.split("_")[-1]
    return output_root / last_token


def _build_output_filename(
    *,
    video_path: Path,
    target: FrameTarget,
    index: int,
    template: str,
) -> str:
    """
    Format an output JPEG file name from a template and frame target.

    :param video_path: Source video path (provides ``stem``).
    :param target: Frame target supplying metadata fields.
    :param index: Zero-based index of the target in the save sequence.
    :param template: Python format string for the file name.
    :return: Formatted file name including extension.

    Example::
        In: _build_output_filename(video_path=path, target=target, index=0, template='{stem}_{index:05d}.jpg')
        Out: 'clip_00000.jpg'
    """
    return template.format(
        stem=video_path.stem,
        index=index,
        frame_index=target.frame_index,
        offset_seconds=target.offset_seconds,
        distance_meters=target.distance_meters,
        latitude=target.latitude,
        longitude=target.longitude,
        timestamp=target.time,
    )


def _duration_from_last_frame_timestamp(
    video_capture: cv2.VideoCapture,
    *,
    frames_per_second: float,
    total_frames: int,
) -> float | None:
    """
    Try to estimate duration from the last frame timestamp.

    :param video_capture: Opened OpenCV ``VideoCapture`` instance.
    :param frames_per_second: Reported video FPS.
    :param total_frames: Reported total frame count.
    :return: Duration in seconds, or None when the backend has no usable timestamp.

    Example::
        In: _duration_from_last_frame_timestamp(cap, frames_per_second=30.0, total_frames=900)
        Out: 30.033...  # or None
    """
    try:
        # Prefer last-frame timestamp — more accurate than frames/FPS for VFR
        video_capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames - 1))
        success, _ = video_capture.read()
        if not success:
            return None

        last_timestamp_milliseconds = float(video_capture.get(cv2.CAP_PROP_POS_MSEC))
        if last_timestamp_milliseconds <= 0:
            return None

        # Timestamp marks frame start; add one frame duration for full length
        duration_seconds = last_timestamp_milliseconds / 1000.0 + 1.0 / frames_per_second
        return duration_seconds if duration_seconds > 0 else None
    except (cv2.error, TypeError, ValueError, AttributeError, OverflowError):
        return None


def _estimate_video_duration_seconds(
    video_capture: cv2.VideoCapture,
    *,
    frames_per_second: float,
    total_frames: int,
) -> float:
    """
    Estimate video duration, preferring the last-frame timestamp when available.

    Falls back to ``total_frames / frames_per_second`` when OpenCV cannot provide
    a usable millisecond position (common with some VFR backends).

    :param video_capture: Opened OpenCV ``VideoCapture`` instance.
    :param frames_per_second: Reported video FPS.
    :param total_frames: Reported total frame count.
    :return: Estimated duration in seconds.

    Example::
        In: _estimate_video_duration_seconds(cap, frames_per_second=30.0, total_frames=900)
        Out: 30.0
    """
    duration_seconds = _duration_from_last_frame_timestamp(
        video_capture,
        frames_per_second=frames_per_second,
        total_frames=total_frames,
    )
    # Always rewind; callers expect the capture at frame 0 afterwards
    video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if duration_seconds is not None:
        return duration_seconds
    return total_frames / frames_per_second


def _read_frame_by_timestamp(
    video_capture: cv2.VideoCapture,
    target: FrameTarget,
) -> tuple[bool, np.ndarray | None, int, int]:
    """
    Seek by milliseconds, falling back to the estimated frame index.

    :param video_capture: Opened OpenCV ``VideoCapture`` instance.
    :param target: Planned frame target with ``offset_seconds`` and ``frame_index``.
    :return: ``(success, frame, new_current_frame, actual_frame_index)``.

    Example::
        In: _read_frame_by_timestamp(cap, target)
        Out: (True, frame_array, 451, 450)
    """
    # Primary path for VFR: seek by presentation time
    seek_succeeded = video_capture.set(
        cv2.CAP_PROP_POS_MSEC,
        max(0.0, target.offset_seconds * 1000.0),
    )
    if seek_succeeded:
        success, frame = video_capture.read()
        if success and frame is not None:
            frame_position = int(video_capture.get(cv2.CAP_PROP_POS_FRAMES))
            return True, frame, frame_position, max(0, frame_position - 1)

    # Fallback when the backend does not support millisecond seeks
    video_capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, target.frame_index))
    success, frame = video_capture.read()
    frame_position = int(video_capture.get(cv2.CAP_PROP_POS_FRAMES))
    return (
        bool(success and frame is not None),
        frame,
        frame_position,
        max(0, frame_position - 1),
    )


def _read_frame_by_index(
    video_capture: cv2.VideoCapture,
    target_frame: int,
    config: ExtractionConfig,
    current_frame: int,
) -> tuple[bool, np.ndarray | None, int, int]:
    """
    Advance the capture to ``target_frame`` using grab/read and optional seek.

    :param video_capture: Opened OpenCV ``VideoCapture`` instance.
    :param target_frame: Desired absolute frame index.
    :param config: Extraction configuration with seek thresholds.
    :param current_frame: Current decode position in frame-index units.
    :return: ``(success, frame, new_current_frame, actual_frame_index)``.

    Example::
        In: _read_frame_by_index(cap, 500, config, current_frame=10)
        Out: (True, frame_array, 501, 500)
    """
    # Large forward jumps: seek near the target instead of grabbing every frame
    if target_frame - current_frame > config.seek_threshold_frames:
        seek_frame = max(0, target_frame - config.seek_backtrack_frames)
        video_capture.set(cv2.CAP_PROP_POS_FRAMES, seek_frame)
        current_frame = int(video_capture.get(cv2.CAP_PROP_POS_FRAMES))

    # Fine-advance with grab() until the decode cursor reaches the target
    while current_frame < target_frame:
        if not video_capture.grab():
            return False, None, current_frame, current_frame
        current_frame += 1

    success, frame = video_capture.read()
    actual_frame_index = current_frame
    current_frame += 1
    return (
        bool(success and frame is not None),
        frame,
        current_frame,
        actual_frame_index,
    )


def _read_frame_at_target(
    video_capture: cv2.VideoCapture,
    target: FrameTarget,
    config: ExtractionConfig,
    current_frame: int,
) -> tuple[bool, np.ndarray | None, int, int]:
    """
    Read the video frame that best matches a planned target.

    In ``timestamp`` mode the capture seeks by milliseconds, with a frame-index
    fallback. In ``frame`` mode it advances by grab/read using seek thresholds.

    :param video_capture: Opened OpenCV ``VideoCapture`` instance.
    :param target: Planned frame target.
    :param config: Extraction configuration controlling selection mode.
    :param current_frame: Current decode position in frame-index units.
    :return: ``(success, frame, new_current_frame, actual_frame_index)``.

    Example::
        In: _read_frame_at_target(cap, target, config, current_frame=0)
        Out: (True, frame_array, 451, 450)
    """
    # timestamp mode is preferred for VFR; frame mode suits constant FPS
    if config.frame_selection_mode == "timestamp":
        return _read_frame_by_timestamp(video_capture, target)
    return _read_frame_by_index(
        video_capture,
        target.frame_index,
        config,
        current_frame,
    )
