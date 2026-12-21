"""
Configuration model and validation for GPX-based frame extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class ExtractionConfig:
    """
    Settings that control how video frames are selected and saved from a GPX track.

    All timing offsets must be provided explicitly; the package does not guess
    time zones. Filename datetime parsing is controlled by the regex/format fields.

    :ivar video_input: Video file path or directory containing video files.
    :ivar gpx_path: Path to the GPX track used for position synchronization.
    :ivar output_dir: Root directory for extracted JPEG frames.
    :ivar interval_meters: Distance interval between saved frames.
    :ivar min_speed_kilometers_per_hour: Ignore GPX segments slower than this.
    :ivar max_speed_kilometers_per_hour: Ignore GPX segments faster than this, or None.
    :ivar min_segment_distance_meters: Ignore very short GPX segment edges.
    :ivar max_gpx_gap_seconds: Maximum allowed time gap inside a usable GPX edge.
    :ivar gpx_time_offset_hours: Hours added to GPX timestamps.
    :ivar video_time_offset_hours: Hours added to video start times.
    :ivar camera_drift_seconds: Fine clock correction applied to video start time.
    :ivar filename_datetime_regex: Regex used to extract datetime text from file names.
    :ivar filename_datetime_format: ``strptime`` format for the matched datetime text.
    :ivar filename_datetime_group: Regex group index or name containing the datetime.
    :ivar video_extensions: Extensions accepted when ``video_input`` is a directory.
    :ivar jpeg_quality: JPEG quality in range 1..100.
    :ivar include_first_frame: Whether to save a frame at video start (0 m).
    :ivar output_subdir_mode: ``none``, ``stem``, or ``last_token`` output layout.
    :ivar output_filename_template: Format string for output JPEG names.
    :ivar frame_selection_mode: ``timestamp`` (better for VFR) or ``frame`` (CFR).
    :ivar seek_threshold_frames: Seek ahead when frame gap exceeds this (frame mode).
    :ivar seek_backtrack_frames: Frames to seek before the target (frame mode).
    :raises ValueError: If any configuration field fails validation.

    Example::

        In: ExtractionConfig(
            video_input="clips",
            gpx_path="track.gpx",
            output_dir="out",
        )
        Out: ExtractionConfig(...)
    """

    # Input video file or directory containing multiple video files.
    video_input: Path | str

    # GPX file used to synchronize video timestamps with geographical positions.
    gpx_path: Path | str

    # Root directory where extracted frames will be stored.
    output_dir: Path | str

    # Distance, in meters, between consecutive extracted frames.
    interval_meters: float = 10.0

    # Minimum allowed movement speed for a GPX segment.
    # Slower segments are treated as unusable.
    min_speed_kilometers_per_hour: float = 3.6

    # Maximum allowed movement speed for a GPX segment.
    # Set to None to disable the upper speed limit.
    max_speed_kilometers_per_hour: float | None = 300.0

    # Minimum distance required for a GPX segment edge to be considered valid.
    min_segment_distance_meters: float = 0.8

    # Maximum allowed time difference between consecutive GPX points.
    max_gpx_gap_seconds: float = 15.0

    # Time offset applied to GPX timestamps, expressed in hours.
    gpx_time_offset_hours: float = 0.0

    # Time offset applied to video start timestamps, expressed in hours.
    video_time_offset_hours: float = 0.0

    # Additional fine-grained correction for camera clock drift, in seconds.
    camera_drift_seconds: float = 0.0

    # Regular expression used to locate a datetime value in the video filename.
    filename_datetime_regex: str = r"(\d{8}_\d{6})"

    # strptime-compatible format used to parse the datetime extracted from the filename.
    filename_datetime_format: str = "%Y%m%d_%H%M%S"

    # Regex group containing the datetime value.
    filename_datetime_group: int | str = 1

    # Video file extensions accepted when video_input points to a directory.
    video_extensions: tuple[str, ...] = (".mp4", ".insv")

    # JPEG compression quality used when saving extracted frames.
    jpeg_quality: int = 95

    # Controls whether a frame should also be saved at the beginning of the video.
    include_first_frame: bool = True

    # Determines how output subdirectories are created.
    # Supported values: "none", "stem", and "last_token".
    output_subdir_mode: str = "stem"

    # Template used to generate output JPEG filenames.
    # Available placeholders depend on the frame extraction implementation.
    output_filename_template: str = "{stem}_frame_{index:05d}_{offset_seconds:.1f}s_" "{distance_meters:.0f}m.jpg"

    # Defines how frames are selected from the video.
    # "timestamp" is preferable for variable frame rate (VFR) videos.
    # "frame" can be used for constant frame rate (CFR) videos.
    frame_selection_mode: str = "timestamp"

    # In frame mode, perform a seek when the next target frame is sufficiently far away.
    seek_threshold_frames: int = 150

    # Number of frames to seek before the target to reduce inaccurate seeking.
    seek_backtrack_frames: int = 5

    def __post_init__(self) -> None:
        """
        Normalize path fields and validate configuration constraints.

        :raises ValueError: If a field is out of range or uses an unsupported mode.

        Example::
            In: ExtractionConfig(video_input="clips", gpx_path="track.gpx", output_dir="out").__post_init__()
            Out: path fields stored as Path; invalid intervals raise ValueError
        """

        # Normalize path-like fields so callers can safely pass either strings
        # or existing Path objects.
        self.video_input = Path(self.video_input)
        self.gpx_path = Path(self.gpx_path)
        self.output_dir = Path(self.output_dir)

        # The extraction interval must be strictly positive because a zero or
        # negative value cannot represent a valid distance between frames.
        if self.interval_meters <= 0:
            raise ValueError("interval_meters must be > 0.")

        # Negative movement speeds are physically invalid.
        if self.min_speed_kilometers_per_hour < 0:
            raise ValueError("min_speed_kilometers_per_hour cannot be negative.")

        # Validate the optional upper speed limit only when it is enabled.
        if self.max_speed_kilometers_per_hour is not None:

            # An enabled maximum speed must be strictly positive.
            if self.max_speed_kilometers_per_hour <= 0:
                raise ValueError("max_speed_kilometers_per_hour must be > 0 or None.")

            # The upper speed limit cannot be lower than the minimum speed limit.
            if self.max_speed_kilometers_per_hour < self.min_speed_kilometers_per_hour:
                raise ValueError(
                    "max_speed_kilometers_per_hour cannot be smaller than " "min_speed_kilometers_per_hour."
                )

        # Segment distance may be zero to disable this type of filtering,
        # but negative distances are invalid.
        if self.min_segment_distance_meters < 0:
            raise ValueError("min_segment_distance_meters cannot be negative.")

        # A valid maximum GPX time gap must be greater than zero.
        if self.max_gpx_gap_seconds <= 0:
            raise ValueError("max_gpx_gap_seconds must be > 0.")

        # JPEG quality values outside this range are not supported.
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in range 1..100.")

        # Restrict the directory layout strategy to the supported modes.
        if self.output_subdir_mode not in {"none", "stem", "last_token"}:
            raise ValueError("output_subdir_mode must be one of: " "'none', 'stem', 'last_token'.")

        # Only the supported frame selection strategies are accepted.
        if self.frame_selection_mode not in {"timestamp", "frame"}:
            raise ValueError("frame_selection_mode must be 'timestamp' or 'frame'.")
