"""
Result models, progress events, and callback type aliases.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# Optional hooks used by GUI / CLI callers during extraction
LogCallback = Callable[[str], None]
ProgressCallback = Callable[["ProgressEvent"], None]
CancelCallback = Callable[[], bool]
StartTimeProvider = Callable[[Path], datetime]


@dataclass(slots=True, frozen=True)
class GpxPoint:
    """
    Single GPX track point with optional elevation and segment identity.

    :ivar time: Point timestamp as naive datetime.
    :ivar latitude: Latitude in decimal degrees.
    :ivar longitude: Longitude in decimal degrees.
    :ivar elevation: Elevation in meters, or None when missing.
    :ivar segment_id: Track-segment identifier used to avoid cross-segment joins.

    Example::
        In: GpxPoint(time=datetime(2026, 8, 23, 16, 5, 7), latitude=52.23, longitude=21.01, elevation=120.0)
        Out: GpxPoint(...)
    """

    time: datetime
    latitude: float
    longitude: float
    elevation: float | None
    segment_id: int = 0


@dataclass(slots=True, frozen=True)
class FrameTarget:
    """
    Planned extraction target before a frame is read from video.

    :ivar frame_index: Estimated frame index derived from FPS and offset.
    :ivar offset_seconds: Seconds from video start.
    :ivar latitude: Target latitude in decimal degrees.
    :ivar longitude: Target longitude in decimal degrees.
    :ivar elevation: Target elevation in meters, or None.
    :ivar distance_meters: Cumulative travelled distance for this target.
    :ivar time: Absolute timestamp of the target on the synchronized timeline.

    Example::
        In: FrameTarget(frame_index=0, offset_seconds=0.0, latitude=52.23, longitude=21.01, elevation=None, distance_meters=0.0, time=start)
        Out: FrameTarget(...)
    """

    frame_index: int
    offset_seconds: float
    latitude: float
    longitude: float
    elevation: float | None
    distance_meters: float
    time: datetime


@dataclass(slots=True, frozen=True)
class SavedFrame:
    """
    Metadata for one successfully written JPEG frame.

    :ivar path: Output file path.
    :ivar frame_index: Actual frame index read from the video stream.
    :ivar offset_seconds: Seconds from video start.
    :ivar distance_meters: Cumulative travelled distance for this frame.
    :ivar latitude: Latitude written/associated with the frame.
    :ivar longitude: Longitude written/associated with the frame.
    :ivar elevation: Elevation associated with the frame, or None.
    :ivar time: Absolute timestamp associated with the frame.

    Example::
        In: SavedFrame(path=Path("out/frame.jpg"), frame_index=12, offset_seconds=0.4, distance_meters=10.0, latitude=52.23, longitude=21.01, elevation=120.0, time=stamp)
        Out: SavedFrame(...)
    """

    path: Path
    frame_index: int
    offset_seconds: float
    distance_meters: float
    latitude: float
    longitude: float
    elevation: float | None
    time: datetime


@dataclass(slots=True, frozen=True)
class ProgressEvent:
    """
    Progress update emitted while frames are being saved for one video.

    :ivar video_path: Video currently being processed.
    :ivar current: 1-based index of the frame just handled.
    :ivar total: Total number of planned targets for this video.
    :ivar frame_index: Actual frame index that was read.
    :ivar offset_seconds: Seconds from video start for the target.
    :ivar distance_meters: Cumulative distance for the target.
    :ivar output_path: Path of the saved JPEG, if writing succeeded.

    Example::
        In: ProgressEvent(video_path=Path("clip.mp4"), current=1, total=10, frame_index=12, offset_seconds=0.4, distance_meters=10.0)
        Out: ProgressEvent(...)
    """

    video_path: Path
    current: int
    total: int
    frame_index: int
    offset_seconds: float
    distance_meters: float
    output_path: Path | None = None


@dataclass(slots=True)
class VideoResult:
    """
    Outcome of processing a single video file.

    :ivar video_path: Source video path.
    :ivar output_dir: Directory where frames were written.
    :ivar video_start: Synchronized video start datetime, if known.
    :ivar video_end: Estimated video end datetime, if known.
    :ivar travelled_distance_meters: Distance covered inside the video time window.
    :ivar targets_count: Number of planned frame targets.
    :ivar saved_frames: Successfully written frames.
    :ivar skipped: True when the video was skipped before extraction.
    :ivar cancelled: True when processing was interrupted by the user.
    :ivar message: Human-readable status summary.

    Example::
        In: VideoResult(video_path=Path("clip.mp4"), output_dir=Path("out"))
        Out: VideoResult with an empty saved_frames list
    """

    video_path: Path
    output_dir: Path
    video_start: datetime | None = None
    video_end: datetime | None = None
    travelled_distance_meters: float = 0.0
    targets_count: int = 0
    saved_frames: list[SavedFrame] = field(default_factory=list)
    skipped: bool = False
    cancelled: bool = False
    message: str = ""

    @property
    def saved_count(self) -> int:
        """
        Number of frames successfully saved for this video.

        :return: Length of ``saved_frames``.

        Example::
            In: VideoResult(video_path=Path("clip.mp4"), output_dir=Path("out")).saved_count
            Out: 0
        """
        return len(self.saved_frames)


@dataclass(slots=True)
class BatchResult:
    """
    Aggregate outcome for a batch of videos.

    :ivar videos: Per-video results in processing order.

    Example::
        In: BatchResult()
        Out: BatchResult(videos=[])
    """

    videos: list[VideoResult] = field(default_factory=list)

    @property
    def total_saved_frames(self) -> int:
        """
        Total number of frames saved across all videos.

        :return: Sum of ``saved_count`` for every video result.

        Example::
            In: BatchResult().total_saved_frames
            Out: 0
        """
        return sum(video.saved_count for video in self.videos)

    @property
    def cancelled(self) -> bool:
        """
        Whether any video in the batch was cancelled.

        :return: True if at least one ``VideoResult.cancelled`` is True.

        Example::
            In: BatchResult().cancelled
            Out: False
        """
        return any(video.cancelled for video in self.videos)


def _emit_log(callback: LogCallback | None, message: str) -> None:
    """
    Invoke an optional log callback when one is provided.

    :param callback: Callable receiving a log message, or None.
    :param message: Text to emit.
    :return: None.

    Example::
        In: _emit_log(print, "Loading GPX...")
        Out: None (callback invoked when present)
    """
    # Quiet by default when no listener is attached
    if callback is not None:
        callback(message)
