"""
Public API for extracting video frames synchronized to a GPX track.
"""

# Re-export the stable surface; callers should import from this package root
from uq_desktop_processor.image_processing.gpx_frame_extractor.config import ExtractionConfig
from uq_desktop_processor.image_processing.gpx_frame_extractor.extractor import extract_frames
from uq_desktop_processor.image_processing.gpx_frame_extractor.gps import (
    add_exif_gps,
    haversine_distance,
    load_gpx_points,
)
from uq_desktop_processor.image_processing.gpx_frame_extractor.models import (
    BatchResult,
    GpxPoint,
    ProgressEvent,
    SavedFrame,
    VideoResult,
)
from uq_desktop_processor.image_processing.gpx_frame_extractor.processing import process_video
from uq_desktop_processor.image_processing.gpx_frame_extractor.targets import build_frame_targets
from uq_desktop_processor.image_processing.gpx_frame_extractor.video import (
    collect_video_files,
    parse_start_time_from_filename,
    validate_video_filenames,
)

__all__ = [
    "ExtractionConfig",
    "GpxPoint",
    "SavedFrame",
    "ProgressEvent",
    "VideoResult",
    "BatchResult",
    "parse_start_time_from_filename",
    "haversine_distance",
    "add_exif_gps",
    "load_gpx_points",
    "collect_video_files",
    "validate_video_filenames",
    "build_frame_targets",
    "process_video",
    "extract_frames",
]
