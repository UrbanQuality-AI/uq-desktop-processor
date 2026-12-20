"""
Configuration dataclasses for equirectangular panorama view cropping.
"""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ViewCropConfig:
    """
    Runtime configuration for cropping perspective views from equirectangular panoramas.

    :ivar input_dir: Directory containing source panorama images.
    :ivar output_dir: Directory where cropped views will be saved.
    :ivar crop_size: Side length in pixels of each square perspective crop.
    :ivar fov_deg: Horizontal/vertical field of view of each crop, in degrees.
    :ivar pitch_deg: Vertical tilt of the virtual camera, in degrees.
    :ivar camera_yaw_offset: Vehicle/camera heading offset added to every view yaw, in degrees.
    :ivar front_yaw_deg: Absolute diagonal yaw of the front-left/front-right views, in degrees.
    :ivar rear_yaw_deg: Absolute diagonal yaw of the rear-left/rear-right views, in degrees.
    :ivar overwrite_existing: If True, regenerate views even when all four crops already exist.
    :ivar recursive: If True, walk subfolders and recreate the same tree under ``output_dir``.

    Example::
        In: ViewCropConfig(input_dir="./panos", output_dir="./views", crop_size=294)
        Out: ViewCropConfig instance with the requested crop size
    """

    input_dir: str = "./data/images/anonymized"
    output_dir: str = "./data/images/views"
    crop_size: int = 294
    fov_deg: float = 90.0
    pitch_deg: float = 6.0
    camera_yaw_offset: float = 272.0
    front_yaw_deg: float = 45.0
    rear_yaw_deg: float = 135.0
    overwrite_existing: bool = False
    recursive: bool = True

    def __post_init__(self) -> None:
        """
        Clamp crop geometry and yaw parameters to usable ranges.

        :return: None.

        Example::
            In: ViewCropConfig(crop_size=0, fov_deg=200).__post_init__()
            Out: crop_size >= 32 and 1 <= fov_deg <= 179
        """
        # Keep a usable square crop even if the GUI/config supplied a tiny value
        self.crop_size = max(32, int(self.crop_size))
        self.fov_deg = min(179.0, max(1.0, float(self.fov_deg)))
        self.pitch_deg = min(89.0, max(-89.0, float(self.pitch_deg)))
        self.camera_yaw_offset = float(self.camera_yaw_offset) % 360.0
        self.front_yaw_deg = min(89.0, max(1.0, abs(float(self.front_yaw_deg))))
        self.rear_yaw_deg = min(179.0, max(91.0, abs(float(self.rear_yaw_deg))))


@dataclass
class ViewCropRunSummary:
    """
    Aggregate results of a batch panorama-to-views run.

    :ivar input_dir: Resolved source directory path.
    :ivar output_dir: Resolved output directory path.
    :ivar total_images: Number of supported panorama files found.
    :ivar processed_images: Number of panoramas successfully cropped in this run.
    :ivar skipped_images: Number of panoramas skipped because all views already existed.
    :ivar failed_images: Number of panoramas that failed to load or crop.
    :ivar views_written: Number of perspective JPEG files written in this run.
    :ivar crop_size: Crop side length used for this run.
    :ivar fov_deg: Field of view used for this run.
    :ivar pitch_deg: Pitch used for this run.
    :ivar camera_yaw_offset: Camera yaw offset used for this run.
    :ivar overwrite_existing: Whether overwrite mode was active.
    :ivar recursive: Whether subfolders were included.

    Example::
        In: summary.to_dict()["views_written"]
        Out: 168
    """

    input_dir: str
    output_dir: str
    total_images: int
    processed_images: int
    skipped_images: int
    failed_images: int
    views_written: int
    crop_size: int
    fov_deg: float
    pitch_deg: float
    camera_yaw_offset: float
    overwrite_existing: bool
    recursive: bool

    def to_dict(self) -> dict[str, Any]:
        """
        Convert summary to a plain dictionary for GUI display and serialization.

        :return: Flat dictionary with all summary fields.

        Example::
            In: ViewCropRunSummary(...).to_dict()
            Out: {"input_dir": "...", "processed_images": 42, ...}
        """
        return asdict(self)
