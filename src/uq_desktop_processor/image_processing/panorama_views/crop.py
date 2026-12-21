"""
Single-panorama cropping into four diagonal perspective views.
"""

from pathlib import Path

import cv2
import numpy as np

from uq_desktop_processor.image_processing.panorama_views.config import ViewCropConfig
from uq_desktop_processor.image_processing.panorama_views.io import save_view_with_exif
from uq_desktop_processor.image_processing.panorama_views.projection import generate_rectilinear_maps


def diagonal_view_specs(config: ViewCropConfig) -> tuple[tuple[str, float], ...]:
    """
    Return the four diagonal view names and their relative yaw angles.

    Front views use ``±front_yaw_deg``; rear views use ``±rear_yaw_deg``.

    :param config: Crop configuration providing the diagonal yaw magnitudes.
    :return: Tuples of ``(view_name, relative_yaw_deg)``.

    Example::
        In: diagonal_view_specs(ViewCropConfig())
        Out: (("front_left_45deg", -45.0), ("front_right_45deg", 45.0), ...)
    """
    front = int(round(config.front_yaw_deg))
    rear = int(round(config.rear_yaw_deg))
    return (
        (f"front_left_{front}deg", -config.front_yaw_deg),
        (f"front_right_{front}deg", config.front_yaw_deg),
        (f"rear_left_{rear}deg", -config.rear_yaw_deg),
        (f"rear_right_{rear}deg", config.rear_yaw_deg),
    )


def view_output_path(source_path: Path, output_dir: Path, view_name: str, crop_size: int) -> Path:
    """
    Build the destination path for one cropped view.

    :param source_path: Source panorama path (stem is reused).
    :param output_dir: Folder that should receive the crop.
    :param view_name: Diagonal view identifier, e.g. ``front_left_45deg``.
    :param crop_size: Crop side length encoded in the filename.
    :return: Destination JPEG path.

    Example::
        In: view_output_path(Path("img.jpg"), Path("views"), "front_left_45deg", 294)
        Out: Path("views/img_front_left_45deg_294x294.jpg")
    """
    return output_dir / f"{source_path.stem}_{view_name}_{crop_size}x{crop_size}.jpg"


def expected_view_paths(source_path: Path, output_dir: Path, config: ViewCropConfig) -> tuple[Path, ...]:
    """
    List the four crop paths that ``process_panorama`` would write for ``source_path``.

    :param source_path: Source panorama path.
    :param output_dir: Destination folder for this panorama's crops.
    :param config: Crop configuration.
    :return: Tuple of expected output paths.

    Example::
        In: expected_view_paths(Path("img.jpg"), Path("views"), ViewCropConfig())
        Out: four Path objects under views/
    """
    return tuple(
        view_output_path(source_path, output_dir, view_name, config.crop_size)
        for view_name, _relative_yaw in diagonal_view_specs(config)
    )


def process_panorama(
    image_path: Path | str,
    output_dir: Path | str,
    config: ViewCropConfig,
) -> list[Path]:
    """
    Crop four diagonal perspective views from one equirectangular panorama and copy EXIF.

    :param image_path: Path to the source panorama.
    :param output_dir: Folder where the four JPEG crops will be written.
    :param config: Crop size, FOV, pitch, and yaw parameters.
    :return: Paths of the written crop files, in diagonal-view order.
    :raises FileNotFoundError: If ``image_path`` does not exist.
    :raises ValueError: If OpenCV cannot read the image.

    Example::
        In: process_panorama("pano.jpg", "views", ViewCropConfig())
        Out: [Path("views/pano_front_left_45deg_294x294.jpg"), ...]
    """
    src_path = Path(image_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Panorama file not found: {src_path}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(src_path))
    if image is None:
        raise ValueError(f"Failed to read panorama: {src_path}")

    height, width = image.shape[:2]
    saved_crop_paths: list[Path] = []

    for view_name, relative_yaw in diagonal_view_specs(config):
        # Camera yaw offset aligns the virtual look direction with the vehicle heading
        actual_yaw = (config.camera_yaw_offset + relative_yaw) % 360.0
        map_x, map_y = generate_rectilinear_maps(
            eq_width=width,
            eq_height=height,
            crop_size=config.crop_size,
            fov_deg=config.fov_deg,
            yaw_deg=actual_yaw,
            pitch_deg=config.pitch_deg,
        )
        crop: np.ndarray = cv2.remap(
            image,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        crop_path = view_output_path(src_path, out_path, view_name, config.crop_size)
        save_view_with_exif(src_path, crop_path, crop)
        saved_crop_paths.append(crop_path)

    return saved_crop_paths
