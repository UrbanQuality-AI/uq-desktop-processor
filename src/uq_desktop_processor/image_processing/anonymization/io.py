"""
Image file I/O with EXIF metadata preservation.
"""

import logging
from pathlib import Path

import cv2
import numpy as np
import piexif

logger = logging.getLogger(__name__)


def _copy_exif_metadata(source_path: Path, destination_path: Path) -> None:
    """
    Transfer EXIF metadata from source image to the anonymized output image.

    Silently skips when the source has no valid EXIF / JPEG header.

    :param source_path: Path to original source image file.
    :param destination_path: Path to destination image file.

    Example::
        In: _copy_exif_metadata(Path("input.jpg"), Path("output.jpg"))
        Out: None (EXIF transplanted in-place on disk)
    """
    try:
        # Binary transplant: keeps GPS / camera tags without re-encoding the JPEG
        piexif.transplant(str(source_path), str(destination_path))
    except piexif.InvalidImageDataError:
        # Many PNGs / stripped JPEGs simply have no EXIF — not an error
        logger.debug("No valid EXIF header found in source file: %s", source_path)
    except Exception as error:  # pragma: no cover - defensive logging
        logger.warning("Failed to transfer EXIF metadata from %s: %s", source_path, error)


def save_image_with_exif(source_path: Path, destination_path: Path, image: np.ndarray) -> None:
    """
    Save a BGR image and preserve EXIF metadata from the original file.

    The pixel data is always encoded as JPEG (quality 95), even when the destination
    filename keeps a ``.png`` suffix from the source. EXIF transplant is best-effort:
    missing or invalid metadata is logged and does not fail the write.

    :param source_path: Path to original source image (used for EXIF transplant).
    :param destination_path: Output target path on disk.
    :param image: BGR image array to be saved.

    Example::
        In: save_image_with_exif(Path("src.jpg"), Path("dst.jpg"), image_array)
        Out: None (image written to dst.jpg with EXIF from src.jpg)
    """
    try:
        # Quality 95 keeps panorama detail without huge file sizes
        success = cv2.imwrite(str(destination_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not success:
            # OpenCV returns False on path/permission issues instead of raising
            logger.error("Failed to write image output file: %s", destination_path)
            return

        # Copy GPS / orientation / camera tags from the untouched source file
        _copy_exif_metadata(source_path, destination_path)
    except Exception as error:  # pragma: no cover - defensive logging
        logger.error("Error while saving output image %s: %s", destination_path.name, error)
