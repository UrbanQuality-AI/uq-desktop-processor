"""
JPEG writing and EXIF transplant helpers for cropped panorama views.
"""

import logging
from pathlib import Path

import cv2
import numpy as np
import piexif

logger = logging.getLogger(__name__)


def copy_exif_metadata(source_path: Path, destination_path: Path) -> None:
    """
    Transfer EXIF metadata, including GPS, from a source panorama to a cropped view.

    Missing or invalid EXIF is skipped; the crop itself is still kept.

    :param source_path: Path to the original panorama file.
    :param destination_path: Path to the written crop JPEG.

    Example::
        In: copy_exif_metadata(Path("pano.jpg"), Path("pano_front_left_45deg_294x294.jpg"))
        Out: None (EXIF transplanted onto the crop when present)
    """
    try:
        piexif.transplant(str(source_path), str(destination_path))
    except piexif.InvalidImageDataError:
        logger.debug("No valid EXIF header found in source file: %s", source_path)
    except Exception as error:  # pragma: no cover - defensive logging
        # piexif raises a generic error when the source JPEG/PNG has no EXIF block
        if "exif" in str(error).lower():
            logger.debug("No EXIF metadata to copy from %s", source_path)
            return
        logger.warning("Failed to transfer EXIF metadata from %s: %s", source_path, error)


def save_view_with_exif(source_path: Path, destination_path: Path, image: np.ndarray) -> None:
    """
    Write a BGR crop as JPEG and copy EXIF tags from the source panorama.

    :param source_path: Original panorama path used for EXIF transplant.
    :param destination_path: Output JPEG path.
    :param image: BGR crop array.
    :raises OSError: If OpenCV fails to write the destination file.

    Example::
        In: save_view_with_exif(Path("pano.jpg"), Path("view.jpg"), crop)
        Out: None (view.jpg written with GPS/EXIF from pano.jpg)
    """
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(destination_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not success:
        raise OSError(f"Failed to write view image: {destination_path}")
    copy_exif_metadata(source_path, destination_path)
