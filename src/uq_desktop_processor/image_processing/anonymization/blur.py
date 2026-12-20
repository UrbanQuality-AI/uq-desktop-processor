"""
Elliptical Gaussian blur and in-place anonymization overlay.
"""

from typing import Any

import cv2
import numpy as np

from uq_desktop_processor.image_processing.anonymization.config import AnonymizerConfig


def _apply_blur(
    padded_region_of_interest: np.ndarray,
    relative_core_box: tuple[int, int, int, int],
    blur_intensity: int,
) -> np.ndarray:
    """
    Apply elliptical anonymization using heavy downsampling and soft-edge Gaussian blurring.

    The region is first pixelated via aggressive downscale/upscale, then an elliptical mask
    with Gaussian-smoothed edges is used to alpha-blend the blurred core into the original
    background, producing natural-looking anonymization.

    :param padded_region_of_interest: Padded sub-image array containing the target object.
    :param relative_core_box: Bounding box ``(x1, y1, x2, y2)`` relative to the padded region.
    :param blur_intensity: Kernel size parameter controlling blur strength.
    :return: Anonymized ``uint8`` image array with the same shape as the input.

    Example::
        In: _apply_blur(roi_crop, (10, 10, 50, 30), 99)
        Out: anonymized uint8 image array of identical input shape
    """
    height, width = padded_region_of_interest.shape[:2]
    # Tiny crops cannot be downscaled/blurred meaningfully
    if height < 4 or width < 4:
        return padded_region_of_interest

    # 1. Pixelation: aggressive downscale destroys fine text / facial features
    shrink_divisor = max(4, min(20, blur_intensity // 8))
    small_width = max(2, width // shrink_divisor)
    small_height = max(2, height // shrink_divisor)
    downsampled_image = cv2.resize(padded_region_of_interest, (small_width, small_height), interpolation=cv2.INTER_AREA)
    # Upscale back to original size — result looks blocky / unreadable
    blurred_image = cv2.resize(downsampled_image, (width, height), interpolation=cv2.INTER_LINEAR)

    # 2. Extra Gaussian pass so the pixelation edges are soft, not blocky
    # Kernel must be odd; clamp to the smaller image side
    kernel_size = max(15, min(blur_intensity, min(height, width) | 1))
    if kernel_size % 2 == 0:
        kernel_size += 1
    blurred_image = cv2.GaussianBlur(blurred_image, (kernel_size, kernel_size), 0)

    # 3. Elliptical mask centered on the detection core (slightly smaller than the box)
    core_x1, core_y1, core_x2, core_y2 = relative_core_box
    center_x = (core_x1 + core_x2) // 2
    center_y = (core_y1 + core_y2) // 2
    axis_x = max(3, int((core_x2 - core_x1) * 0.65))
    axis_y = max(3, int((core_y2 - core_y1) * 0.65))

    mask = np.zeros((height, width), dtype=np.float32)
    cv2.ellipse(mask, (center_x, center_y), (axis_x, axis_y), 0.0, 0.0, 360.0, (1.0,), -1)

    # 4. Soften mask edges so the blend fades into the original background
    blend_kernel_size = max(7, min(kernel_size, (min(axis_x, axis_y) | 1)))
    if blend_kernel_size % 2 == 0:
        blend_kernel_size += 1
    soft_mask = np.asarray(
        cv2.GaussianBlur(mask, (blend_kernel_size, blend_kernel_size), 0)[:, :, np.newaxis],
        dtype=np.float32,
    )
    soft_mask = np.clip(soft_mask, 0.0, 1.0)

    # 5. Alpha-blend: mask=1 → blurred, mask=0 → original
    blended_result = blurred_image * soft_mask + padded_region_of_interest * (1.0 - soft_mask)
    return blended_result.astype(np.uint8)


def apply_anonymization_blur(
    image: np.ndarray,
    vehicle_boxes: list[list[Any]],
    plate_boxes: list[list[Any]],
    face_boxes: list[list[Any]],
    config: AnonymizerConfig,
) -> None:
    """
    Apply elliptical Gaussian blurring and optional debug bounding-box overlays in-place.

    Iterates over face and plate detections (filtered by ``config.blur_faces`` /
    ``config.blur_plates``), pads each region, and delegates to ``_apply_blur``.
    Vehicle boxes are drawn (but never blurred) when ``config.show_vehicle_boxes`` is set.

    :param image: Target BGR image array, modified in-place.
    :param vehicle_boxes: Bounding boxes for detected vehicles.
    :param plate_boxes: Bounding boxes for detected license plates.
    :param face_boxes: Bounding boxes for detected human faces.
    :param config: Configuration with blur toggles and debug-box flags.
    :return: ``None``. The input ``image`` is modified in place.

    Example::
        In: apply_anonymization_blur(image, vehicle_boxes, plate_boxes, face_boxes, config)
        Out: None (image array modified in-place)
    """
    image_height, image_width, _ = image.shape

    # Vehicles are guides for plate search — outline only, never blur the whole car
    if config.show_vehicle_boxes:
        for vehicle in vehicle_boxes:
            vx1, vy1, vx2, vy2 = vehicle[:4]
            cv2.rectangle(image, (vx1, vy1), (vx2, vy2), (255, 0, 0), 3)

    # Merge enabled target lists into one blur pass
    blur_targets: list[list[Any]] = []
    if config.blur_faces:
        blur_targets.extend(face_boxes)
    if config.blur_plates:
        blur_targets.extend(plate_boxes)

    for box in blur_targets:
        x1, y1, x2, y2 = box[:4]
        # Index 5 holds the category label ("face" / "plate") when present
        box_type = box[5] if len(box) > 5 else "unknown"
        box_width = x2 - x1
        box_height = y2 - y1

        # Extra padding around the box so the ellipse edge blends smoothly
        padding_x = max(10, int(box_width * 0.35))
        padding_y = max(10, int(box_height * 0.35))
        padded_x1 = max(0, x1 - padding_x)
        padded_y1 = max(0, y1 - padding_y)
        padded_x2 = min(image_width, x2 + padding_x)
        padded_y2 = min(image_height, y2 + padding_y)
        padded_region_of_interest = image[padded_y1:padded_y2, padded_x1:padded_x2]
        if padded_region_of_interest.size == 0:
            continue

        # Core box is expressed relative to the padded crop, not the full image
        core_x1 = x1 - padded_x1
        core_y1 = y1 - padded_y1
        core_x2 = x2 - padded_x1
        core_y2 = y2 - padded_y1
        image[padded_y1:padded_y2, padded_x1:padded_x2] = _apply_blur(
            padded_region_of_interest,
            (core_x1, core_y1, core_x2, core_y2),
            config.blur_intensity,
        )

        # Debug rectangles use the padded region (red=face, green=plate)
        should_draw_box = (box_type == "face" and config.show_face_boxes) or (
            box_type == "plate" and config.show_plate_boxes
        )
        if should_draw_box:
            color = (0, 0, 255) if box_type == "face" else (0, 255, 0)
            cv2.rectangle(image, (padded_x1, padded_y1), (padded_x2, padded_y2), color, 3)
