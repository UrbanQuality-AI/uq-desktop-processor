"""
Multi-pass object detection over 360° panoramas: vehicles, plates, and faces.
"""

from typing import Any

import cv2
import numpy as np
from fast_alpr import ALPR
from ultralytics import YOLO

from uq_desktop_processor.image_processing.anonymization.config import AnonymizerConfig


def _extract_yolo_detections(result: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Pull xyxy / conf / cls arrays from one Ultralytics result.

    Ultralytics stubs type results as ``Results | Tensor``, so we accept ``Any``
    and guard against missing ``boxes``.

    :param result: Single prediction object from ``YOLO(...)``.
    :return: ``(xyxy, conf, cls)``; ``cls`` is ``None`` when absent.

    Example::
        In: _extract_yolo_detections(yolo_result)
        Out: (xyxy_array, conf_array, cls_array_or_none)
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        empty = np.empty((0, 4), dtype=np.float32)
        return empty, np.empty((0,), dtype=np.float32), None
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy() if getattr(boxes, "cls", None) is not None else None
    return xyxy, conf, cls


def _is_valid_face_bounding_box(width: int, height: int, minimum_size: int = 12) -> bool:
    """
    Validate bounding box dimensions against aspect ratio and size constraints for human faces.

    :param width: Box width in pixels.
    :param height: Box height in pixels.
    :param minimum_size: Minimum acceptable side length.
    :return: True if bounding box matches facial geometric constraints, False otherwise.

    Example::
        In: _is_valid_face_bounding_box(30, 40)
        Out: True
    """
    if width < minimum_size or height < minimum_size:
        return False
    # Faces are roughly portrait-shaped; reject very wide/flat false positives
    aspect_ratio = height / max(1, width)
    return 0.65 <= aspect_ratio <= 2.2


def _is_valid_plate_bounding_box(width: int, height: int, confidence: float, ocr_text: str = "") -> bool:
    """
    Validate license plate bounding box using geometric ratio and confidence checks.

    :param width: Box width in pixels.
    :param height: Box height in pixels.
    :param confidence: Detection confidence score.
    :param ocr_text: Text extracted by the OCR stage.
    :return: True if box passes validation criteria, False otherwise.

    Example::
        In: _is_valid_plate_bounding_box(100, 30, 0.8, "ABC1234")
        Out: True
    """
    # Hard size floor — smaller blobs are almost never readable plates
    if width < 10 or height < 6:
        return False

    # Plates are usually wider than tall; extreme ratios are noise
    aspect_ratio = width / max(1, height)
    if aspect_ratio < 0.5 or aspect_ratio > 6.5:
        return False

    # High-confidence detections pass outright.
    # Weak ones need OCR text or at least a wider-than-tall shape.
    has_ocr_text = bool(ocr_text and len(ocr_text.strip()) >= 1)
    if confidence >= 0.50:
        return True
    if not has_ocr_text and aspect_ratio < 1.1:
        return False
    return True


def _pad_360_panorama(image: np.ndarray, padding_width: int) -> np.ndarray:
    """
    Apply wrap-border padding horizontally to preserve detection continuity at 360° panorama seams.

    :param image: Input image array.
    :param padding_width: Horizontal padding width in pixels.
    :return: Border-wrapped padded image array.

    Example::
        In: _pad_360_panorama(image_array, 300)
        Out: padded image array with added right border
    """
    # BORDER_WRAP copies left pixels onto the right so seam objects stay whole in tiles
    return cv2.copyMakeBorder(image, 0, 0, 0, padding_width, cv2.BORDER_WRAP)


def _generate_image_tiles(padded_image: np.ndarray, slice_size: int, overlap_size: int) -> list[dict[str, Any]]:
    """
    Generate sliding-window image tiles with coordinate offsets from the input array.

    :param padded_image: Source padded image array.
    :param slice_size: Tile dimension side length.
    :param overlap_size: Overlap size between adjacent tiles.
    :return: List of dictionaries containing tile image crop and offset coordinates.

    Example::
        In: _generate_image_tiles(padded_image, 1024, 300)
        Out: [{"crop": array, "x1": 0, "y1": 0}, ...]
    """
    padded_height, padded_width, _ = padded_image.shape
    # Step so neighbouring tiles share `overlap_size` pixels
    stride_step = max(1, slice_size - overlap_size)
    tiles: list[dict[str, Any]] = []

    for y_offset in range(0, max(1, padded_height), stride_step):
        for x_offset in range(0, max(1, padded_width), stride_step):
            # Clamp the far corner, then back up so every tile is slice_size×slice_size
            x2 = min(x_offset + slice_size, padded_width)
            y2 = min(y_offset + slice_size, padded_height)
            x1 = max(0, x2 - slice_size)
            y1 = max(0, y2 - slice_size)
            tiles.append({"crop": padded_image[y1:y2, x1:x2], "x1": x1, "y1": y1})

    return tiles


def _map_bounding_box_to_global(
    box_x1: float,
    box_y1: float,
    box_x2: float,
    box_y2: float,
    confidence_score: float,
    offset_x: int,
    offset_y: int,
    original_width: int,
    box_type: str,
    maximum_box_size: int = 400,
    minimum_face_size: int = 12,
) -> list[list[Any]]:
    """
    Map tile-relative bounding box coordinates back to full panorama coordinate space.

    Handles wrap-around at the panorama seam by splitting boxes that cross the boundary
    into two separate entries.

    :param box_x1: Tile-relative start X coordinate.
    :param box_y1: Tile-relative start Y coordinate.
    :param box_x2: Tile-relative end X coordinate.
    :param box_y2: Tile-relative end Y coordinate.
    :param confidence_score: Detection confidence.
    :param offset_x: Tile horizontal origin offset.
    :param offset_y: Tile vertical origin offset.
    :param original_width: Original image width before padding.
    :param box_type: Target category identifier (``"vehicle"``, ``"face"``, ``"plate"``).
    :param maximum_box_size: Threshold to discard unrealistically large boxes.
    :param minimum_face_size: Minimum allowed face dimension.
    :return: List of mapped global bounding box entries ``[x1, y1, x2, y2, score, type]``.

    Example::
        In: _map_bounding_box_to_global(10, 10, 50, 50, 0.9, 100, 200, 4000, "face")
        Out: [[110, 210, 150, 250, 0.9, "face"]]
    """
    box_width = box_x2 - box_x1
    box_height = box_y2 - box_y1
    if box_width <= 0 or box_height <= 0:
        return []
    # Vehicles can be large; faces/plates that fill half the tile are almost always junk
    if box_type != "vehicle" and (box_width > maximum_box_size or box_height > maximum_box_size):
        return []
    if box_type == "face" and not _is_valid_face_bounding_box(
        int(box_width), int(box_height), minimum_size=minimum_face_size
    ):
        return []

    # % original_width wraps detections that landed in the padded right strip
    global_x1 = int(box_x1 + offset_x) % original_width
    global_y1 = int(box_y1 + offset_y)
    global_x2 = int(box_x2 + offset_x) % original_width
    global_y2 = int(box_y2 + offset_y)

    # x1 > x2 after wrap ⇒ the box straddles the 0°/360° seam → emit two halves
    if global_x1 > global_x2:
        return [
            [global_x1, global_y1, original_width, global_y2, confidence_score, box_type],
            [0, global_y1, global_x2, global_y2, confidence_score, box_type],
        ]

    return [[global_x1, global_y1, global_x2, global_y2, confidence_score, box_type]]


def _apply_non_max_suppression(boxes_with_scores: list[list[Any]], iou_threshold: float = 0.3) -> list[list[Any]]:
    """
    Perform Non-Maximum Suppression to filter overlapping detection bounding boxes.

    :param boxes_with_scores: List of ``[x1, y1, x2, y2, score, type]`` candidates.
    :param iou_threshold: Intersection over Union threshold for suppression.
    :return: Pruned list of bounding box entries.

    Example::
        In: _apply_non_max_suppression(candidate_boxes, 0.3)
        Out: filtered list of bounding boxes
    """
    if not boxes_with_scores:
        return []

    # OpenCV NMS expects [x, y, w, h], not [x1, y1, x2, y2]
    formatted_boxes = [[box[0], box[1], box[2] - box[0], box[3] - box[1]] for box in boxes_with_scores]
    confidence_scores = [float(box[4]) for box in boxes_with_scores]
    # score_threshold=0.25 is a second, NMS-local floor under the per-class config thresholds
    surviving_indices = cv2.dnn.NMSBoxes(
        formatted_boxes, confidence_scores, score_threshold=0.25, nms_threshold=iou_threshold
    )
    if len(surviving_indices) == 0:
        return []
    # NMSBoxes may return ndarray / list / nested list depending on OpenCV version
    flat_indices = np.asarray(surviving_indices).reshape(-1)
    return [boxes_with_scores[int(index)] for index in flat_indices]


def detect_objects_hybrid(
    alpr_detector: ALPR,
    face_model: YOLO,
    vehicle_model: YOLO,
    image: np.ndarray,
    config: AnonymizerConfig,
) -> tuple[list[list[Any]], list[list[Any]], list[list[Any]]]:
    """
    Run multi-pass detection pipeline across a full panorama and sliding-window sub-tiles.

    Pass 1 detects vehicles (full image + tiled), pass 2 searches for license plates
    inside each vehicle crop via ALPR, and pass 3 detects faces (full image + tiled).
    Each pass applies NMS independently.

    :param alpr_detector: Initialized ALPR detection instance.
    :param face_model: Loaded face detection YOLO model.
    :param vehicle_model: Loaded vehicle detection YOLO model.
    :param image: Input BGR image array.
    :param config: Configuration with thresholds, tile sizes, and device settings.
    :return: Tuple of ``(vehicle_boxes, plate_boxes, face_boxes)``.

    Example::
        In: detect_objects_hybrid(alpr, face_model, vehicle_model, image, config)
        Out: (vehicle_boxes, plate_boxes, face_boxes)
    """
    image_width = image.shape[1]
    plate_boxes: list[list[Any]] = []
    face_boxes: list[list[Any]] = []
    vehicle_boxes: list[list[Any]] = []

    # Ultralytics YOLO expects RGB; OpenCV loads BGR
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # --- Pass 1a: vehicles on the full frame (catches large nearby cars) ---
    full_vehicle_results = vehicle_model(rgb_image, conf=config.confidence_vehicle, device=config.device, verbose=False)
    for result in full_vehicle_results:
        boxes, confidences, classes = _extract_yolo_detections(result)
        if classes is None:
            continue
        for box, confidence, class_idx in zip(boxes, confidences, classes, strict=False):
            # Keep only COCO vehicle classes (car / motorcycle / bus / truck)
            if int(class_idx) in config.vehicle_classes:
                box_x1, box_y1, box_x2, box_y2 = box
                vehicle_boxes.append([int(box_x1), int(box_y1), int(box_x2), int(box_y2), float(confidence), "vehicle"])

    # --- Pass 1b: vehicles on sliding tiles (catches distant / seam-split cars) ---
    padded_vehicle_image = _pad_360_panorama(rgb_image, config.slice_size_alpr)
    vehicle_tiles = _generate_image_tiles(padded_vehicle_image, config.slice_size_alpr, config.overlap_alpr)
    for index in range(0, len(vehicle_tiles), config.batch_size):
        batch_tiles = vehicle_tiles[index : index + config.batch_size]
        batch_crops = [tile["crop"] for tile in batch_tiles]
        tile_vehicle_results = vehicle_model(
            batch_crops, conf=config.confidence_vehicle, device=config.device, verbose=False
        )
        for tile, result in zip(batch_tiles, tile_vehicle_results, strict=False):
            boxes, confidences, classes = _extract_yolo_detections(result)
            if classes is None:
                continue
            for box, confidence, class_idx in zip(boxes, confidences, classes, strict=False):
                if int(class_idx) in config.vehicle_classes:
                    box_x1, box_y1, box_x2, box_y2 = box
                    # Remap tile-local coords → full panorama (handles seam wrap)
                    vehicle_boxes.extend(
                        _map_bounding_box_to_global(
                            box_x1,
                            box_y1,
                            box_x2,
                            box_y2,
                            float(confidence),
                            tile["x1"],
                            tile["y1"],
                            image_width,
                            "vehicle",
                            config.max_box_size,
                            config.min_face_size,
                        )
                    )

    # Drop duplicate vehicle proposals from full-frame + tile overlap
    final_vehicles = _apply_non_max_suppression(vehicle_boxes, iou_threshold=0.4)

    # --- Pass 2: ALPR only inside vehicle crops (cheaper + fewer false plates) ---
    for vehicle in final_vehicles:
        vehicle_x1, vehicle_y1, vehicle_x2, vehicle_y2 = vehicle[:4]
        vehicle_crop = rgb_image[vehicle_y1:vehicle_y2, vehicle_x1:vehicle_x2]
        if vehicle_crop.size == 0:
            continue
        plate_predictions = alpr_detector.predict(vehicle_crop)
        for prediction in plate_predictions:
            box_x1, box_y1, box_x2, box_y2 = prediction.detection.bounding_box
            confidence = float(prediction.detection.confidence)
            ocr_text = prediction.ocr.text if prediction.ocr else ""
            box_width = box_x2 - box_x1
            box_height = box_y2 - box_y1
            if (
                confidence >= config.confidence_plate
                and box_width <= config.max_box_size
                and box_height <= config.max_box_size
                and _is_valid_plate_bounding_box(int(box_width), int(box_height), confidence, ocr_text)
            ):
                # Offset plate coords from the crop back into panorama space
                plate_boxes.append(
                    [
                        vehicle_x1 + int(box_x1),
                        vehicle_y1 + int(box_y1),
                        vehicle_x1 + int(box_x2),
                        vehicle_y1 + int(box_y2),
                        confidence,
                        "plate",
                    ]
                )

    final_plates = _apply_non_max_suppression(plate_boxes, iou_threshold=0.3)

    # --- Pass 3a: faces on the full frame ---
    full_face_results = face_model(rgb_image, conf=config.confidence_face, device=config.device, verbose=False)
    for result in full_face_results:
        boxes, confidences, _classes = _extract_yolo_detections(result)
        for box, confidence in zip(boxes, confidences, strict=False):
            box_x1, box_y1, box_x2, box_y2 = box
            box_width = box_x2 - box_x1
            box_height = box_y2 - box_y1
            if (
                box_width <= config.max_box_size
                and box_height <= config.max_box_size
                and _is_valid_face_bounding_box(int(box_width), int(box_height), minimum_size=config.min_face_size)
            ):
                face_boxes.append([int(box_x1), int(box_y1), int(box_x2), int(box_y2), float(confidence), "face"])

    # --- Pass 3b: faces on sliding tiles (small / distant pedestrians) ---
    padded_face_image = _pad_360_panorama(rgb_image, config.slice_size_face)
    face_tiles = _generate_image_tiles(padded_face_image, config.slice_size_face, config.overlap_face)
    for index in range(0, len(face_tiles), config.batch_size):
        batch_tiles = face_tiles[index : index + config.batch_size]
        batch_crops = [tile["crop"] for tile in batch_tiles]
        tile_face_results = face_model(batch_crops, conf=config.confidence_face, device=config.device, verbose=False)
        for tile, result in zip(batch_tiles, tile_face_results, strict=False):
            boxes, confidences, _classes = _extract_yolo_detections(result)
            for box, confidence in zip(boxes, confidences, strict=False):
                box_x1, box_y1, box_x2, box_y2 = box
                face_boxes.extend(
                    _map_bounding_box_to_global(
                        box_x1,
                        box_y1,
                        box_x2,
                        box_y2,
                        float(confidence),
                        tile["x1"],
                        tile["y1"],
                        image_width,
                        "face",
                        config.max_box_size,
                        config.min_face_size,
                    )
                )

    final_faces = _apply_non_max_suppression(face_boxes, iou_threshold=0.3)
    return final_vehicles, final_plates, final_faces
