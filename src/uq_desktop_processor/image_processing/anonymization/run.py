"""
Batch orchestrator: iterate over a folder, detect, blur, and save anonymized images.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from fast_alpr import ALPR
from ultralytics import YOLO

from uq_desktop_processor.image_processing.anonymization.blur import apply_anonymization_blur
from uq_desktop_processor.image_processing.anonymization.config import (
    AnonymizationRunSummary,
    AnonymizerConfig,
)
from uq_desktop_processor.image_processing.anonymization.detection import detect_objects_hybrid
from uq_desktop_processor.image_processing.anonymization.io import save_image_with_exif
from uq_desktop_processor.image_processing.anonymization.models import load_detection_models

logger = logging.getLogger(__name__)


def process_single_panorama(
    image_path: Path | str,
    alpr_detector: ALPR,
    face_model: YOLO,
    vehicle_model: YOLO,
    config: AnonymizerConfig,
) -> np.ndarray | None:
    """
    Load a single panorama image, execute multi-pass detection, and apply privacy anonymization.

    :param image_path: Path to the source panorama file.
    :param alpr_detector: Initialized ALPR model instance.
    :param face_model: Loaded face detection YOLO model.
    :param vehicle_model: Loaded vehicle detection YOLO model.
    :param config: Processing parameters configuration.
    :return: Anonymized BGR image array, or None if loading fails.

    Example::
        In: process_single_panorama('photo.jpg', alpr, face_model, vehicle_model, config)
        Out: anonymized uint8 BGR image array
    """
    source_path = Path(image_path)

    # OpenCV returns None for missing/corrupt files instead of raising
    original_image = cv2.imread(str(source_path))
    if original_image is None:
        logger.error("Failed to read image file from disk: %s", source_path)
        return None

    # Detect on the original; blur only the working copy
    output_image = original_image.copy()

    # Pass order matters: plates are searched inside vehicle crops
    vehicles, plates, faces = detect_objects_hybrid(alpr_detector, face_model, vehicle_model, original_image, config)

    # Mutates output_image in place (blur + optional debug rectangles)
    apply_anonymization_blur(output_image, vehicles, plates, faces, config)
    return output_image


def anonymize_image_folder(config: AnonymizerConfig) -> AnonymizationRunSummary:
    """
    Batch anonymize all supported images in the configured input folder.

    Discovers ``.jpg``, ``.jpeg``, and ``.png`` files in ``config.input_dir`` (top level only),
    optionally skips already-processed outputs, loads detection models once, and processes
    each image sequentially while saving results to disk via a background thread pool.
    Output files keep the source filename; pixel data is JPEG-encoded by
    ``save_image_with_exif``.

    :param config: Full anonymization configuration (paths, thresholds, device, toggles).
    :return: Summary dataclass with counts of processed, skipped, and failed images.
    :raises ValueError: If the input directory does not exist or no blur target is enabled.

    Example::
        In: anonymize_image_folder(AnonymizerConfig(input_dir='./in', output_dir='./out'))
        Out: AnonymizationRunSummary(total_images=50, processed_images=48, ...)
    """
    # Normalize ~ and relative paths; create output tree if missing
    input_dir = Path(config.input_dir).expanduser().resolve()
    output_dir = Path(config.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    # Nothing useful to do if both blur targets are off
    if not config.blur_faces and not config.blur_plates:
        raise ValueError("Enable at least one anonymization target: faces and/or plates.")

    # Flat folder only — subdirectories are ignored on purpose
    supported_extensions = (".jpg", ".jpeg", ".png")
    all_files = [path for path in input_dir.glob("*") if path.suffix.lower() in supported_extensions]

    # Skip non-empty outputs unless overwrite mode is on (resume-friendly runs)
    files_to_process: list[Path] = []
    skipped_count = 0
    for file_path in all_files:
        output_path = output_dir / file_path.name
        if not config.overwrite_existing and output_path.exists() and output_path.stat().st_size > 0:
            skipped_count += 1
            continue
        files_to_process.append(file_path)

    logger.info(
        "Found %d images. Skipping %d existing. Processing %d images.",
        len(all_files),
        skipped_count,
        len(files_to_process),
    )

    # Avoid loading heavy models when the queue is empty
    if not files_to_process:
        return AnonymizationRunSummary(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            total_images=len(all_files),
            processed_images=0,
            skipped_images=skipped_count,
            failed_images=0,
            overwrite_existing=config.overwrite_existing,
            blur_faces=config.blur_faces,
            blur_plates=config.blur_plates,
            device=config.device,
        )

    # Load once and reuse for the whole batch (weights stay on GPU/CPU)
    alpr_detector, face_model, vehicle_model = load_detection_models(config)
    save_futures = []
    failed_count = 0
    processed_count = 0

    # Inference is sequential (GPU); JPEG+EXIF writes run in parallel threads
    with ThreadPoolExecutor(max_workers=config.num_save_threads) as executor:
        for index, file_path in enumerate(files_to_process, start=1):
            logger.info("[%d/%d] Processing image: %s", index, len(files_to_process), file_path.name)
            processed_image = process_single_panorama(file_path, alpr_detector, face_model, vehicle_model, config)
            if processed_image is None:
                failed_count += 1
                continue

            # Keep the original filename in the output folder
            destination_path = output_dir / file_path.name
            future = executor.submit(save_image_with_exif, file_path, destination_path, processed_image)
            save_futures.append(future)
            processed_count += 1

        # Drain the pool so every write (and any I/O error) finishes before summary
        logger.info("Waiting for background disk writes and EXIF metadata processing...")
        for future in as_completed(save_futures):
            future.result()

    logger.info("Anonymization pipeline finished successfully.")
    return AnonymizationRunSummary(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        total_images=len(all_files),
        processed_images=processed_count,
        skipped_images=skipped_count,
        failed_images=failed_count,
        overwrite_existing=config.overwrite_existing,
        blur_faces=config.blur_faces,
        blur_plates=config.blur_plates,
        device=config.device,
    )
