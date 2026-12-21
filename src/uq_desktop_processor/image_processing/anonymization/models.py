"""
Neural network model loading for the anonymization pipeline.
"""

import logging
from typing import Any, cast

from fast_alpr import ALPR
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from uq_desktop_processor.image_processing.anonymization.config import AnonymizerConfig

logger = logging.getLogger(__name__)


def load_detection_models(config: AnonymizerConfig) -> tuple[ALPR, YOLO, YOLO]:
    """
    Initialize ALPR, face detection YOLO, and vehicle detection YOLO models.

    Downloads face weights from HuggingFace Hub if not already cached, loads the
    COCO vehicle checkpoint through Ultralytics, moves YOLO models to the configured
    device, and optionally converts them to FP16.

    :param config: Anonymizer configuration containing device and precision settings.
    :return: Tuple of ``(alpr_detector, face_model, vehicle_model)``.

    Example::
        In: load_detection_models(AnonymizerConfig(device="cpu"))
        Out: (ALPR(...), YOLO(...), YOLO(...))
    """
    logger.info("Initializing anonymization models on device: %s", config.device.upper())

    # License plate detector + OCR (fast-alpr wraps YOLOv9 detector + MobileViT OCR)
    alpr_detector = ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="global-plates-mobile-vit-v2-model",
    )

    # Face weights live on HuggingFace; download once, then reuse the local cache
    face_model_path = hf_hub_download(repo_id="Bingsu/adetailer", filename="face_yolov8m.pt")
    face_model = YOLO(face_model_path).to(config.device)

    # COCO YOLOv8m — used only for car/motorcycle/bus/truck proposals
    vehicle_model = YOLO("yolov8m.pt").to(config.device)

    # Half precision on CUDA roughly doubles throughput with little accuracy loss
    # Ultralytics stubs type `.model` as str | None; at runtime it is an nn.Module
    if config.use_half:
        cast(Any, face_model.model).half()
        cast(Any, vehicle_model.model).half()

    return alpr_detector, face_model, vehicle_model
