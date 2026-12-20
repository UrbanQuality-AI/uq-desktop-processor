"""
Configuration dataclasses for the anonymization pipeline.
"""

from dataclasses import asdict, dataclass, field
from typing import Any

import torch


@dataclass
class AnonymizerConfig:
    """
    Runtime configuration for panorama privacy anonymization.

    :ivar input_dir: Directory containing input panorama images.
    :ivar output_dir: Directory where anonymized panoramas will be saved.
    :ivar overwrite_existing: If True, re-process and overwrite already anonymized files.
    :ivar blur_faces: If True, detected faces will be blurred.
    :ivar blur_plates: If True, detected license plates will be blurred.
    :ivar batch_size: Tile processing batch size for neural network inference.
    :ivar num_save_threads: Number of background threads for image writing and EXIF copying.
    :ivar show_vehicle_boxes: If True, draws blue bounding boxes around detected vehicles.
    :ivar show_plate_boxes: If True, draws green bounding boxes around license plate regions.
    :ivar show_face_boxes: If True, draws red bounding boxes around detected faces.
    :ivar slice_size_alpr: Tile side length (px) for the ALPR vehicle sliding-window pass.
    :ivar overlap_alpr: Overlap (px) between adjacent ALPR sliding-window tiles.
    :ivar confidence_plate: Minimum confidence threshold for license plate detections.
    :ivar slice_size_face: Tile side length (px) for the face detection sliding-window pass.
    :ivar overlap_face: Overlap (px) between adjacent face detection tiles.
    :ivar confidence_face: Minimum confidence threshold for face detections.
    :ivar confidence_vehicle: Minimum confidence threshold for vehicle detections.
    :ivar vehicle_classes: COCO class indices corresponding to vehicles (car, motorcycle, bus, truck).
    :ivar blur_intensity: Kernel size parameter for the Gaussian blurring pass.
    :ivar max_box_size: Maximum side length for a face/plate box before discarding.
    :ivar min_face_size: Minimum dimension (px) for face bounding boxes.
    :ivar device: Execution device (``"cuda"`` or ``"cpu"``).
    :ivar use_half: Whether half-precision (FP16) inference is enabled (derived, not user-set).

    Example::
        In: AnonymizerConfig(input_dir="./data/input", output_dir="./data/output")
        Out: AnonymizerConfig instance with default processing parameters
    """

    input_dir: str = "./photo_samples/100"
    output_dir: str = "./anonymized_photos/100"
    overwrite_existing: bool = False
    blur_faces: bool = True
    blur_plates: bool = True
    batch_size: int = 16
    num_save_threads: int = 4
    show_vehicle_boxes: bool = False
    show_plate_boxes: bool = False
    show_face_boxes: bool = False
    slice_size_alpr: int = 1024
    overlap_alpr: int = 300
    confidence_plate: float = 0.35
    slice_size_face: int = 640
    overlap_face: int = 200
    confidence_face: float = 0.35
    confidence_vehicle: float = 0.35
    vehicle_classes: set[int] = field(default_factory=lambda: {2, 3, 5, 7})
    blur_intensity: int = 99
    max_box_size: int = 400
    min_face_size: int = 12
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_half: bool = field(init=False)

    def __post_init__(self) -> None:
        """
        Normalize device, precision, blur kernel size, and worker counts.

        Resolves ``device="auto"`` (or empty) to CUDA when available, enables FP16
        only on GPU, forces an odd ``blur_intensity`` of at least 15, and clamps
        ``batch_size`` / ``num_save_threads`` to at least 1.

        Example::
            In: AnonymizerConfig(device="auto", blur_intensity=98).__post_init__()
            Out: config.device is "cuda" or "cpu"; config.blur_intensity == 99
        """
        # Resolve "auto"/empty to CUDA when available, otherwise CPU
        if self.device in ("auto", ""):
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # FP16 only pays off on GPU; keep FP32 on CPU
        self.use_half = self.device == "cuda"

        # Gaussian kernels must be odd and at least 15 px
        self.blur_intensity = max(15, int(self.blur_intensity) | 1)

        # Guard against zero/negative worker counts from the GUI
        self.batch_size = max(1, int(self.batch_size))
        self.num_save_threads = max(1, int(self.num_save_threads))


@dataclass
class AnonymizationRunSummary:
    """
    Aggregate results of a batch anonymization run.

    :ivar input_dir: Resolved source directory path.
    :ivar output_dir: Resolved output directory path.
    :ivar total_images: Number of supported image files found in the input directory.
    :ivar processed_images: Number of images successfully anonymized in this run.
    :ivar skipped_images: Number of images skipped (already existed in output).
    :ivar failed_images: Number of images that failed to load or process.
    :ivar overwrite_existing: Whether overwrite mode was active.
    :ivar blur_faces: Whether face blurring was enabled.
    :ivar blur_plates: Whether plate blurring was enabled.
    :ivar device: Torch device used for inference.

    Example::
        In: summary.to_dict()["processed_images"]
        Out: 42
    """

    input_dir: str
    output_dir: str
    total_images: int
    processed_images: int
    skipped_images: int
    failed_images: int
    overwrite_existing: bool
    blur_faces: bool
    blur_plates: bool
    device: str

    def to_dict(self) -> dict[str, Any]:
        """
        Convert summary to a plain dictionary for GUI display and serialization.

        :return: Flat dictionary with all summary fields.

        Example::
            In: AnonymizationRunSummary(...).to_dict()
            Out: {"input_dir": "...", "output_dir": "...", "total_images": 100, ...}
        """
        return asdict(self)
