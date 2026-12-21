"""
Panorama anonymization: detect faces and license plates, blur them, and save results.
"""

from uq_desktop_processor.image_processing.anonymization.config import (
    AnonymizationRunSummary,
    AnonymizerConfig,
)
from uq_desktop_processor.image_processing.anonymization.run import (
    anonymize_image_folder,
    process_single_panorama,
)

__all__ = [
    "AnonymizationRunSummary",
    "AnonymizerConfig",
    "anonymize_image_folder",
    "process_single_panorama",
]
