"""
Loads checkpoints, image transforms, and calibration for fine-tuned evaluation.
"""

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import torch
from scipy.special import expit
from torchvision import transforms

from .defaults import MODEL_CATEGORY_ORDER
from .model import ViTMultiHead

log = logging.getLogger(__name__)

try:
    import timm
except Exception as import_error:
    # Provide a clear installation message if timm is missing
    raise RuntimeError("Install timm: pip install timm") from import_error


def _build_transform(model: ViTMultiHead, image_size: int) -> Callable[[Any], torch.Tensor]:
    """
    Build the preprocessing transform used for the fine-tuned model.

    Matches the training/validation pipeline: Resize → CenterCrop → ToTensor → Normalize
    (crop_pct = 1.0; shorter side scaled directly to ``image_size``).

    :param model: Loaded ViTMultiHead used to resolve backbone mean/std.
    :param image_size: Input image size expected by the model.
    :return: A torchvision-compatible transform function.

    Example::
        In: _build_transform(model, image_size)
        Out: function result returned for provided inputs
    """
    log.debug("Building transform for model (size: %s)", image_size)
    m_cfg = timm.data.resolve_data_config({}, model=model.backbone)
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(m_cfg["mean"], m_cfg["std"]),
        ]
    )


def _load_checkpoint_and_model(
    checkpoint_path: Path,
    model_name: str,
    device: torch.device,
    num_outputs: int,
) -> ViTMultiHead:
    """
    Load a fine-tuned ViTMultiHead model and restore weights from checkpoint.

    :param checkpoint_path: Path to a .pt checkpoint containing the saved state_dict.
    :param model_name: Name of the TIMM backbone.
    :param device: Torch device for model instantiation.
    :param num_outputs: Number of prediction heads (must match training).
    :return: Loaded and ready-to-evaluate ``ViTMultiHead`` instance.

    Example::
        In: _load_checkpoint_and_model(checkpoint_path, model_name, device, num_outputs)
        Out: function result returned for provided inputs
    """
    log.debug("Loading checkpoint from: %s", checkpoint_path)

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception as error:
        log.error("Failed to load checkpoint file: %s", error)
        raise

    model = ViTMultiHead(model_name, num_outputs=num_outputs).to(device)

    # Load weights and configure for inference
    try:
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            state_dict = checkpoint["model"]
            log.info("Detected dictionary checkpoint format (key 'model' found).")
        else:
            state_dict = checkpoint
            log.info("Detected direct state_dict checkpoint format.")

        typed_state_dict = cast(dict[str, Any], state_dict)
        # dynamic_img_size keeps native DINOv2 pos_embed; strict catches architecture mismatches
        model.load_state_dict(typed_state_dict, strict=True)

    except Exception as error:
        log.error("Error loading state_dict: %s", error)
        raise

    model.eval()

    log.info("Model loaded and ready for inference.")
    return model


def _load_calibrators(calibrators_dir: Path, category_order: Sequence[str]) -> dict[str, dict[str, Any]]:
    """
    Load calibrators and their metadata from the specified directory.

    Supports Bradley-Terry entries stored directly in ``calibrators_meta.json``
    as well as legacy ``.joblib`` isotonic models.

    :param calibrators_dir: Path to the directory containing metadata / .joblib files.
    :param category_order: Sequence of category names expected by the model.
    :return: A dictionary mapping each category to its calibrator model or a fallback.

    Example::
        In: _load_calibrators(calibrators_dir, category_order)
        Out: function result returned for provided inputs
    """
    meta_path = calibrators_dir / "calibrators_meta.json"
    meta: dict[str, Any] = {}

    # Attempt to load metadata that maps categories to specific files / BT params
    if meta_path.exists():
        try:
            with open(meta_path, encoding="utf-8") as meta_file:
                meta = json.load(meta_file)
        except Exception as error:
            log.warning("Failed to load calibration metadata: %s", error)

    calibrators: dict[str, dict[str, Any]] = {}

    for category_name in category_order:
        entry = meta.get(category_name)

        if isinstance(entry, dict) and entry.get("type") == "bradley_terry":
            alpha = entry.get("alpha")
            ref_quantiles = entry.get("ref_quantiles")
            if alpha is not None and ref_quantiles:
                calibrators[category_name] = {
                    "type": "bradley_terry",
                    "alpha": float(alpha),
                    "ref_quantiles": np.asarray(ref_quantiles, dtype=np.float64),
                }
                log.debug("Loaded Bradley-Terry calibrator for %s", category_name)
                continue

        # Legacy isotonic: retrieve filename from metadata or construct a default
        file_name_any = entry.get("file") if isinstance(entry, dict) else None
        file_name = (
            str(file_name_any)
            if isinstance(file_name_any, str) and file_name_any.strip()
            else f'calibrator_{category_name.replace(" ", "_")}.joblib'
        )
        calibrator_path = calibrators_dir / file_name

        if calibrator_path.exists():
            try:
                calibrators[category_name] = {
                    "type": "isotonic",
                    "model": cast(Any, joblib.load(calibrator_path)),
                }
                log.debug("Loaded isotonic calibrator for %s", category_name)
                continue
            except Exception as error:
                log.warning("Could not load calibrator file %s: %s", file_name, error)

        # Set fallback if the file is missing or corrupted
        calibrators[category_name] = {"type": "fallback"}

    return calibrators


def _apply_calibration(
    raw_score_vector: np.ndarray,
    calibrators: dict[str, dict[str, Any]],
    category_order: Sequence[str],
) -> dict[str, float]:
    """
    Apply category-specific calibration to raw model outputs.

    Supported calibration types:
      • bradley_terry – expected win-rate vs reference quantiles
      • pchip – monotonic cubic Hermite spline
      • isotonic – isotonic regression model
      • minmax – simple linear normalization
      • fallback – heuristic scaling

    Raw scores are always indexed by ``MODEL_CATEGORY_ORDER`` so that a filtered
    or reordered ``category_order`` does not remake neuron → category mapping.

    :param raw_score_vector: Raw predictions for all model heads (length 6).
    :param calibrators: Per-category calibrator configuration.
    :param category_order: Categories to include in the result (filter / display order).
    :return: Mapping category → calibrated probability in [0, 100].

    Example::
        In: _apply_calibration(raw_score_vector, calibrators, category_order)
        Out: function result returned for provided inputs
    """
    calibrated_probabilities: dict[str, float] = {}

    for category_name in category_order:
        model_idx = list(MODEL_CATEGORY_ORDER).index(category_name)
        calibrator_spec = calibrators.get(category_name, {"type": "fallback"})
        raw_value = float(raw_score_vector[model_idx])

        # Bradley-Terry expected win rate vs reference quantiles
        if calibrator_spec.get("type") == "bradley_terry":
            alpha = float(calibrator_spec["alpha"])
            ref_q = calibrator_spec["ref_quantiles"]
            calibrated_probabilities[category_name] = float(100.0 * np.mean(expit(alpha * (raw_value - ref_q))))

        # PCHIP interpolation
        elif calibrator_spec.get("type") == "pchip" and "model" in calibrator_spec:
            pchip_model = calibrator_spec["model"]
            calibrated_value = float(pchip_model(raw_value))
            calibrated_probabilities[category_name] = float(np.clip(calibrated_value, 0.0, 100.0))

        # Isotonic regression
        elif calibrator_spec.get("type") == "isotonic" and "model" in calibrator_spec:
            calibrated_probabilities[category_name] = float(calibrator_spec["model"].predict([raw_value])[0])

        # Min–max normalization
        elif calibrator_spec.get("type") == "minmax":
            lower_bound = float(calibrator_spec["x_lo"])
            upper_bound = float(calibrator_spec["x_hi"])

            if upper_bound <= lower_bound:
                # Invalid calibrator — fall back to neutral midpoint
                calibrated_probabilities[category_name] = 50.0
            else:
                normalized_value = (raw_value - lower_bound) / (upper_bound - lower_bound)
                calibrated_probabilities[category_name] = float(np.clip(100.0 * normalized_value, 0.0, 100.0))

        # Fallback heuristic: crude linear scaling
        else:
            calibrated_probabilities[category_name] = float(np.clip(50.0 + 25.0 * raw_value, 0.0, 100.0))

    return calibrated_probabilities


def _iter_image_paths(images_dir: Path) -> list[Path]:
    """
    Gather all valid image paths from a directory and its subdirectories.

    Recognizes .jpg, .jpeg, .png (case-insensitive). Walks nested folders so
    sorted crop trees (e.g. per-street subdirs) are included.

    :param images_dir: Root directory containing images.
    :return: Sorted list of path objects.

    Example::
        In: _iter_image_paths(images_dir)
        Out: function result returned for provided inputs
    """
    valid_extensions = {".jpg", ".jpeg", ".png"}
    root = Path(images_dir)

    log.info("Scanning for images under: %s (including subfolders)", root)

    image_paths = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in valid_extensions)

    if image_paths:
        subdir_count = len({path.parent for path in image_paths})
        log.info("Found %s images across %s folder(s).", len(image_paths), subdir_count)

    return image_paths
