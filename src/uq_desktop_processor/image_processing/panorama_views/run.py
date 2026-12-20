"""
Batch orchestrator: crop perspective views from every panorama in a folder tree.
"""

import logging
from pathlib import Path

from uq_desktop_processor.image_processing.panorama_views.config import ViewCropConfig, ViewCropRunSummary
from uq_desktop_processor.image_processing.panorama_views.crop import expected_view_paths, process_panorama

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _is_relative_to(path: Path, root: Path) -> bool:
    """
    Return True when ``path`` is inside ``root``.

    :param path: Candidate file or directory.
    :param root: Directory that may contain ``path``.
    :return: Whether ``path`` resolves under ``root``.

    Example::
        In: _is_relative_to(Path("out/a.jpg"), Path("out"))
        Out: True
    """
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def discover_panorama_files(input_dir: Path, output_dir: Path, recursive: bool) -> list[Path]:
    """
    Collect supported panorama files from ``input_dir``.

    Files that already live under ``output_dir`` are ignored so a nested output
    folder is not treated as source imagery.

    :param input_dir: Folder with source panoramas.
    :param output_dir: Crop output folder, excluded from discovery.
    :param recursive: If True, include nested subfolders.
    :return: Sorted list of panorama paths.

    Example::
        In: discover_panorama_files(Path("in"), Path("out"), True)
        Out: [Path("in/day1/a.jpg"), ...]
    """
    iterator = input_dir.rglob("*") if recursive else input_dir.glob("*")
    files = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS and not _is_relative_to(path, output_dir)
    ]
    return sorted(files)


def _views_already_exist(source_path: Path, output_dir: Path, config: ViewCropConfig) -> bool:
    """
    Return True when every expected crop for ``source_path`` already exists and is non-empty.

    :param source_path: Source panorama whose view files should be checked.
    :param output_dir: Destination folder for this panorama's crops.
    :param config: Crop configuration used to build the expected filenames.
    :return: Whether all four non-empty view files are already present.

    Example::
        In: _views_already_exist(Path("pano.jpg"), Path("views"), ViewCropConfig())
        Out: False
    """
    # Empty files count as missing so a crashed write is retried
    return all(
        path.exists() and path.stat().st_size > 0 for path in expected_view_paths(source_path, output_dir, config)
    )


def crop_panorama_folder(config: ViewCropConfig) -> ViewCropRunSummary:
    """
    Crop four diagonal views from every supported panorama in the configured input folder.

    When ``config.recursive`` is True, the relative folder tree is recreated under
    ``output_dir``. Existing complete view sets are skipped unless overwrite mode is on.

    :param config: Paths and crop geometry for the batch run.
    :return: Summary dataclass with processed, skipped, and failed counts.
    :raises ValueError: If the input directory does not exist.

    Example::
        In: crop_panorama_folder(ViewCropConfig(input_dir="./in", output_dir="./views"))
        Out: ViewCropRunSummary(processed_images=12, views_written=48, ...)
    """
    input_dir = Path(config.input_dir).expanduser().resolve()
    output_dir = Path(config.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    panorama_files = discover_panorama_files(input_dir, output_dir, config.recursive)
    skipped_count = 0
    processed_count = 0
    failed_count = 0
    views_written = 0

    logger.info(
        "Found %d panoramas. Cropping %dx%d views (FOV %.1f deg, pitch %.1f deg).",
        len(panorama_files),
        config.crop_size,
        config.crop_size,
        config.fov_deg,
        config.pitch_deg,
    )

    for index, image_path in enumerate(panorama_files, start=1):
        relative_folder = image_path.parent.relative_to(input_dir) if config.recursive else Path()
        target_output_dir = output_dir / relative_folder

        if not config.overwrite_existing and _views_already_exist(image_path, target_output_dir, config):
            skipped_count += 1
            continue

        logger.info("[%d/%d] Cropping views from: %s", index, len(panorama_files), image_path.relative_to(input_dir))
        try:
            written = process_panorama(image_path, target_output_dir, config)
        except Exception as error:
            failed_count += 1
            logger.error("Failed to crop panorama %s: %s", image_path.name, error)
            continue

        processed_count += 1
        views_written += len(written)

    logger.info("Panorama view cropping finished.")
    return ViewCropRunSummary(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        total_images=len(panorama_files),
        processed_images=processed_count,
        skipped_images=skipped_count,
        failed_images=failed_count,
        views_written=views_written,
        crop_size=config.crop_size,
        fov_deg=config.fov_deg,
        pitch_deg=config.pitch_deg,
        camera_yaw_offset=config.camera_yaw_offset,
        overwrite_existing=config.overwrite_existing,
        recursive=config.recursive,
    )
