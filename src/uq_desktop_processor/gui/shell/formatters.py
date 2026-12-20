"""
Small string formatting helpers for pipeline status and shell UI labels.
"""

from pathlib import Path
from typing import Any

import numpy as np

from uq_desktop_processor.gui.map_view.geo import polyline_geodesic_length_m
from uq_desktop_processor.street_view_analysis import EulerRoutesResult


def format_euler_routes_summary(result: EulerRoutesResult) -> list[str]:
    """
    Build console lines summarizing a rural-postman GPX route run.

    :param result: ``EulerRoutesResult`` returned by ``generate_clean_routes``.
    :return: Human-readable status lines for the GUI data-science pane.

    Example::
        In: format_euler_routes_summary(result)
        Out: ["Output directory: ...", "GPX files written: 1", ...]
    """
    file_count = len(result.gpx_paths)
    polylines = result.polylines_wgs84
    # Geodesic lengths match the map layer, independent of solver meters
    segment_lengths_m = [polyline_geodesic_length_m(polyline) for polyline in polylines]
    total_length_m = sum(segment_lengths_m)
    lines: list[str] = [
        f"Output directory: {result.output_dir}",
        f"GPX files written: {file_count}",
        f"Route segments (polylines): {len(polylines)}",
    ]
    for segment_index, segment_length_m in enumerate(segment_lengths_m, start=1):
        lines.append(f"  Segment {segment_index}: {segment_length_m / 1000.0:.3f} km")
    lines.append(f"Total length (all segments): {total_length_m / 1000.0:.3f} km")
    if result.total_distance_m > 0:
        lines.append(f"Solver total distance: {result.total_distance_m / 1000.0:.3f} km")
        lines.append(f"Required segments: {result.required_distance_m / 1000.0:.3f} km")
        lines.append(f"Transit: {result.transit_distance_m / 1000.0:.3f} km")
    return lines


def format_download_summary(stats: dict[str, Any]) -> list[str]:
    """
    Run format download summary.

    :param stats: See caller/context.
    :return: Result of this step or updated UI/application state.

    Example::
        In: format_download_summary(stats)
        Out: UI/application state updated as intended.
    """
    point_count = int(stats.get("point_count") or 0)
    downloaded_count = int(stats.get("downloaded") or 0)
    elapsed = float(stats.get("elapsed_s") or 0.0)
    output_folder = str(stats.get("output_folder") or "")
    images_per_second = float(stats.get("images_per_second") or 0.0)
    failed_messages: list[str] = list(stats.get("failed_messages") or [])
    lines = [
        f"Points processed: {point_count}",
        f"Images saved: {downloaded_count}",
        f"Output path: {output_folder}",
        f"Elapsed: {elapsed:.1f} s",
        f"Mean throughput (saved images / s): {images_per_second:.2f}",
    ]
    if failed_messages:
        max_show = 12
        lines.append(f"Not downloaded / failed ({len(failed_messages)}):")
        for failed_message in failed_messages[:max_show]:
            lines.append(f"  • {failed_message}")
        if len(failed_messages) > max_show:
            lines.append(f"  … and {len(failed_messages) - max_show} more")
    else:
        lines.append("Failures: none")
    return lines


def format_prefilter_summary(stats: dict[str, Any]) -> list[str]:
    """
    Run format prefilter summary.

    :param stats: See caller/context.
    :return: Result of this step or updated UI/application state.

    Example::
        In: format_prefilter_summary(stats)
        Out: UI/application state updated as intended.
    """
    summary = stats.get("summary") or {}
    rejected_folder = stats.get("rejected_folder") or ""
    rejected_count = int(summary.get("rejected") or 0)
    kept_count = int(summary.get("kept") or 0)
    model_name = stats.get("model_name") or ""
    return [
        f"CLIP model: {model_name}",
        f"Rejected (moved): {rejected_count}",
        f"Kept: {kept_count}",
        f"Rejected folder: {rejected_folder}",
    ]


def format_vit_summary(
    results: dict[str, Any],
    *,
    pipeline_config: dict[str, Any],
    default_results_dir: Path,
) -> list[str]:
    """
    Run format vit summary.

    :param results: See caller/context.
    :param pipeline_config: See caller/context.
    :param default_results_dir: See caller/context.
    :return: Result of this step or updated UI/application state.

    Example::
        In: format_vit_summary(results)
        Out: UI/application state updated as intended.
    """
    out_spec = (pipeline_config.get("vit_output_layer_path") or "").strip()
    if out_spec:
        out_path = str(Path(out_spec).expanduser().resolve())
    else:
        out_path = str((default_results_dir / "vit_finetuned_scores.gpkg").resolve())
    model = str(results.get("model_name") or "")
    images = results.get("images") or []
    order = list(results.get("order") or [])
    checkpoint_path = (pipeline_config.get("vit_model_path") or "").strip()
    checkpoint_line = str(Path(checkpoint_path).expanduser().resolve()) if checkpoint_path else "(not set)"
    calibrators_spec = (pipeline_config.get("vit_calibrators_dir") or "").strip()
    calibrators_line = str(Path(calibrators_spec).expanduser().resolve()) if calibrators_spec else "(calibration off)"
    arch = (pipeline_config.get("vit_model_name") or "").strip()
    image_size = int(pipeline_config.get("vit_image_size") or 294)
    batch_size = int(pipeline_config.get("vit_batch_size") or 32)
    torch_device = str(pipeline_config.get("vit_torch_device") or "auto")
    lines: list[str] = [
        f"Output path: {out_path}",
        f"Model (architecture): {arch}",
        f"Weights file: {checkpoint_line}",
        f"Calibrators: {calibrators_line}",
        f"Inference: image_size={image_size}, batch_size={batch_size}, device={torch_device}",
        f"Readout model label: {model}",
        f"Images scored: {len(images)}",
    ]
    for cat in order:
        vals: list[float] = []
        for im in images:
            block = (im.get("categories") or {}).get(cat) or {}
            if "probability_pct" in block:
                vals.append(float(block["probability_pct"]))
        if not vals:
            continue
        arr = np.array(vals, dtype=np.float64)
        lo = float(arr.min())
        hi = float(arr.max())
        lines.append(f"  {cat}: avg={float(arr.mean()):.2f}%, min={lo:.2f}%, max={hi:.2f}%, range={hi - lo:.2f}%")
    average_overall_pct = results.get("average_overall_pct")
    if average_overall_pct is not None:
        lines.append(f"Overall (mean of per-image means): {float(average_overall_pct):.2f}%")
    skipped_images = results.get("skipped_images") or []
    if skipped_images:
        lines.append(f"Skipped images: {len(skipped_images)}")
    warnings = results.get("warnings") or []
    if warnings:
        lines.append("Warnings: " + "; ".join(str(warning_message) for warning_message in warnings))
    return lines


def format_anonymization_summary(stats: dict[str, Any]) -> list[str]:
    """
    Build console lines summarizing a batch panorama anonymization run.

    :param stats: Dictionary produced by ``AnonymizationRunSummary.to_dict()``.
    :return: Human-readable status lines for the GUI data-science pane.

    Example::
        In: format_anonymization_summary({"processed_images": 42, "device": "cuda"})
        Out: ["Input folder: ...", "Processed now: 42", ..., "Device used: cuda"]
    """
    return [
        f"Input folder: {stats.get('input_dir') or ''}",
        f"Output folder: {stats.get('output_dir') or ''}",
        f"Total images found: {int(stats.get('total_images') or 0)}",
        f"Processed now: {int(stats.get('processed_images') or 0)}",
        f"Skipped existing: {int(stats.get('skipped_images') or 0)}",
        f"Failed: {int(stats.get('failed_images') or 0)}",
        f"Blur faces: {'yes' if stats.get('blur_faces') else 'no'}",
        f"Blur plates: {'yes' if stats.get('blur_plates') else 'no'}",
        f"Overwrite mode: {'on' if stats.get('overwrite_existing') else 'off'}",
        f"Device used: {stats.get('device') or 'unknown'}",
    ]


def format_panorama_views_summary(stats: dict[str, Any]) -> list[str]:
    """
    Build console lines summarizing a batch panorama-to-views run.

    :param stats: Dictionary produced by ``ViewCropRunSummary.to_dict()``.
    :return: Human-readable status lines for the GUI data-science pane.

    Example::
        In: format_panorama_views_summary({"processed_images": 12, "views_written": 48})
        Out: ["Input folder: ...", "Processed now: 12", "Views written: 48", ...]
    """
    return [
        f"Input folder: {stats.get('input_dir') or ''}",
        f"Output folder: {stats.get('output_dir') or ''}",
        f"Total panoramas found: {int(stats.get('total_images') or 0)}",
        f"Processed now: {int(stats.get('processed_images') or 0)}",
        f"Skipped existing: {int(stats.get('skipped_images') or 0)}",
        f"Failed: {int(stats.get('failed_images') or 0)}",
        f"Views written: {int(stats.get('views_written') or 0)}",
        f"Crop size: {int(stats.get('crop_size') or 0)} px",
        f"FOV: {float(stats.get('fov_deg') or 0.0):.1f} deg",
        f"Pitch: {float(stats.get('pitch_deg') or 0.0):.1f} deg",
        f"Camera yaw offset: {float(stats.get('camera_yaw_offset') or 0.0):.1f} deg",
        f"Overwrite mode: {'on' if stats.get('overwrite_existing') else 'off'}",
        f"Recursive scan: {'on' if stats.get('recursive') else 'off'}",
    ]


def format_video_panoramas_summary(stats: dict[str, Any]) -> list[str]:
    """
    Build console lines summarizing a batch video-to-panorama extraction run.

    :param stats: Dictionary produced by ``pipeline.run_video_panoramas()``.
    :return: Human-readable status lines for the GUI data-science pane.

    Example::
        In: format_video_panoramas_summary({"frames_saved": 42, "videos_total": 3})
        Out: ["Video input: ...", "Frames saved: 42", ...]
    """
    return [
        f"Video input: {stats.get('video_input') or ''}",
        f"GPX track: {stats.get('gpx_path') or ''}",
        f"Output folder: {stats.get('output_dir') or ''}",
        f"Videos processed: {int(stats.get('videos_total') or 0)}",
        f"Videos skipped: {int(stats.get('videos_skipped') or 0)}",
        f"Frames saved: {int(stats.get('frames_saved') or 0)}",
        f"Interval: {float(stats.get('interval_meters') or 0.0):.1f} m",
        f"GPX time offset: {float(stats.get('gpx_time_offset_hours') or 0.0):.2f} h",
        f"Cancelled: {'yes' if stats.get('cancelled') else 'no'}",
    ]
