"""
Orchestrates processing steps: points, images, anonymization, video extraction, panorama views, prefilter, CLIP/ViT eval, vector export.
"""

import logging
import os
from pathlib import Path
from typing import Any

import torch

from uq_desktop_processor.evaluation import (
    evaluate_images_with_clip,
    prefilter_folder,
)
from uq_desktop_processor.evaluation.evaluation_utils import EvaluationResult
from uq_desktop_processor.evaluation.finetuned_evaluator.run import evaluate_images_with_finetuned
from uq_desktop_processor.image_processing.anonymization import AnonymizerConfig, anonymize_image_folder
from uq_desktop_processor.image_processing.gpx_frame_extractor import BatchResult, ExtractionConfig, extract_frames
from uq_desktop_processor.image_processing.panorama_views import ViewCropConfig, crop_panorama_folder
from uq_desktop_processor.layer_creation import export_point_layer
from uq_desktop_processor.pipeline.defaults import DEFAULT_CONFIG
from uq_desktop_processor.pipeline.points_io import load_sampling_points_latlon
from uq_desktop_processor.pipeline.prefilter_config import prefilter_prompts_from_config
from uq_desktop_processor.street_view_analysis import build_points_pipeline, download_mapillary_images


class UrbanQualityAIPipeline:
    """
    Application pipeline controller.

    Holds in-memory state (roads, points, evaluation) and exposes steps to run sequentially.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        """
        Initialize pipeline state and merge runtime overrides with defaults.

        :param config: Optional dictionary with config overrides.

        Example::
            In: UrbanQualityAIPipeline({"base_dir": "data_dev"})
            Out: pipeline object with directories initialized under "data_dev"
        """
        self.log = logging.getLogger("UrbanQualityAI")
        self.log.setLevel(logging.DEBUG)

        self.config = {**DEFAULT_CONFIG, **(config or {})}

        self.base_dir = Path(self.config["base_dir"])
        self.raw_dir = self.base_dir / "images" / "raw"
        self.rejected_dir = self.base_dir / "images" / "rejected"
        self.results_dir = self.base_dir / "results"

        self.roads_gdf = None
        self.points: list[tuple[float, float]] = []
        self.evaluation_results: EvaluationResult | None = None

        self._ensure_directories()

    def _resolve_torch_device(self) -> str:
        """
        Resolve torch device from config and environment fallback rules.

        :return: ``"cpu"`` or ``"cuda"``.

        Example::
            In: pipeline._resolve_torch_device()
            Out: "cpu"
        """
        configured_device = self.config.get("torch_device", "auto")
        if configured_device == "cpu":
            return "cpu"
        if configured_device == "cuda":
            return "cuda"
        return "cuda" if os.environ.get("FORCE_CUDA") == "1" else "cpu"

    def update_config(self, new_config: dict[str, Any]) -> None:
        """
        Merge new settings into active runtime config.

        :param new_config: Partial config dictionary to apply.

        Example::
            In: pipeline.update_config({"spacing": 80})
            Out: pipeline.config["spacing"] == 80
        """
        self.config.update(new_config)
        self.log.info("Configuration updated: %s", new_config)

    def _ensure_directories(self) -> None:
        """Create raw/rejected/results directories if they are missing."""
        for directory_path in [self.raw_dir, self.rejected_dir, self.results_dir]:
            directory_path.mkdir(parents=True, exist_ok=True)

    def ensure_directories(self) -> None:
        """
        Public wrapper for directory bootstrap.

        Example::
            In: pipeline.ensure_directories()
            Out: required directories exist on disk
        """
        self._ensure_directories()

    def step_1_generate_points(self) -> int:
        """
        Step 1: generate sampling points and save them to the configured layer path.

        :return: Number of generated points.

        Example::
            In: pipeline.step_1_generate_points()
            Out: 1248
        """
        planner_source = self.config.get("planner_source", "place")
        spacing = float(self.config["spacing"])
        min_distance = float(self.config["min_distance"])
        points_output_path = (self.config.get("points_layer_path") or "").strip()
        if not points_output_path:
            raise ValueError("Set ``points_layer_path`` to a .geojson / .gpkg output path.")

        self.log.info("=== STEP 1: Point generation (source=%s, spacing=%sm) ===", planner_source, spacing)

        try:
            # Choose exactly one planner source mode.
            if planner_source == "place":
                place = self.config["place_name"]
                self.roads_gdf, self.points = build_points_pipeline(
                    output_points_path=points_output_path,
                    place_name=place,
                    spacing=spacing,
                    min_distance_m=min_distance,
                )
            elif planner_source == "region":
                region_path = (self.config.get("region_geojson_path") or "").strip()
                if not region_path:
                    raise ValueError("Region GeoJSON path is empty.")
                self.roads_gdf, self.points = build_points_pipeline(
                    output_points_path=points_output_path,
                    region_geojson_path=region_path,
                    spacing=spacing,
                    min_distance_m=min_distance,
                )
            elif planner_source == "roads":
                roads_path = (self.config.get("road_geojson_path") or "").strip()
                if not roads_path:
                    raise ValueError("Road network GeoJSON path is empty.")
                self.roads_gdf, self.points = build_points_pipeline(
                    output_points_path=points_output_path,
                    road_geojson_path=roads_path,
                    spacing=spacing,
                    min_distance_m=min_distance,
                )
            else:
                raise ValueError(f"Unknown planner source: {planner_source}")

            count = len(self.points)
            self.log.info("Success. Generated %s points; saved to %s", count, Path(points_output_path).resolve())
            return count
        except Exception as error:
            self.log.error("Step 1 failed: %s", error)
            raise

    def step_2_download_images(self) -> dict[str, Any]:
        """
        Step 2: download Mapillary images for loaded sampling points.

        :return: Download summary dictionary.

        Example::
            In: pipeline.step_2_download_images()["downloaded"]
            Out: 915
        """
        self.log.info("=== STEP 2: Mapillary download ===")

        points_path = (self.config.get("mapillary_points_path") or "").strip()
        if not points_path:
            points_path = (self.config.get("points_layer_path") or "").strip()
        if not points_path:
            raise ValueError("Set a point layer path (Mapillary tab or planner output path).")
        try:
            # Reload points from disk so a fresh Mapillary run uses the latest layer.
            self.points = load_sampling_points_latlon(points_path)
        except FileNotFoundError as error:
            self.log.error("%s", error)
            raise RuntimeError("Sampling points file missing. Run step 1 (generate points) first.") from error
        if not self.points:
            raise RuntimeError(f"Point layer is empty: {points_path}")

        token = self.config["mapillary_token"]
        if not token:
            self.log.error("Mapillary token is missing.")
            raise ValueError("A Mapillary access token is required.")

        image_output_dir = (self.config.get("mapillary_images_output_dir") or "").strip()
        if image_output_dir:
            self.raw_dir = Path(image_output_dir).expanduser().resolve()
        else:
            self.raw_dir = self.base_dir / "images" / "raw"
        self._ensure_directories()

        # Downloader returns per-point outcomes plus aggregate timing/count metrics.
        stats = download_mapillary_images(
            points=self.points,
            output_folder=str(self.raw_dir),
            mapillary_token=token,
            search_radius_m=float(self.config["search_radius"]),
            fov_deg=float(self.config.get("mapillary_fov_deg", 90)),
            max_workers=int(self.config.get("mapillary_max_workers", 20)),
        )
        self.log.info("Download finished.")
        return stats

    def step_3_prefilter(self) -> dict[str, Any]:
        """
        Step 3: run CLIP prefilter and split images into kept/rejected groups.

        :return: Prefilter statistics dictionary.

        Example::
            ``pipeline.step_3_prefilter()["summary"]["kept"] -> 640``
        """
        self.log.info("=== STEP 3: CLIP prefilter ===")

        device = self._resolve_torch_device()

        configured_image_folder = (self.config.get("prefilter_image_folder") or "").strip()
        if not configured_image_folder:
            image_folder = str(self.raw_dir.resolve())
        else:
            image_folder = str(Path(configured_image_folder).expanduser().resolve())

        rejected_spec = (self.config.get("prefilter_rejected_folder") or "").strip()
        if not rejected_spec:
            # Relative name means "inside image_folder".
            rejected_spec = "rejected"

        model_names = tuple(self.config.get("clip_model_names") or ("ViT-L/14@336px",))
        stats = prefilter_folder(
            image_folder=image_folder,
            rejected_folder=rejected_spec,
            device=device,
            model_names=model_names,
            beta_sigmoid=float(self.config.get("beta_sigmoid", 30.0)),
            filter_threshold=float(self.config.get("filter_threshold", 40.0)),
            filter_prompts=prefilter_prompts_from_config(self.config),
        )

        kept_count = stats["summary"]["kept"]
        rejected_count = stats["summary"]["rejected"]
        self.log.info("Prefilter done. Kept: %s, rejected: %s", kept_count, rejected_count)
        return stats

    def step_4_evaluate(self) -> EvaluationResult:
        """
        Step 4: run CLIP scoring for configured dimensions.

        :return: Evaluation results dictionary.

        Example::
            In: pipeline.step_4_evaluate()
            Out: {"results": [...], "summary": {...}, ...}
        """
        self.log.info("=== STEP 4: CLIP image scoring ===")

        device = self._resolve_torch_device()

        model_names = tuple(self.config.get("clip_model_names") or ("ViT-L/14@336px",))
        evaluation_results = evaluate_images_with_clip(
            image_folder=str(self.raw_dir),
            device=device,
            model_names=model_names,
            beta_sigmoid=float(self.config.get("beta_sigmoid", 30.0)),
            raise_on_validation_error=True,
        )
        self.evaluation_results = evaluation_results

        self.log.info("Scoring finished successfully.")
        return evaluation_results

    def step_5_export(self) -> str:
        """
        Step 5: export scored points to a vector file.

        :return: Path to saved output file.

        Example::
            In: pipeline.step_5_export()
            Out: "data/results/urban_quality_ai_output.geojson"
        """
        self.log.info("=== STEP 5: Export results ===")

        if not self.evaluation_results:
            self.log.warning("No evaluation results. Run step 4 first.")
            raise RuntimeError("Nothing to export.")

        custom = (self.config.get("export_path") or "").strip()
        if custom:
            output_path = Path(custom)
            if not output_path.is_absolute():
                # Keep relative paths anchored to current working directory.
                output_path = Path.cwd() / output_path
        else:
            output_path = self.results_dir / "urban_quality_ai_output.geojson"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        saved_path = export_point_layer(
            results=self.evaluation_results,
            output_path=str(output_path),
        )
        self.log.info("Written to %s", saved_path)
        return str(saved_path)

    def step_6_evaluate_vit(self) -> EvaluationResult:
        """
        Step 6: run fine-tuned ViT scoring and export result layer.

        :return: Evaluation results dictionary.

        Example::
            In: pipeline.step_6_evaluate_vit()
            Out: {"results": [...], "summary": {...}, ...}
        """
        self.log.info("=== STEP 6: Fine-tuned ViT scoring ===")

        images_dir_spec = (self.config.get("vit_images_dir") or "").strip()
        if not images_dir_spec:
            raise ValueError("Set 'vit_images_dir' (folder with images).")
        images_dir = str(Path(images_dir_spec).expanduser().resolve())

        model_path_spec = (self.config.get("vit_model_path") or "").strip()
        if not model_path_spec:
            # Backward-compatible alias used by some configs.
            model_path_spec = (self.config.get("vit_checkpoint_path") or "").strip()
        if not model_path_spec:
            raise ValueError("Set 'vit_model_path' (model weights file).")
        model_path = Path(model_path_spec)

        calibrators_dir_spec = (self.config.get("vit_calibrators_dir") or "").strip()
        calibrators_dir = Path(calibrators_dir_spec) if calibrators_dir_spec else None

        output_layer_spec = (self.config.get("vit_output_layer_path") or "").strip()
        output_layer_path = (
            Path(output_layer_spec) if output_layer_spec else (self.results_dir / "vit_finetuned_scores.gpkg")
        )
        output_layer_name = (self.config.get("vit_output_layer_name") or "").strip() or None

        model_name = str(self.config.get("vit_model_name") or "vit_base_patch14_reg4_dinov2.lvd142m")
        image_size = int(self.config.get("vit_image_size") or 294)
        batch_size = int(self.config.get("vit_batch_size") or 32)
        vit_torch_device = str(self.config.get("vit_torch_device") or "auto")

        evaluation_results = evaluate_images_with_finetuned(
            images_dir=images_dir,
            model_path=model_path,
            calibrators_dir=calibrators_dir,
            model_name=model_name,
            image_size=image_size,
            batch_size=batch_size,
            torch_device=vit_torch_device,
        )
        self.evaluation_results = evaluation_results

        # Export is intentionally done at the pipeline layer (avoid evaluation -> layer_creation coupling).
        output_layer_path.parent.mkdir(parents=True, exist_ok=True)
        export_point_layer(
            results=evaluation_results,
            output_path=str(output_layer_path),
            layer=output_layer_name,
        )
        self.log.info("Exported fine-tuned results to: %s", output_layer_path)

        self.log.info("ViT scoring finished successfully.")
        return evaluation_results

    def run_anonymization(self) -> dict[str, Any]:
        """
        Run the panorama anonymization module with the current GUI config.

        Reads ``anonymizer_*`` keys, resolves ``anonymizer_device="auto"`` to CUDA or CPU,
        and delegates to ``anonymize_image_folder``.

        :return: Batch anonymization summary dictionary.
        :raises ValueError: If the input or output folder is missing from config.

        Example::
            In: pipeline.run_anonymization()
            Out: {"input_dir": "...", "output_dir": "...", "processed_images": 42, ...}
        """
        self.log.info("=== IMAGE ANONYMIZATION ===")

        input_dir = (self.config.get("anonymizer_input_dir") or "").strip()
        output_dir = (self.config.get("anonymizer_output_dir") or "").strip()
        if not input_dir:
            raise ValueError("Set 'anonymizer_input_dir' (folder with source images).")
        if not output_dir:
            raise ValueError("Set 'anonymizer_output_dir' (folder for anonymized images).")

        # Resolve "auto" to the best available device.
        configured_device = str(self.config.get("anonymizer_device") or "auto")
        if configured_device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = configured_device

        # Map GUI/pipeline config keys onto AnonymizerConfig.
        summary = anonymize_image_folder(
            AnonymizerConfig(
                input_dir=input_dir,
                output_dir=output_dir,
                overwrite_existing=bool(self.config.get("anonymizer_overwrite_existing", False)),
                blur_faces=bool(self.config.get("anonymizer_blur_faces", True)),
                blur_plates=bool(self.config.get("anonymizer_blur_plates", True)),
                batch_size=int(self.config.get("anonymizer_batch_size", 16)),
                num_save_threads=int(self.config.get("anonymizer_num_save_threads", 4)),
                show_vehicle_boxes=bool(self.config.get("anonymizer_show_vehicle_boxes", False)),
                show_plate_boxes=bool(self.config.get("anonymizer_show_plate_boxes", False)),
                show_face_boxes=bool(self.config.get("anonymizer_show_face_boxes", False)),
                confidence_plate=float(self.config.get("anonymizer_confidence_plate", 0.35)),
                confidence_face=float(self.config.get("anonymizer_confidence_face", 0.35)),
                confidence_vehicle=float(self.config.get("anonymizer_confidence_vehicle", 0.35)),
                blur_intensity=int(self.config.get("anonymizer_blur_intensity", 99)),
                max_box_size=int(self.config.get("anonymizer_max_box_size", 400)),
                min_face_size=int(self.config.get("anonymizer_min_face_size", 12)),
                device=device,
            )
        )
        self.log.info("Anonymization complete. Processed: %d", summary.processed_images)
        return summary.to_dict()

    def run_panorama_views(self) -> dict[str, Any]:
        """
        Crop diagonal perspective views from panoramas using the current GUI config.

        Reads ``views_*`` keys and delegates to ``crop_panorama_folder``.

        :return: Batch view-crop summary dictionary.
        :raises ValueError: If the input or output folder is missing from config.

        Example::
            In: pipeline.run_panorama_views()
            Out: {"input_dir": "...", "processed_images": 12, "views_written": 48, ...}
        """
        self.log.info("=== PANORAMA VIEWS ===")

        input_dir = (self.config.get("views_input_dir") or "").strip()
        output_dir = (self.config.get("views_output_dir") or "").strip()
        if not input_dir:
            raise ValueError("Set 'views_input_dir' (folder with source panoramas).")
        if not output_dir:
            raise ValueError("Set 'views_output_dir' (folder for cropped views).")

        summary = crop_panorama_folder(
            ViewCropConfig(
                input_dir=input_dir,
                output_dir=output_dir,
                crop_size=int(self.config.get("views_crop_size", 294)),
                fov_deg=float(self.config.get("views_fov_deg", 90.0)),
                pitch_deg=float(self.config.get("views_pitch_deg", 6.0)),
                camera_yaw_offset=float(self.config.get("views_camera_yaw_offset", 272.0)),
                front_yaw_deg=float(self.config.get("views_front_yaw_deg", 45.0)),
                rear_yaw_deg=float(self.config.get("views_rear_yaw_deg", 135.0)),
                overwrite_existing=bool(self.config.get("views_overwrite_existing", False)),
                recursive=bool(self.config.get("views_recursive", True)),
            )
        )
        self.log.info(
            "Panorama views complete. Processed: %d, views written: %d",
            summary.processed_images,
            summary.views_written,
        )
        return summary.to_dict()

    def run_video_panoramas(self) -> dict[str, Any]:
        """
        Extract GPX-synchronized panorama frames from video using the current GUI config.

        Reads ``extract_*`` keys and delegates to ``extract_frames``.

        :return: Batch extraction summary dictionary.
        :raises ValueError: If the video input, GPX path, or output folder is missing.

        Example::
            In: pipeline.run_video_panoramas()
            Out: {"frames_saved": 42, "videos_total": 3, ...}
        """
        self.log.info("=== VIDEO PANORAMAS ===")

        video_input = (self.config.get("extract_video_input") or "").strip()
        gpx_path = (self.config.get("extract_gpx_path") or "").strip()
        output_dir = (self.config.get("extract_output_dir") or "").strip()
        if not video_input:
            raise ValueError("Set 'extract_video_input' (video file or folder).")
        if not gpx_path:
            raise ValueError("Set 'extract_gpx_path' (GPX track).")
        if not output_dir:
            raise ValueError("Set 'extract_output_dir' (folder for extracted frames).")

        max_speed = self.config.get("extract_max_speed_kmh", 300.0)
        config = ExtractionConfig(
            video_input=video_input,
            gpx_path=gpx_path,
            output_dir=output_dir,
            interval_meters=float(self.config.get("extract_interval_meters", 10.0)),
            min_speed_kilometers_per_hour=float(self.config.get("extract_min_speed_kmh", 3.6)),
            max_speed_kilometers_per_hour=None if max_speed in (None, "") else float(max_speed),
            min_segment_distance_meters=float(self.config.get("extract_min_segment_distance_meters", 0.8)),
            max_gpx_gap_seconds=float(self.config.get("extract_max_gpx_gap_seconds", 15.0)),
            gpx_time_offset_hours=float(self.config.get("extract_gpx_time_offset_hours", 2.0)),
            video_time_offset_hours=float(self.config.get("extract_video_time_offset_hours", 0.0)),
            camera_drift_seconds=float(self.config.get("extract_camera_drift_seconds", 0.0)),
            filename_datetime_regex=str(self.config.get("extract_filename_datetime_regex") or r"(\d{8}_\d{6})"),
            filename_datetime_format=str(self.config.get("extract_filename_datetime_format") or "%Y%m%d_%H%M%S"),
            jpeg_quality=int(self.config.get("extract_jpeg_quality", 95)),
            include_first_frame=bool(self.config.get("extract_include_first_frame", True)),
            output_subdir_mode=str(self.config.get("extract_output_subdir_mode") or "stem"),
            frame_selection_mode=str(self.config.get("extract_frame_selection_mode") or "timestamp"),
        )
        result = extract_frames(config, log_callback=self.log.info)
        summary = _video_panorama_summary(config, result)
        self.log.info("Video panorama extraction complete. Frames saved: %d", summary["frames_saved"])
        return summary


def _video_panorama_summary(config: ExtractionConfig, result: BatchResult) -> dict[str, Any]:
    """
    Convert a batch extraction result into a GUI-friendly summary dictionary.

    :param config: Extraction configuration used for the run.
    :param result: Batch result returned by ``extract_frames``.
    :return: Flat summary dictionary.

    Example::
        In: _video_panorama_summary(config, result)
        Out: {"frames_saved": 42, "videos_total": 3, "cancelled": False, ...}
    """
    skipped = sum(1 for video in result.videos if video.skipped)
    return {
        "video_input": str(config.video_input),
        "gpx_path": str(config.gpx_path),
        "output_dir": str(config.output_dir),
        "videos_total": len(result.videos),
        "videos_skipped": skipped,
        "frames_saved": result.total_saved_frames,
        "cancelled": result.cancelled,
        "interval_meters": config.interval_meters,
        "gpx_time_offset_hours": config.gpx_time_offset_hours,
    }
