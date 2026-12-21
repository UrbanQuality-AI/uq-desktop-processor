"""
Default directories and parameters for each pipeline step.
"""

import os
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "place_name": "Katowice, Poland",
    # Source for sampling-point planning: "place" | "region" | "roads".
    "planner_source": "place",
    "region_geojson_path": "",
    "road_geojson_path": "",
    # Distances are interpreted in meters.
    "spacing": 100,
    "min_distance": 50,
    "search_radius": 100,
    "mapillary_max_workers": 20,
    "mapillary_fov_deg": 90,
    "mapillary_points_path": "",
    "mapillary_images_output_dir": "",
    "base_dir": "data",
    "points_layer_path": str(Path("data") / "results" / "sampling_points.geojson"),
    "mapillary_token": os.environ.get("MAPILLARY_ACCESS_TOKEN", ""),
    "clip_model_names": ("ViT-L/14@336px",),
    "prefilter_image_folder": "",
    "prefilter_rejected_folder": "",
    "prefilter_pos_prompts": "",
    "prefilter_neg_prompts": "",
    "filter_threshold": 40.0,
    "beta_sigmoid": 30.0,
    "export_path": "",
    "torch_device": "auto",
    "vit_images_dir": "",
    "vit_model_path": "",
    "vit_calibrators_dir": "",
    "vit_model_name": "vit_base_patch14_reg4_dinov2.lvd142m",
    "vit_image_size": 294,
    "vit_batch_size": 32,
    "vit_torch_device": "auto",
    "vit_output_layer_path": "",
    "vit_output_layer_name": "vit_finetuned_scores",
    # Panorama anonymization (faces / license plates). Paths are required at run time.
    "anonymizer_input_dir": "",
    "anonymizer_output_dir": "",
    "anonymizer_overwrite_existing": False,
    "anonymizer_blur_faces": True,
    "anonymizer_blur_plates": True,
    # Debug overlays only; they do not change which regions are blurred.
    "anonymizer_show_face_boxes": False,
    "anonymizer_show_plate_boxes": False,
    "anonymizer_show_vehicle_boxes": False,
    "anonymizer_confidence_face": 0.35,
    "anonymizer_confidence_plate": 0.35,
    "anonymizer_confidence_vehicle": 0.35,
    "anonymizer_min_face_size": 12,
    "anonymizer_max_box_size": 400,
    # Odd Gaussian kernel size; AnonymizerConfig clamps this in __post_init__.
    "anonymizer_blur_intensity": 99,
    "anonymizer_device": "auto",
    "anonymizer_num_save_threads": 4,
    # Tile batch size for YOLO sliding-window inference.
    "anonymizer_batch_size": 16,
    # Equirectangular panorama → four diagonal perspective views.
    "views_input_dir": "",
    "views_output_dir": "",
    "views_crop_size": 294,
    "views_fov_deg": 90.0,
    "views_pitch_deg": 6.0,
    "views_camera_yaw_offset": 272.0,
    "views_front_yaw_deg": 45.0,
    "views_rear_yaw_deg": 135.0,
    "views_overwrite_existing": False,
    "views_recursive": True,
    # Video + GPX panorama frame extraction.
    "extract_video_input": "",
    "extract_gpx_path": "",
    "extract_output_dir": "",
    "extract_interval_meters": 10.0,
    "extract_gpx_time_offset_hours": 2.0,
    "extract_video_time_offset_hours": 0.0,
    "extract_camera_drift_seconds": 0.0,
    "extract_min_speed_kmh": 3.6,
    "extract_max_speed_kmh": 300.0,
    "extract_min_segment_distance_meters": 0.8,
    "extract_max_gpx_gap_seconds": 15.0,
    "extract_jpeg_quality": 95,
    "extract_include_first_frame": True,
    "extract_output_subdir_mode": "stem",
    "extract_frame_selection_mode": "timestamp",
    "extract_filename_datetime_regex": r"(\d{8}_\d{6})",
    "extract_filename_datetime_format": "%Y%m%d_%H%M%S",
}
