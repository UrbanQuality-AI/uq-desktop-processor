# UQ Desktop Processor

**uq-desktop-processor** is an end-to-end desktop application for processing street-level imagery in a **visual urban assessment** workflow. It plans drive coverage, samples a road network, collects panoramas from Mapillary or from a GPS-synced video, anonymizes faces and license plates, crops perspective views, filters and scores images, and stores the results for later GIS use. The same processing steps are also available as reusable Python modules under `uq_desktop_processor`.

![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/pytorch-2.x-EE4C2C?logo=pytorch&logoColor=white) ![CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white) ![OpenAI CLIP](https://img.shields.io/badge/model-OpenAI%20CLIP-412991) ![ViT](https://img.shields.io/badge/model-ViT%20finetuned-6f42c1) ![YOLO](https://img.shields.io/badge/detect-YOLO-00FFFF?logo=yolo&logoColor=black) ![PySide6](https://img.shields.io/badge/gui-PySide6-41CD52?logo=qt&logoColor=white) ![GeoPandas](https://img.shields.io/badge/geo-GeoPandas-139C5A) ![OSMnx](https://img.shields.io/badge/roads-OSMnx-0B3D91) ![OR-Tools](https://img.shields.io/badge/routing-OR--Tools-4285F4) ![Mapillary](https://img.shields.io/badge/imagery-Mapillary-05CB63) ![Poetry](https://img.shields.io/badge/deps-Poetry-60A5FA?logo=poetry&logoColor=white)

The installable package is **`uq_desktop_processor`** (`pyproject.toml`); import and module path are **`uq_desktop_processor`**.

**Run the app:** `python -m uq_desktop_processor` or `poetry run uq_desktop_processor` (console script: `uq-desktop-processor`).

---

## Features

The usual imagery order is: obtain panoramas, anonymize them, crop views, filter, then score. Each module can also be run on its own when the required inputs already exist.

- **Rural postman / drive routes** — Build a drivable route that covers the required streets and export it as GPX.
- **Road-based sampling** — Place points along the network with configurable spacing and minimum separation.
- **Mapillary download** — Download street-level images near sampling points.
- **Video panoramas** — Extract geotagged panorama frames from a drive recording by matching video time to a GPX track.
- **Panorama anonymization** — Detect and blur faces and license plates on equirectangular panoramas.
- **Panorama views** — Crop four diagonal perspective views from each panorama for later scoring.
- **CLIP prefilter** — Reject frames that do not look like usable street-level views.
- **ViT / finetuned scoring** — Score images with a fine-tuned DINOv2 ViT model and write a GeoPackage layer from EXIF GPS.

---

## How the modules work

### 1. Drive route

The drive-route page accepts a place name, a region polygon, or a local road GeoJSON. Place and region sources download an OSM drive network. Motorways, trunks, and their links are dropped before routing.

Raw OSM lines are not a usable driving graph by themselves. The preprocessor cleans the geometry, splits lines at intersections, and snaps nearby endpoints so T-junctions and digitizing gaps become real nodes. The result is a directed road graph that respects one-way streets.

Coverage is solved as a **Rural Postman Problem** with the OR-Tools SCIP solver:

- required streets must be traversed;
- other remaining roads may be used only as transit between required segments;
- if the road file already marks edges with `obligatory`, only those edges are required; otherwise every remaining drivable edge is required;
- disconnected required components are solved separately.

The objective is not only shortest distance. Turn costs penalize U-turns and sharp maneuvers, and wrong-way travel is treated as a last resort rather than a normal shortcut. After the MIP solution, the route is reconstructed and locally improved so avoidable U-turns are reduced. The finished route is exported as a GPX file. When the network falls into several disconnected components, each component gets its own GPX file.

### 2. Sampling points

Sampling uses the same place / region / road-file sources and the same drive-network preparation as routing, including the motorway/trunk filter. Points are placed along road edges at a chosen spacing. A second pass then removes points that landed too close to each other, which happens often near intersections where several edges meet. The result is a GeoJSON or GPKG point layer in WGS84.

### 3. Mapillary download

Given a sampling-point layer and a Mapillary token, the downloader searches around each point and saves matching street-level images. Search radius, field of view, and the number of parallel workers are configurable. The token can be pasted into the GUI or provided as `MAPILLARY_ACCESS_TOKEN`. Downloads run concurrently, and points with no usable image are skipped instead of stopping the whole batch.

### 4. Video panoramas

This module turns a drive recording into geotagged panorama frames.

The video file name must contain the recording start time. That timestamp is aligned with a GPX track after optional clock offsets, because camera time and GPS time are often in different time zones. The track is then cut to the video interval, and unusable GPX edges are dropped: segments that are too slow, too fast, too short, or separated by a long time gap.

Along the remaining track, target positions are sampled at a fixed distance interval. Position and heading are interpolated between GPX points, so a frame can be placed even when the GPS sample rate is lower than the requested spacing. The matching video frame is then read either by timestamp or by frame index; timestamp mode is safer for variable-frame-rate recordings. Each saved JPEG receives GPS EXIF from the interpolated position.

Input can be one `.mp4` / `.insv` file or a folder of clips that share the same GPX track.

### 5. Panorama anonymization

Anonymization is a multi-pass detector, not a single full-frame inference. A 360° panorama is wide, and small faces or distant cars disappear if the whole image is scaled down to the detector input size.

Vehicles and faces are therefore searched twice:

- on the full panorama, so large nearby objects are not missed;
- on overlapping sliding-window tiles, so smaller or distant objects stay large enough to detect.

Tiles wrap across the left/right seam of the panorama, so a person or car split by the 360° boundary is not cut in half. Overlapping detections from the full-frame and tile passes are merged with non-maximum suppression.

License plates are **not** searched on the whole panorama. After vehicles are found, the plate detector runs only inside each vehicle crop. That removes most false plate-like signs and windows, and it avoids running ALPR over empty road and sky. Plate boxes are then mapped back to panorama coordinates and filtered by size and aspect ratio.

Detected faces and plates are Gaussian-blurred. Optional debug boxes can be drawn for inspection; they do not change which regions are blurred. JPEG EXIF, including GPS, is copied from the source file so later scoring can still place the image on a map.

### 6. Panoramas → views

An equirectangular panorama is not a natural input for a street-view scoring model. Each panorama is therefore reprojected into four square perspective crops that look diagonally along the street:

- front left and front right;
- rear left and rear right.

The virtual camera uses a configurable field of view, pitch, and yaw offset, so the crops follow the vehicle heading rather than the raw panorama origin. Subfolders can be preserved, and EXIF/GPS from the source panorama is copied onto every crop. The four views of one panorama stay linked by filename, so nested folders can later be scored without mixing locations.

### 7. CLIP prefilter

The prefilter uses CLIP to compare each image with two prompt groups: positive prompts for useful street scenes and negative prompts for frames that should be dropped. Text embeddings are averaged inside each group, and the difference between the two averages becomes a direction vector. An image is scored by how closely its visual embedding follows that direction, then converted to a percentage. Frames below the threshold are moved to the rejected folder, so later scoring does not waste time on unusable images.

### 8. ViT scoring

The ViT page scores a folder of images with a fine-tuned DINOv2 backbone and six Place Pulse heads: safer, wealthier, more beautiful, livelier, less depressing, and less boring. Register tokens are skipped when patch features are pooled, matching the training architecture. Optional calibrators can map raw model outputs onto the score scale used later.

After scoring, each image is placed by GPS read from EXIF and written to a GeoPackage. Nested view folders stay distinct because filenames are stored relative to the images root, not only as the bare file name.

### Typical imagery paths

**Mapillary path**

1. Generate sampling points.
2. Download Mapillary images.
3. Crop views, if the downloaded images are panoramas.
4. Prefilter the images.
5. Score the remaining images.

**Field-video path**

1. Generate a rural-postman GPX route.
2. Record video and a GPX track along that route.
3. Extract panorama frames.
4. Anonymize the panoramas.
5. Crop the four diagonal views.
6. Prefilter the views.
7. Score the remaining views.

---

## Stack

| Area | Notes |
|------|--------|
| **Runtime** | Python 3.12–3.14, PyTorch (CPU or CUDA), OpenAI **CLIP** (git dependency), **timm** (ViT backbones) |
| **Routing** | OSMnx road graphs, OR-Tools SCIP Rural Postman solver, GPX export |
| **Geo** | GeoPandas, Shapely, pyproj, Fiona, pyogrio, gpxpy |
| **Imaging** | Pillow, OpenCV (headless), piexif, py360convert, Ultralytics YOLO, fast-alpr, ONNX Runtime |
| **Desktop** | PySide6, pydeck (map views) |
| **Tooling** | Poetry, MkDocs, pre-commit (Black, Ruff, mypy), GitHub Actions (CI/CD) |

---

## GPU / CUDA

Anonymization, CLIP prefiltering, and ViT scoring can run on CPU, but practical batch processing needs an NVIDIA GPU with a CUDA-enabled PyTorch build. Install a CUDA toolkit / driver that matches the PyTorch wheel used by the environment, then select the CUDA device in the corresponding GUI page.

Without CUDA, those steps fall back to CPU and are substantially slower. Routing, sampling, Mapillary download, video frame extraction, and view cropping do not need a GPU.

---

## Mapillary API token

For Mapillary downloads, **uq-desktop-processor** needs a **Mapillary access token**.

You can provide the token directly in the GUI token field, or use environment variable.

**PowerShell**

```powershell
$env:MAPILLARY_ACCESS_TOKEN = "YOUR_TOKEN_HERE"
```

**Bash**

```bash
export MAPILLARY_ACCESS_TOKEN="YOUR_TOKEN_HERE"
```

The app reads `MAPILLARY_ACCESS_TOKEN` by default.

---

## Installation

### Poetry (recommended)

CLIP is installed from Git; Poetry resolves this reliably.

```bash
poetry install
poetry run uq_desktop_processor
```

### pip (editable install)

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux / macOS

pip install --upgrade pip
pip install -e .
python -m uq_desktop_processor
```

If `pip` cannot install Git-hosted dependencies, install [Git](https://git-scm.com/) or use Poetry.

Anonymization and routing pull additional runtime packages, including `ultralytics`, `fast-alpr`, `onnxruntime`, and `ortools`. The first anonymization run may also download model weights.

For GPU runs, install a CUDA-capable PyTorch build before starting the application. See [GPU / CUDA](#gpu--cuda).

---

## Usage

### GUI

```bash
poetry run uq_desktop_processor
# or: python -m uq_desktop_processor
```

Open the sidebar pages for the inputs you already have. Long jobs run in a background thread, and route or point results are drawn on the map.

### GUI screenshots

<p align="center">
  <img src="docs/readme_images/gui-drive-routes.png" width="600" alt="Drive route planning screen">
</p>

<p align="center">
  <img src="docs/readme_images/gui-sampling-points.png" width="600" alt="Sampling points screen">
</p>

<p align="center">
  <img src="docs/readme_images/gui-vit-evaluation.png" width="600" alt="ViT evaluation screen">
</p>

---

## Data layout (default)

By default, **uq-desktop-processor** uses `data/` as its working directory. Individual GUI pages can point at other folders.

```
data/
├── images/
│   ├── raw/          # Mapillary downloads or extracted video frames
│   ├── anonymized/   # panoramas after face / plate blurring
│   ├── views/        # four diagonal perspective crops per panorama
│   └── rejected/     # CLIP prefilter rejects
└── results/
    ├── sampling_points.geojson
    └── vit_finetuned_scores.gpkg
```

Drive-route GPX files are written to the folder chosen on the drive-route page.

---

## Repository layout

```
uq-desktop-processor/
├── src/uq_desktop_processor/
│   ├── __main__.py              # GUI entry
│   ├── pipeline/                # UrbanQualityAIPipeline, defaults, and helpers
│   ├── evaluation/              # CLIP prefilter and finetuned ViT evaluator
│   ├── image_processing/        # video frame extraction, anonymization, panorama view cropping
│   ├── layer_creation/          # helpers used when writing scored point layers
│   ├── street_view_analysis/    # sampling, Mapillary, road graph, rural-postman GPX routes
│   └── gui/                     # PySide6 shell, map view, module pages
├── docs/                        # MkDocs sources
├── tests/
├── mkdocs.yml
├── pyproject.toml
└── README.md
```

---

## Documentation

```bash
mkdocs serve    # http://127.0.0.1:8000
mkdocs build    # output in site/
```

---

## Development

```bash
poetry run pytest
poetry run mypy src/
poetry run ruff check .
poetry run black --check .
pre-commit run --all-files
```
