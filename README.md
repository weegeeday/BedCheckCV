# BedCheckCV

Reference-free 3D printer bed-clear detection API built with **pure OpenCV** and **FastAPI**. Works across arbitrary camera angles, lighting conditions, bed surfaces (smooth glass, textured PEI, gridded build plates), and filament colors—no ML models and no empty-bed reference images required.

## How It Works

1. **Perspective Warp**: Maps a normalized 4-point ROI quadrilateral (`0.0–1.0`) to a canonical top-down 512×512 view so thresholds are camera-angle and resolution independent.
2. **Exclusion Masking**: Optionally masks out parked toolheads, gantries, or bed clips via normalized polygons.
3. **Illumination Normalization**: Uses 2-pass trimmed 2D polynomial surface fitting in LAB space to remove uneven LED lighting, side shadows, and color casts without washing out large foreground prints.
4. **Bed Surface Classification & Grid Suppression**: Automatically detects `smooth`, `textured` (PEI), or `grid` beds (or uses a caller hint) and suppresses thin spanning grid lines without hiding physical objects or purge lines.
5. **Multi-Signal Fusion**: Combines three complementary pure-OpenCV signals:
   - **Color / Luminance Outliers** (robust LAB median + MAD distance)
   - **Structural / Gradient Relief** (bilateral-filtered Scharr gradients for same-color prints & cast shadows)
   - **Local Texture Variance Outliers** (two-sided 15×15 local std deviation for both rough spaghetti on smooth beds and smooth prints on textured PEI)

## Quick Start

### Single-Line Installer (Docker)

Pulls the multi-arch (`amd64` / `arm64`) container from GitHub Container Registry and starts it on port `8000` (with health verification):

```bash
curl -fsSL https://raw.githubusercontent.com/weegeeday/BedCheckCV/main/install-debian-docker.sh | bash
```

Or run the published container directly with Docker:

```bash
docker run -d --name bedcheck-cv --restart unless-stopped -p 8000:8000 ghcr.io/weegeeday/bedcheckcv:latest
```

Optional installer overrides: `PORT=8080`, `CONTAINER_NAME=bedcheck-cv`, `IMAGE_NAME=ghcr.io/weegeeday/bedcheckcv:latest`, `BUILD_FROM_SOURCE=1`.

### Local (Python 3.11+)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Build Docker Image Locally

```bash
docker build -t bedcheck-cv .
docker run -d --name bedcheck-cv --restart unless-stopped -p 8000:8000 bedcheck-cv
```

## API Reference

### `GET /health`

Returns service status and OpenCV version.

### `POST /check`

Supports both `multipart/form-data` and `application/json`.

#### Option 1: `multipart/form-data`

```bash
curl -X POST http://localhost:8000/check \
  -F "image=@bed.jpg" \
  -F 'roi=[[0.15,0.20],[0.85,0.18],[0.92,0.88],[0.08,0.90]]' \
  -F "sensitivity=0.5" \
  -F "bed_type=auto" \
  -F "debug=false"
```

#### Option 2: `application/json`

```json
{
  "image_base64": "<base64 or data:image/jpeg;base64,...>",
  "roi": [[0.15, 0.20], [0.85, 0.18], [0.92, 0.88], [0.08, 0.90]],
  "sensitivity": 0.5,
  "bed_type": "auto",
  "exclusion_zones": [
    [[0.0, 0.0], [0.25, 0.0], [0.25, 0.2], [0.0, 0.2]]
  ],
  "debug": true
}
```

#### Parameters

| Field | Type | Default | Description |
|---|---|---|---|
| `image` / `image_base64` | file / string | required | Camera frame (JPEG, PNG, WebP). |
| `roi` | `[[x, y], ...]` (4 pts) | required | Normalized (`0.0–1.0`) 4-corner polygon of the print bed. |
| `sensitivity` | float (`0.0–1.0`) | `0.5` | Higher = detects smaller/subtler debris; lower = more tolerant. |
| `bed_type` | `auto` \| `smooth` \| `textured` \| `grid` | `auto` | Bed surface hint. |
| `exclusion_zones` | list of polygons | `null` | Normalized polygons (`0.0–1.0`) to ignore (toolhead, clips, etc.). |
| `reference_image` / `reference_image_base64` | file / string | `null` | Optional empty-bed reference for lighting-invariant comparison on marked/scratched beds. |
| `debug` | bool | `false` | Include diagnostic sub-scores and annotated base64 JPEG overlay. |

#### Response

```json
{
  "is_clear": false,
  "confidence": 0.94,
  "obstruction_score": 0.87,
  "obstructions": [
    {
      "bbox_normalized": [0.41, 0.39, 0.58, 0.56],
      "bbox_warped": [205, 198, 86, 88],
      "area_ratio": 0.0291,
      "score": 0.84
    }
  ],
  "debug": null
}
```

## Running Tests

```bash
pip install -e ".[dev]"
pytest -v
```
