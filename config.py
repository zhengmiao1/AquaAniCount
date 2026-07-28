"""Central configuration: all absolute paths, model checkpoints, and inference
knobs for the fish-counting service in one place.

The inference knobs are kept byte-identical to the `test_eval` run that produced
the published benchmark (MAE 71.6 / F1 0.770) so live counts match the reported
numbers. Do not change them without re-running the benchmark.
"""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image as _PILImage

from serve import PROJECT_ROOT, COUNTGD_ROOT  # noqa: F401  (also runs sys.path/env setup)

# Raise PIL's decompression-bomb pixel ceiling (default ~89M, hard-errors above
# ~179M) so legitimate high-res uploads (e.g. drone/stitched photos) reach our
# own auto-compress path (below) instead of erroring out during PIL.Image.open.
# Still bounded, not disabled — a file that decodes past this is refused.
MAX_IMAGE_PIXELS = 400_000_000
_PILImage.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# --- Model artifacts -------------------------------------------------------
COUNTGD_CONFIG = str(COUNTGD_ROOT / "config" / "cfg_fsc147_vit_b.py")
COUNTGD_CKPT = str(COUNTGD_ROOT / "checkpoints" / "checkpoint_fsc147_best.pth")

_LORA_RUN = (
    PROJECT_ROOT
    / "outputs" / "fccl_fish_tanks" / "countgd" / "Lora_finetuning" / "pareto_sweep"
    / "fccl_tanks_pareto_wc5_wl1p0_swin_catext_lora_2026_05_19-10_08_51"
)
LORA_CKPT = str(_LORA_RUN / "swin_catext_lora_best.pt")

# Precomputed benchmark on the labeled 10-image held-out tank test split.
BENCHMARK_DIR = str(_LORA_RUN / "test_eval")
COUNTING_METRICS_CSV = os.path.join(BENCHMARK_DIR, "counting_metrics.csv")
DETECTION_METRICS_CSV = os.path.join(BENCHMARK_DIR, "detection_metrics.csv")

# A bundled image used to warm the model at startup (first-request latency).
_TANK_IMAGES = PROJECT_ROOT / "data" / "fccl_fish_data" / "fccl_fish_tanks" / "images"
WARMUP_IMAGE = str(_TANK_IMAGES / "IMG_7970.jpeg")

# Two monitoring scenarios, each with its own pens (seed images). Users can
# also upload/swap a per-pen image at runtime.
#   Scenario 1 · Marine  -> IOCfish5k open-water/reef imagery
#   Scenario 2 · Fishery -> FCCL culture tanks (the model's home domain)
_DEMO_IMAGES = Path(__file__).resolve().parent / "demo_data"
# Source phone photos are portrait (EXIF-rotated, 3024x4032) but the pen row is
# a wide cell, so the seed tank images are pre-rotated 90 deg CCW to landscape
# (4032x3024) and cached here; the original dataset files are left untouched.
_TANK_IMAGES_LANDSCAPE = _DEMO_IMAGES / "tanks"
SCENARIOS = [
    {
        "id": "marine",
        "name": "Scenario 1 · Marine",
        "unit": "ID",          # samples labelled "ID <NN>"
        "dir": str(_DEMO_IMAGES),
        "files": ["Moofushi_Kandu_fish.jpg", "shutterstock_1050762458.webp", "population-genomics.webp"],
    },
    {
        "id": "fishfarm",
        "name": "Scenario 2 · Fish Farm",
        "unit": "Tank",        # samples labelled "Tank <NN>"
        "dir": str(_TANK_IMAGES_LANDSCAPE),
        "files": ["IMG_7970.jpeg", "IMG_7973.jpeg", "IMG_7999.jpeg"],
    },
]

# --- Inference knobs (must match test_eval) --------------------------------
PROMPT = "fish"
DEVICE = "cuda"
INFER_SIZE = 800
INFER_MAX_SIZE = 1333
CONF_THRESH = 0.23
TILE_SATURATION_PRED_LIMIT = 600
TILE_OVERLAP = 0.15
TILE_NMS_IOU = 0.5
TILE_BATCH_SIZE = 16
USE_FP16 = False

# --- Serving / rendering ---------------------------------------------------
HOST = "0.0.0.0"
PORT = int(os.environ.get("FCCL_PORT", "8000"))  # 5000/9000 are taken on this host
DISPLAY_MAX_SIDE = 1152          # long-side px for all returned panels
MAX_UPLOAD_BYTES = 25 * 1024 * 1024      # above this: auto-compress instead of rejecting
HARD_MAX_UPLOAD_BYTES = 60 * 1024 * 1024  # absolute reject ceiling (abuse guard)
COMPRESS_TARGET_BYTES = int(MAX_UPLOAD_BYTES * 0.9)  # re-encode target, with margin
COMPRESS_MIN_LONG_SIDE = 1600     # never downscale below this (model resizes to
                                   # INFER_MAX_SIZE=1333 internally anyway, and 2x2
                                   # tiling still needs headroom above that)
COMPRESS_JPEG_QUALITIES = (90, 80, 70, 60, 50)
COMPRESS_SCALE_STEP = 0.85
DOT_RADIUS = 6                   # fixed detection-dot radius (uniform across images)

# Directory holding the built React dashboard (StaticFiles mount).
WEB_DIST = str(Path(__file__).resolve().parent / "web" / "dist")
