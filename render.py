"""Server-side rendering of the three dashboard panels to base64 data-URIs.

Uses cv2 in the hot path (thread-safe, fast, no pyplot). All functions take the
EXIF-corrected RGB PIL image plus arrays from FishCounter.predict and return a
`data:image/...;base64,...` string ready to drop into an <img src>.
"""

from __future__ import annotations

import base64
from typing import List

import cv2
import numpy as np
from PIL import Image

from serve import config


def _fit(w: int, h: int, max_side: int) -> float:
    """Scale factor to fit the long side to `max_side` (never upscales)."""
    return min(1.0, float(max_side) / float(max(w, h)))


def _rgb_array(pil: Image.Image, scale: float) -> np.ndarray:
    if scale < 1.0:
        w, h = pil.size
        pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    return np.asarray(pil.convert("RGB"))  # HxWx3 RGB uint8


def _png_datauri(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("cv2.imencode(.png) failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _jpeg_datauri(bgr: np.ndarray, quality: int = 88) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("cv2.imencode(.jpg) failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def original_png(pil: Image.Image, max_side: int = config.DISPLAY_MAX_SIDE) -> str:
    """Downscaled JPEG of the uploaded image (originals are ~3 MB)."""
    scale = _fit(*pil.size, max_side)
    rgb = _rgb_array(pil, scale)
    return _jpeg_datauri(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def heatmap_png(pil: Image.Image, det_map: np.ndarray, max_side: int = config.DISPLAY_MAX_SIDE) -> str:
    """CountGD's own activation map — the `det_map` the model pipeline produces
    (a σ=5 Gaussian blob splatted at each detected fish), rendered with the JET
    colormap over the image. This is exactly the 'Prediction / activation map'
    used in tools/activation_diagnostics.py (Panel C) and single_image_inference.py:
    `imshow(det_map, cmap='jet', alpha=0.7)` — NOT a Grad-CAM. Each detection is a
    discrete hot blob; overlapping (dense) regions read warm→red."""
    scale = _fit(*pil.size, max_side)
    rgb = _rgb_array(pil, scale)                       # HxWx3 RGB
    h, w = rgb.shape[:2]

    heat = np.asarray(det_map, dtype=np.float32)
    m = float(heat.max())
    heat = heat / m if m > 1e-8 else heat              # normalize (det_map is unnormalized)
    heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
    heat_u8 = (np.clip(heat, 0.0, 1.0) * 255.0).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)   # BGR

    base_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    blended = cv2.addWeighted(base_bgr, 0.3, heat_color, 0.7, 0.0)  # matplotlib imshow alpha=0.7
    return _jpeg_datauri(blended, quality=90)


# Single uniform detection color (BGR). Refined amber #FBBF24 (Tailwind amber-400)
# — a premium, warm gold that reads cleanly on both tank and marine backgrounds.
DOT_COLOR_BGR = (36, 191, 251)  # = RGB(251, 191, 36)


def detection_png(
    pil: Image.Image,
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    max_side: int = config.DISPLAY_MAX_SIDE,
) -> str:
    """Detection overlay: one filled center-dot per detected fish, colored by
    confidence (green→yellow→red). Never draws rectangles, in any case."""
    scale = _fit(*pil.size, max_side)
    rgb = _rgb_array(pil, scale)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    n = int(boxes_xyxy.shape[0]) if boxes_xyxy is not None else 0
    if n == 0:
        return _jpeg_datauri(bgr)

    # Positions scale with the image; the dot radius is FIXED (in display px) so
    # every image renders the same, clearly-visible dot size — independent of the
    # original resolution. A thin dark ring makes it pop on any background.
    b = boxes_xyxy.astype(np.float32) * scale
    cx = ((b[:, 0] + b[:, 2]) * 0.5).astype(int)
    cy = ((b[:, 1] + b[:, 3]) * 0.5).astype(int)
    radius = int(config.DOT_RADIUS)
    for x, y in zip(cx, cy):
        cv2.circle(bgr, (int(x), int(y)), radius + 1, (30, 30, 30), -1, lineType=cv2.LINE_AA)  # dark ring
        cv2.circle(bgr, (int(x), int(y)), radius, DOT_COLOR_BGR, -1, lineType=cv2.LINE_AA)      # yellow dot
    return _jpeg_datauri(bgr)


def spatial_stats(boxes_xyxy: np.ndarray, w: int, h: int, grid: int = 12) -> dict:
    """Quadrat analysis of detection locations — a standard ecology tool for
    describing how individuals are arranged in space.

    Returns the index of dispersion (variance-to-mean ratio of per-cell counts:
    >1 clustered/aggregated, ≈1 random/Poisson, <1 uniform/regular), the % of
    cells occupied, and the raw grid for a quadrat density heatmap.
    """
    empty = {"dispersion": 0.0, "pattern": "—", "coverage_pct": 0,
             "occupied": 0, "cells": grid * grid, "grid_n": grid,
             "grid": [[0] * grid for _ in range(grid)]}
    n = int(boxes_xyxy.shape[0]) if boxes_xyxy is not None else 0
    if n == 0 or w <= 0 or h <= 0:
        return empty
    cx = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) * 0.5
    cy = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) * 0.5
    gx = np.clip((cx / w * grid).astype(int), 0, grid - 1)
    gy = np.clip((cy / h * grid).astype(int), 0, grid - 1)
    counts = np.zeros((grid, grid), dtype=np.float64)
    np.add.at(counts, (gy, gx), 1.0)
    mean = n / float(grid * grid)
    vmr = float(counts.var() / mean) if mean > 0 else 0.0
    pattern = "Clustered" if vmr > 1.25 else ("Uniform" if vmr < 0.75 else "Random")
    occupied = int((counts > 0).sum())
    return {
        "dispersion": round(vmr, 2),
        "pattern": pattern,
        "coverage_pct": round(100.0 * occupied / (grid * grid)),
        "occupied": occupied,
        "cells": grid * grid,
        "grid_n": grid,
        "grid": counts.astype(int).tolist(),
    }


def confidence_histogram(scores: np.ndarray, bins: int = 20) -> dict:
    """Histogram + summary stats of per-box confidences for the ECharts panel."""
    s = np.asarray(scores, dtype=np.float32)
    if s.size == 0:
        return {"bins": [], "counts": [], "mean": 0.0, "median": 0.0}
    counts, edges = np.histogram(s, bins=bins, range=(0.0, 1.0))
    centers = ((edges[:-1] + edges[1:]) * 0.5).round(3).tolist()
    return {
        "bins": centers,
        "counts": counts.astype(int).tolist(),
        "mean": float(np.mean(s)),
        "median": float(np.median(s)),
    }
