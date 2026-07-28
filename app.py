"""FastAPI app for the FCCL Soft-CountGD fish-counting service.

One warm model on GPU 0. Concurrency is serialized: an asyncio.Lock gates a
single-thread executor running the (non-thread-safe) CUDA forward, so exactly
one inference runs at a time while the event loop stays responsive for
/health, static assets, and queued requests. Run with `uvicorn --workers 1`.
"""

from __future__ import annotations

import asyncio
import io
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")  # headless; must precede any pyplot import in reused modules

import base64
import os

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from serve import config
from serve import render
from serve.benchmark import load_benchmark
from serve.inference import FishCounter


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    print("[app] Loading FishCounter (build + LoRA + warmup) ...")
    app.state.counter = FishCounter()
    app.state.lock = asyncio.Lock()
    app.state.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")
    app.state.benchmark = load_benchmark()
    app.state.scenarios = _build_scenarios()
    app.state.started_at = time.time()
    print(f"[app] Ready in {time.perf_counter()-t0:.1f}s on {app.state.counter.gpu_name}")
    try:
        yield
    finally:
        app.state.executor.shutdown(wait=False)


app = FastAPI(title="FCCL Fish Counting", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def _no_cache(request: Request, call_next):
    """Live dashboard: never let the browser serve a stale API payload (the pen
    thumbnails are inlined in /api/scenarios) or a stale SPA shell."""
    resp = await call_next(request)
    path = request.url.path
    if path.startswith("/api/") or path == "/" or path.endswith(".html"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"
    return resp


def _thumb(path: str) -> str:
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        im.thumbnail((220, 220))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:  # noqa: BLE001
        return ""


def _scenario_files(sid: str) -> list:
    for sc in config.SCENARIOS:
        if sc["id"] == sid:
            out = []
            for name in sc["files"]:
                p = os.path.join(sc["dir"], name)
                if os.path.isfile(p):
                    out.append((name, p))
            return out
    return []


def _build_scenarios() -> list:
    """Per-scenario pen metadata + inline thumbnails (built once at startup).
    Pen labels use the scenario's `unit`: marine -> "ID <image-id>", fishery ->
    "Tank <NN>"."""
    res = []
    for sc in config.SCENARIOS:
        unit = sc.get("unit", "Sample")
        pens = []
        for idx, (name, path) in enumerate(_scenario_files(sc["id"])):
            pens.append({"idx": idx, "label": f"{unit} {idx + 1:02d}", "unit": unit, "filename": name, "thumb": _thumb(path)})
        res.append({"id": sc["id"], "name": sc["name"], "unit": unit, "pens": pens})
    return res


def _compress_to_budget(raw: bytes, target_bytes: int, min_long_side: int) -> bytes:
    """Downscale + re-encode an oversized upload so it fits under target_bytes.
    Tries quality reduction first (cheap, preserves resolution for tiling), then
    falls back to resolution reduction, floored at min_long_side so the model's
    own resize (INFER_MAX_SIZE) and 2x2 tiling still have headroom. Bakes in EXIF
    orientation since JPEG re-encoding discards the EXIF tag."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")

    buf = io.BytesIO()
    for quality in config.COMPRESS_JPEG_QUALITIES:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        if buf.tell() <= target_bytes:
            return buf.getvalue()

    while max(im.size) > min_long_side:
        w, h = im.size
        im = im.resize(
            (max(1, int(w * config.COMPRESS_SCALE_STEP)), max(1, int(h * config.COMPRESS_SCALE_STEP))),
            Image.LANCZOS,
        )
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=config.COMPRESS_JPEG_QUALITIES[-1])
        if buf.tell() <= target_bytes:
            return buf.getvalue()

    return buf.getvalue()  # best effort at the resolution floor


def _analyze(counter: FishCounter, raw: bytes) -> Dict[str, Any]:
    """Runs in the single inference thread: predict + render all panels."""
    try:
        pil = Image.open(io.BytesIO(raw))
        pil.load()
    except Exception as e:  # noqa: BLE001 — corrupt/unsupported upload
        raise ValueError(f"Could not decode image: {e}")
    out = counter.predict(pil)
    pil = out["pil"]
    conf = render.confidence_histogram(out["scores"])
    w, h = out["image_size"]
    megapixels = max(1e-6, (w * h) / 1e6)
    return {
        "count": out["count"],
        "count_full": out["count_full"],
        "crop_triggered": out["crop_triggered"],
        "latency_ms": round(out["latency_ms"], 1),
        "image_size": out["image_size"],
        "density_per_mpx": round(out["count"] / megapixels, 1),
        "spatial": render.spatial_stats(out["boxes"], w, h),
        "confidence": {
            "mean": round(conf["mean"], 4),
            "median": round(conf["median"], 4),
            "bins": conf["bins"],
            "counts": conf["counts"],
        },
        "original_png": render.original_png(pil),
        "heatmap_png": render.heatmap_png(pil, out["det_map"]),
        "detection_png": render.detection_png(pil, out["boxes"], out["scores"]),
        "metrics_note": "Uploaded images have no ground truth; see /api/benchmark for labeled-set accuracy.",
    }


@app.post("/api/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file.")
    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Empty upload.")
    if len(raw) > config.HARD_MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image too large (max {config.HARD_MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )

    compressed_from = None
    if len(raw) > config.MAX_UPLOAD_BYTES:
        compressed_from = len(raw)
        try:
            raw = _compress_to_budget(raw, config.COMPRESS_TARGET_BYTES, config.COMPRESS_MIN_LONG_SIDE)
        except Exception as e:  # noqa: BLE001 — corrupt/unsupported upload
            raise HTTPException(status_code=400, detail=f"Could not process image: {e}")

    loop = asyncio.get_running_loop()
    counter: FishCounter = request.app.state.counter
    async with request.app.state.lock:  # serialize the single GPU model
        try:
            result = await loop.run_in_executor(request.app.state.executor, _analyze, counter, raw)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:  # noqa: BLE001 — surface a clean 500 to the client
            raise HTTPException(status_code=500, detail=f"Inference failed: {e}")
    if compressed_from is not None:
        result["upload_compressed"] = True
        result["upload_original_bytes"] = compressed_from
        result["upload_compressed_bytes"] = len(raw)
    return JSONResponse(result)


@app.get("/api/benchmark")
async def benchmark(request: Request):
    return JSONResponse(request.app.state.benchmark)


@app.get("/api/health")
async def health(request: Request):
    st = request.app.state
    counter = getattr(st, "counter", None)
    return {
        "status": "ok" if counter is not None else "loading",
        "model_loaded": counter is not None,
        "device": str(getattr(counter, "device", "n/a")),
        "gpu_name": getattr(counter, "gpu_name", "n/a"),
        "last_latency_ms": round(getattr(counter, "last_latency_ms", 0.0), 1),
        "uptime_s": round(time.time() - getattr(st, "started_at", time.time()), 1),
    }


@app.get("/api/scenarios")
async def scenarios(request: Request):
    return JSONResponse(request.app.state.scenarios)


_MEDIA = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


@app.get("/api/scenario/{sid}/image/{idx}")
async def scenario_image(sid: str, idx: int):
    files = _scenario_files(sid)
    if idx < 0 or idx >= len(files):
        raise HTTPException(status_code=404, detail="sample image not found")
    name, path = files[idx]
    media = _MEDIA.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
    return FileResponse(path, media_type=media, filename=name)


# Serve the built React dashboard at "/" (mounted last so /api/* wins).
import os  # noqa: E402

if os.path.isdir(config.WEB_DIST):
    app.mount("/", StaticFiles(directory=config.WEB_DIST, html=True), name="web")
else:
    @app.get("/")
    async def _no_frontend():
        return JSONResponse(
            {"detail": f"Frontend not built. Run `npm run build` in serve/web/ "
                       f"(expected {config.WEB_DIST}). API is live at /api/*."},
            status_code=200,
        )
