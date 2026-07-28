"""FishCounter — the single reusable inference wrapper.

Builds CountGD once, injects the decoder-only ca_text LoRA, warms the model, and
exposes `predict(pil) -> dict`. All heavy lifting is delegated to existing repo
code; this module only orchestrates it and is the single object the FastAPI app
keeps warm in GPU memory.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import torch
from PIL import Image, ImageOps

import serve  # noqa: F401  -> sets sys.path + random-text-encoder env FIRST
from serve import config

# NOTE: torch is imported above before these repo imports so the custom CUDA op
# (MultiScaleDeformableAttention) resolves its libc10.so dependency.
from scripts.countgd_iocfish5k_fewshot import build_countgd_model
from scripts.visualize_activation_from_tuned_text import forward_one
from tools.activation_diagnostics import _inject_swin_lora, _inject_decoder_lora


def _inject_and_load_lora(model: torch.nn.Module, ckpt_path: str) -> Dict[str, int]:
    """Inject Swin + ca_text LoRA per the checkpoint's own metadata, then load
    the merged weights. Mirrors tools/activation_diagnostics.py:1514-1540 — the
    same `.pt` self-configures either LoRA variant.
    """
    load_path = str(Path(ckpt_path).resolve())
    if not Path(load_path).is_file():
        raise FileNotFoundError(f"LoRA checkpoint not found: {load_path}")
    ckpt = torch.load(load_path, map_location="cpu")

    sw_stages = int(ckpt.get("swin_lora_stages", 2))
    sw_r = int(ckpt.get("swin_lora_rank", 16))
    sw_alpha = float(ckpt.get("swin_lora_alpha", 32.0))
    sw_target = tuple(ckpt.get("swin_lora_target", ["qkv"]))
    n_swin = _inject_swin_lora(model, r=sw_r, alpha=sw_alpha, stages=sw_stages, target_proj=sw_target)

    n_catext = 0
    if not ckpt.get("no_catext_lora", False):
        ct_r = int(ckpt.get("lora_rank", 16))
        ct_alpha = float(ckpt.get("lora_alpha", 32.0))
        ct_target = tuple(ckpt.get("lora_target", ["q_proj", "v_proj"]))
        n_catext = _inject_decoder_lora(model, r=ct_r, alpha=ct_alpha, target_proj=ct_target)

    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[FishCounter] Loaded LoRA: {load_path}")
    print(f"[FishCounter]   Swin LoRA injected: {n_swin} (stages={sw_stages}, r={sw_r}, alpha={sw_alpha})")
    print(f"[FishCounter]   ca_text LoRA injected: {n_catext}")
    if missing:
        print(f"[FishCounter]   [WARN] missing keys: {len(missing)} e.g. {missing[:3]}")
    if unexpected:
        print(f"[FishCounter]   [WARN] unexpected keys: {len(unexpected)} e.g. {unexpected[:3]}")
    return {"swin": n_swin, "ca_text": n_catext}


class FishCounter:
    """Warm CountGD + LoRA counter. Not thread-safe — the app serializes calls."""

    def __init__(self) -> None:
        # `build_countgd_model` mutates this namespace by merging the cfg dict
        # (adds modelname, num_queries=900, and every model-build arg it needs).
        args = SimpleNamespace(
            countgd_config=config.COUNTGD_CONFIG,
            countgd_ckpt=config.COUNTGD_CKPT,
            heads_ckpt=None,
            infer_size=config.INFER_SIZE,
            infer_max_size=config.INFER_MAX_SIZE,
            options=None,
            device=config.DEVICE,
        )
        print("[FishCounter] Building CountGD base model ...")
        self.model, self.transform, self.device = build_countgd_model(args)
        _inject_and_load_lora(self.model, config.LORA_CKPT)
        self.model.eval()
        self.gpu_name = (
            torch.cuda.get_device_name(self.device)
            if self.device.type == "cuda" else "cpu"
        )
        self.last_latency_ms: float = 0.0
        self._warmup()

    def _warmup(self) -> None:
        img = Path(config.WARMUP_IMAGE)
        if not img.is_file():
            print(f"[FishCounter] warmup image missing ({img}); skipping warmup")
            return
        print("[FishCounter] Warming up on", img.name, "...")
        t0 = time.perf_counter()
        out = self.predict(Image.open(img))
        print(f"[FishCounter] Warm. count={out['count']} in {out['latency_ms']:.0f} ms "
              f"(total {1000*(time.perf_counter()-t0):.0f} ms)")

    @torch.no_grad()
    def predict(self, pil_image: Image.Image) -> Dict[str, Any]:
        # Respect EXIF orientation so overlays align with what the user sees.
        pil = ImageOps.exif_transpose(pil_image).convert("RGB")
        t0 = time.perf_counter()
        out = forward_one(
            model=self.model,
            transform=self.transform,
            device=self.device,
            query_pil=pil,
            prompt=config.PROMPT,
            conf_thresh=config.CONF_THRESH,
            use_fp16=config.USE_FP16,
            tile_saturation_pred_limit=config.TILE_SATURATION_PRED_LIMIT,
            tile_overlap=config.TILE_OVERLAP,
            tile_nms_iou=config.TILE_NMS_IOU,
            tile_batch_size=config.TILE_BATCH_SIZE,
        )
        latency_ms = 1000.0 * (time.perf_counter() - t0)
        self.last_latency_ms = latency_ms

        boxes = out["boxes_merged"]
        scores = out["scores_merged"]
        boxes_np = boxes.detach().cpu().numpy().astype(np.float32) if boxes is not None and boxes.shape[0] else np.zeros((0, 4), np.float32)
        scores_np = scores.detach().cpu().numpy().astype(np.float32) if scores is not None and getattr(scores, "shape", [0])[0] else np.zeros((0,), np.float32)

        return {
            "pil": pil,
            "count": int(out["pred_count"]),
            "count_full": int(out["pred_count_full"]),
            "crop_triggered": bool(out["crop_triggered"]),
            "saturation_limit": int(out["saturation_limit"]),
            "boxes": boxes_np,           # pixel xyxy, shape [N,4]
            "scores": scores_np,         # per-box confidence, shape [N]
            "det_map": out["det_map"],   # HxW float32, UNNORMALIZED
            "image_size": [pil.size[0], pil.size[1]],  # [W, H]
            "latency_ms": latency_ms,
        }

    def predict_path(self, path: str) -> Dict[str, Any]:
        """Convenience for smoke tests."""
        return self.predict(Image.open(path))
