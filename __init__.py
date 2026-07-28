"""FCCL Soft-CountGD fish-counting service package.

This package wraps the existing CountGD + decoder-only ca_text LoRA inference
pipeline (from scripts/, tools/, utils/) behind a warm FastAPI service. It adds
NO new model logic — it imports and reuses:

  - scripts.countgd_iocfish5k_fewshot.build_countgd_model
  - tools.activation_diagnostics._inject_swin_lora / _inject_decoder_lora
  - scripts.visualize_activation_from_tuned_text.forward_one

Two things MUST happen before any of those modules are imported / the model is
built, so we do them at package-import time:

  1. sys.path must contain PROJECT_ROOT (for `scripts.* / utils.* / tools.*`) and
     PROJECT_ROOT/CountGD (for `models.* / util.* / groundingdino.*`).
  2. The random-text-encoder env vars must be set (the LoRA checkpoint was
     trained with COUNTGD_TEXT_ENCODER=random, std=0.02, no layernorm). Setting
     them here guarantees they are in os.environ before build_countgd_model runs.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COUNTGD_ROOT = PROJECT_ROOT / "CountGD"

for _p in (str(PROJECT_ROOT), str(COUNTGD_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Random text-encoder regime the LoRA checkpoint was trained under.
# Mirrors scripts/visualize_activation_from_tuned_text.py:287-296.
os.environ.setdefault("COUNTGD_TEXT_ENCODER", "random")
os.environ.setdefault("COUNTGD_RANDOM_TEXT_USE_LAYERNORM", "0")
os.environ.setdefault("COUNTGD_RANDOM_TEXT_STD", "0.02")

__all__ = ["PROJECT_ROOT", "COUNTGD_ROOT"]
