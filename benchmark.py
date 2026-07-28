"""Load the precomputed labeled-set benchmark (no recomputation).

Reads the `test_eval/{counting,detection}_metrics.csv` produced by the training
run and returns a flat dict for the /api/benchmark endpoint. These numbers are
the model's accuracy on the labeled 10-image held-out tank test split — NOT on
user uploads (which have no ground truth).
"""

from __future__ import annotations

import csv
from typing import Any, Dict, Optional

from serve import config


def _read_overall_row(path: str) -> Optional[Dict[str, str]]:
    try:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
    except FileNotFoundError:
        return None
    if not rows:
        return None
    for r in rows:
        if str(r.get("split", "")).strip().lower() == "overall":
            return r
    return rows[0]


def _f(row: Optional[Dict[str, str]], key: str, default: float = 0.0) -> float:
    if not row or key not in row or row[key] in ("", None):
        return default
    try:
        return float(row[key])
    except (TypeError, ValueError):
        return default


def load_benchmark() -> Dict[str, Any]:
    c = _read_overall_row(config.COUNTING_METRICS_CSV)
    d = _read_overall_row(config.DETECTION_METRICS_CSV)
    return {
        "available": bool(c or d),
        "n": int(_f(c, "n", 0)) or int(_f(d, "n", 0)),
        "split": "labeled held-out tank test",
        "note": "Measured on labeled held-out tanks, not on your upload.",
        # counting
        "mae": round(_f(c, "mae"), 2),
        "rmse": round(_f(c, "rmse"), 2),
        "nae": round(_f(c, "nae"), 4),
        "mean_accuracy": round(_f(c, "mapa"), 4),   # mapa = 1 - NAE-style counting accuracy
        "bias": round(_f(c, "bias"), 2),
        # detection
        "precision": round(_f(d, "precision"), 4),
        "recall": round(_f(d, "recall"), 4),
        "f1": round(_f(d, "f1"), 4),
        "tp": int(_f(d, "tp")),
        "fp": int(_f(d, "fp")),
        "fn": int(_f(d, "fn")),
    }
