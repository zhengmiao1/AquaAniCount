#!/usr/bin/env bash
# Dev / manual launcher for the FCCL fish-counting service.
# Binds all interfaces so on-campus devices can reach it directly at
# http://169.237.118.201:8000  (port 8000; 5000 and 9000 are taken on this host).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${FCCL_PY:-/home/zhengm/.conda/envs/countgd/bin}"
PORT="${FCCL_PORT:-8000}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"

cd "$PROJECT_ROOT"
echo "[run.sh] project=$PROJECT_ROOT gpu=$GPU port=$PORT"
CUDA_VISIBLE_DEVICES="$GPU" FCCL_PORT="$PORT" \
  "$PY/uvicorn" serve.app:app --host 0.0.0.0 --port "$PORT" --workers 1
