#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CALLIGEN_INFERENCE_GPU:-4}"
if [[ "${CALLIGEN_DEVICE:-}" == "cpu" ]]; then
  export CUDA_VISIBLE_DEVICES=""
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CALLIGEN_CHECKPOINT="${CALLIGEN_ROOT:-/data/CalliGen_czy}/checkpoints/best.pt"
exec .venv/bin/python -m uvicorn web.server.app:app --host 127.0.0.1 --port "${CALLIGEN_PORT:-8000}" --workers 1
