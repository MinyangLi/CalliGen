#!/usr/bin/env bash
set -euo pipefail
exp_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$exp_dir/../.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${EXP04_SERVE_GPU:-0}"
export CALLIGEN_DEVICE="${EXP04_DEVICE:-cuda:0}"
export CALLIGEN_CHECKPOINT="/data/CalliGen_czy/experiments/exp04_mopd_s42_v1/${EXP04_ARM:-mopd}/checkpoints/best.pt"
exec .venv/bin/python -m uvicorn web.server.app:app --host 127.0.0.1 --port "${EXP04_PORT:-8004}" --workers 1
